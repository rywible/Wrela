//! Wave 4 Track 4A / Phase 45 M24 AC9 Unified World Suite (`cartridges/showcase/NorthlightLiving.Wrela`):
//!   1. `wrela check`, `wrela prove --v2 --require-all --require-integer` (ALL 10/10 static proofs:
//!      `water_closed`, `sheet_moisture_closed`, `soil_closed`, `carbon_closed`, `iron_closed`,
//!      `ceramic_si_closed`, `kiln_thermal_closed`, `chess_pieces_closed`, `human_energy_closed`,
//!      `residents_energy_closed`), `wrela inspect --stage isolation` (`owners: 3, privateHistory: true,
//!      physicalDependencies: false`), 6-path bit-exact parity (`Typed`, `ParIR`, `AuditWasm`,
//!      `Wasmtime`, `WGSL`, `2-step SRAM WGSL`, `sram_shared_bytes <= 16_384`, zero floats in WGSL),
//!      BlanketScope telepathy mutant + 9 non-tautological conservation leak mutants.
//!   2. End-to-end physical causal chain on BOTH compiled Wasmtime AND GPU Vulkan WGSL (`0-LSB` parity!):
//!      Study 3D Chess (ZERO hardcoded legality engine) + 3D Library (Zone 15 sealed) -> walk outside
//!      Northlight `+Z` glass wall -> fell live tree (`tree_felled_mask` + `valley_tree_felled_bits` +
//!      conserved wood) -> mine subterranean iron ore -> pyrolyze charcoal (`Matter__pyrolyze`) ->
//!      smelt iron (`Matter__reduce_oxide`) -> carburize steel (`Matter__bind_carbon`) -> fire clay
//!      ceramic (`Matter__kiln_fire`) -> build stone weir (`Asm__valve_open` and conserved placement attribution)
//!      physically raising upstream Fold Valley river depth vs paired no-weir control — plus strict
//!      proximity, cold-kiln, open-air, zero-energy, Zone-15, and behind-partition Alcove occlusion controls!
//!   3. Live `wrela spatial --check cartridges/showcase/NorthlightLiving.Wrela`.

use std::path::{Path, PathBuf};
use std::process::Command;

use wrela_cli::inspect::WatchPrograms;
use wrela_gpu::{GpuContext, WrelaGpuSession};
use wrela_host::{CartridgeManifest, WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

const NORTHLIGHT_LIVING_WORLD: &str =
    include_str!("../../../cartridges/showcase/NorthlightLiving.Wrela");

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn northlight_living_path() -> PathBuf {
    root().join("cartridges/showcase/NorthlightLiving.Wrela")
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
    wall_present: bool,
    soundproof_wall: bool,
    energy_override_mj: Option<u16>,
) -> i32 {
    let e_field: i32 = match energy_override_mj {
        None => 0,
        Some(e) => i32::from(e) + 1,
    };
    i32::from(wall_present)
        | (i32::from(soundproof_wall) << 1)
        | ((e_field & 4095) << 2)
}

fn pack_chess_cmd(op: i32, src_sq: i32, dst_sq: i32, actor: i32) -> i32 {
    (op & 3) | ((src_sq & 63) << 2) | ((dst_sq & 63) << 8) | ((actor & 3) << 14)
}

fn pack_library_cmd(
    op: i32,
    vol_id: i32,
    page_idx: i32,
    license_open: bool,
    eval_unlocked: bool,
) -> i32 {
    (op & 3)
        | ((vol_id & 16383) << 2)
        | ((page_idx & 7) << 16)
        | (i32::from(license_open) << 19)
        | (i32::from(eval_unlocked) << 20)
}

fn assert_all_ten_conservation_laws(vm: &WrelaInstance) {
    // 1. water_closed == 320
    let w_sum = vm.read_field::<i32>("reach_water_0", 0).unwrap()
        + vm.read_field::<i32>("reach_water_1", 0).unwrap()
        + vm.read_field::<i32>("reach_water_2", 0).unwrap()
        + vm.read_field::<i32>("reach_water_3", 0).unwrap()
        + vm.read_field::<i32>("reach_water_4", 0).unwrap()
        + vm.read_field::<i32>("basin_vapour", 0).unwrap()
        + vm.read_field::<i32>("basin_pore", 0).unwrap();
    assert_eq!(w_sum, 320, "water_closed drift");

    // 2 & 3. sheet_moisture_closed == 1024, soil_closed == 12288
    let mut sheet_sum = 0i32;
    let mut soil_sum = 0i32;
    for c in 0..64 {
        let sw = vm.read_field::<i32>("sheet_water", c).unwrap();
        let so = vm.read_field::<i32>("soil", c).unwrap();
        let wk = vm.read_field::<i32>("wrack_load", c).unwrap();
        assert!(sw >= 0 && so >= 0 && wk >= 0);
        sheet_sum += sw;
        soil_sum += so + wk;
    }
    assert_eq!(sheet_sum, 1024, "sheet_moisture_closed drift");
    assert_eq!(soil_sum, 12_288, "soil_closed drift");

    // 4..7. Site matter & thermal laws: carbon_closed == 320, iron_closed == 256,
    //       ceramic_si_closed == 384, kiln_thermal_closed == 3_369_600,
    //       PLUS exact Matter__extended_formation identity on EVERY site!
    let mut c_sum = 0i32;
    let mut fe_sum = 0i32;
    let mut si_sum = 0i32;
    let mut th_sum = 0i32;
    for st in 0..16 {
        let ald = vm.read_field::<i32>("site_alder", st).unwrap();
        let fir = vm.read_field::<i32>("site_fir", st).unwrap();
        let wd = vm.read_field::<i32>("wood", st).unwrap();
        let ck = vm.read_field::<i32>("coke", st).unwrap();
        let gs = vm.read_field::<i32>("gas", st).unwrap();
        let al = vm.read_field::<i32>("alloy", st).unwrap();
        let cfe = vm.read_field::<i32>("crust_fe", st).unwrap();
        let ofe = vm.read_field::<i32>("oxide_fe", st).unwrap();
        let ir = vm.read_field::<i32>("iron", st).unwrap();
        let rk = vm.read_field::<i32>("rock", st).unwrap();
        let ws = vm.read_field::<i32>("weir_stone", st).unwrap();
        let cl = vm.read_field::<i32>("clay_si", st).unwrap();
        let ce = vm.read_field::<i32>("ceramic_si", st).unwrap();
        let hm = vm.read_field::<i32>("heat_mj", st).unwrap();
        let fm = vm.read_field::<i32>("firebox_mj", st).unwrap();
        let am = vm.read_field::<i32>("ambient_sink_mj", st).unwrap();
        let cf = vm.read_field::<i32>("chem_form_mj", st).unwrap();
        assert!(
            ald >= 0 && fir >= 0 && wd >= 0 && ck >= 0 && gs >= 0 && al >= 0
                && cfe >= 0 && ofe >= 0 && ir >= 0 && rk >= 0 && ws >= 0 && cl >= 0 && ce >= 0
                && hm >= 0 && fm >= 0 && am >= 0 && cf >= 0,
            "negative matter/energy on site {st}"
        );
        // Exact Matter__extended_formation + standing timber formation identity:
        let expected_form = 80 * (ald + fir + wd) + 60 * (ck + al) + 12_000 * ir + 500 * (ce >> 1);
        assert_eq!(
            cf, expected_form,
            "chem_form_mj != Matter__extended_formation on site {st}"
        );
        c_sum += ald + fir + wd + ck + gs + al;
        fe_sum += cfe + ofe + ir;
        si_sum += rk + ws + cl + ce;
        th_sum += hm + fm + am + cf;
    }
    assert_eq!(c_sum, 320, "carbon_closed drift");
    assert_eq!(fe_sum, 256, "iron_closed drift");
    assert_eq!(si_sum, 384, "ceramic_si_closed drift");
    assert_eq!(th_sum, 3_369_600, "kiln_thermal_closed drift");

    // 8. chess_pieces_closed == 32
    let mut chess_sum = 0i32;
    for p in 0..32 {
        let on = vm.read_field::<i32>("piece_on_board", p).unwrap();
        let tr = vm.read_field::<i32>("piece_in_tray", p).unwrap();
        assert!(on >= 0 && tr >= 0 && on + tr == 1);
        chess_sum += on + tr;
    }
    assert_eq!(chess_sum, 32, "chess_pieces_closed drift");

    // 9. human_energy_closed == 20000
    let he = vm.read_field::<i32>("human_energy_mj", 0).unwrap();
    let hr = vm.read_field::<i32>("human_reserve_mj", 0).unwrap();
    let hh = vm.read_field::<i32>("human_heat_mj", 0).unwrap();
    let ha = vm.read_field::<i32>("human_acoustic_mj", 0).unwrap();
    assert!(he >= 0 && hr >= 0 && hh >= 0 && ha >= 0 && he + hr + hh + ha == 20_000);

    // 10. residents_energy_closed == 60000
    let mut re_sum = 0i32;
    for a in 0..3 {
        let re = vm.read_field::<i32>("res_energy_mj", a).unwrap();
        let rr = vm.read_field::<i32>("res_reserve_mj", a).unwrap();
        let rh = vm.read_field::<i32>("res_heat_mj", a).unwrap();
        let ra = vm.read_field::<i32>("res_acoustic_mj", a).unwrap();
        assert!(re >= 0 && rr >= 0 && rh >= 0 && ra >= 0 && re + rr + rh + ra == 20_000);
        re_sum += re + rr + rh + ra;
    }
    assert_eq!(re_sum, 60_000, "residents_energy_closed drift");
}

fn step_northlight(
    vm: &mut WrelaInstance,
    gpu_opt: Option<&mut WrelaGpuSession>,
    cfg: i32,
    cmds: [i32; 3],
    payload: i32,
    chess_cmd: i32,
    library_cmd: i32,
) {
    assert!(vm.push_channel("valley_cfg", &cfg.to_le_bytes()).unwrap());
    assert!(vm.push_channel("agent_cmd0", &cmds[0].to_le_bytes()).unwrap());
    assert!(vm.push_channel("agent_cmd1", &cmds[1].to_le_bytes()).unwrap());
    assert!(vm.push_channel("agent_cmd2", &cmds[2].to_le_bytes()).unwrap());
    assert!(vm.push_channel("shared_payload", &payload.to_le_bytes()).unwrap());
    assert!(vm.push_channel("chess_cmd", &chess_cmd.to_le_bytes()).unwrap());
    assert!(vm.push_channel("library_cmd", &library_cmd.to_le_bytes()).unwrap());

    if let Some(gpu) = gpu_opt {
        gpu.write_frame(vm.state(), vm.input(), vm.output())
            .unwrap();
        vm.step_v2(100_000_000).unwrap();
        gpu.run(1);
        assert_eq!(
            gpu.read_state().unwrap().as_slice(),
            vm.state(),
            "0-LSB WGSL != Wasmtime divergence!"
        );
    } else {
        vm.step_v2(100_000_000).unwrap();
    }
    assert_all_ten_conservation_laws(vm);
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
fn northlight_living_prove_ten_laws_isolation_six_path_and_negative_mutants() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    let wrela_bin = env!("CARGO_BIN_EXE_wrela");
    let oracle_s = oracle_path().to_str().unwrap().to_string();
    let nl_s = northlight_living_path().to_str().unwrap().to_string();

    // 1a. Pure ASCII & zero-float source hygiene check
    assert!(
        NORTHLIGHT_LIVING_WORLD.is_ascii(),
        "NorthlightLiving.Wrela must be pure ASCII"
    );

    // 1b. Live `wrela check`
    let chk = Command::new(wrela_bin)
        .args(["check", &nl_s, "--oracle", &oracle_s])
        .output()
        .unwrap();
    assert!(
        chk.status.success(),
        "wrela check NorthlightLiving failed: {}",
        String::from_utf8_lossy(&chk.stderr)
    );

    // 1c. Live `wrela prove --v2 --require-all --require-integer` (ALL 10/10 static proofs!)
    let prv = Command::new(wrela_bin)
        .args([
            "prove",
            &nl_s,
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
            "iron_closed",
            "--require-integer",
            "ceramic_si_closed",
            "--require-integer",
            "kiln_thermal_closed",
            "--require-integer",
            "chess_pieces_closed",
            "--require-integer",
            "human_energy_closed",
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
        "wrela prove NorthlightLiving failed:\n{prv_out}\n{}",
        String::from_utf8_lossy(&prv.stderr)
    );
    assert!(
        prv_out.contains("world=NorthlightLiving proved=10/10 route=v2"),
        "{prv_out}"
    );

    // 1d. Live `wrela inspect --stage isolation` (`owners: 3, privateHistory: true, physicalDependencies: false`)
    let iso = Command::new(wrela_bin)
        .args(["inspect", &nl_s, "--stage", "isolation", "--oracle", &oracle_s])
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
    assert_eq!(
        iso_json["privateHistoryScope"],
        "actuatorlessPrivateRecurrenceHistory",
        "{iso_json}"
    );
    for projection in ["privateAndIntentFields", "packetFields"] {
        for label in iso_json[projection].as_array().unwrap() {
            let field = label.as_str().unwrap();
            assert!(
                !field.starts_with("visitor_motion_") && !field.starts_with("visitor_pose_")
                    && !matches!(field, "Teleop__paid" | "Body__action" | "agent_x" | "agent_z"),
                "{projection} unexpectedly includes raw world field {field}"
            );
        }
    }
    assert_eq!(iso_json["physicalDependencies"], false, "{iso_json}");
    assert_eq!(
        iso_json["actuatorEgress"]["fields"],
        serde_json::json!([]),
        "Northlight does not yet have a native motor producer"
    );


    // 2. All 6 execution paths (Typed, ParIR, AuditWasm, Wasmtime, WGSL, 2-step SRAM WGSL):
    let linked = w
        .link_file(&northlight_living_path(), NORTHLIGHT_LIVING_WORLD.as_bytes())
        .unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let wgsl_insp = w
        .request(Operation::Inspect, &linked.artifact, "wgsl")
        .unwrap();
    assert!(wgsl_insp.accepted, "{}", wgsl_insp.metadata);
    let wgsl_src = std::str::from_utf8(&wgsl_insp.artifact).unwrap();
    assert!(
        !wgsl_src.contains("f32") && !wgsl_src.contains("f16"),
        "Generated WGSL must contain ZERO float types!"
    );

    let rep = compare_all_six_paths(&mut programs, &mut w, &linked.artifact, 6, &mut gpu);
    assert_eq!(rep["verified"].as_array().unwrap().len(), 6);
    let shared_bytes = rep["sram"]["sharedBytes"].as_u64().unwrap();
    assert!(
        shared_bytes <= 16_384,
        "SRAM sharedBytes exceeded 16 KiB: {shared_bytes}"
    );

    // 3. BlanketScope telepathy negative mutant (reading @world `iron` inside `policy blanket(a)`):
    let telepathy_src = NORTHLIGHT_LIVING_WORLD.replace(
        "store mind_ticks_seen[a] = mind_ticks_seen[a] + 1;",
        "store mind_ticks_seen[a] = mind_ticks_seen[a] + iron[agent_site[a]];",
    );
    assert_ne!(telepathy_src, NORTHLIGHT_LIVING_WORLD);
    let tel = w
        .link_file(&northlight_living_path(), telepathy_src.as_bytes())
        .unwrap();
    let tel_rejected = if !tel.accepted {
        true
    } else {
        !w.request(Operation::Check, &tel.artifact, "").unwrap().accepted
    };
    assert!(
        tel_rejected,
        "BlanketScope MUST reject @world iron read inside policy blanket(a)!"
    );

    // 4. Nine non-tautological conservation leak mutants MUST trip their exact named laws:
    let water_leak = NORTHLIGHT_LIVING_WORLD.replace(
        "store reach_water_1[b] = reach_water_1[b] + fl01;",
        "store reach_water_1[b] = reach_water_1[b];",
    );
    let soil_leak = NORTHLIGHT_LIVING_WORLD.replace(
        "store wrack_load[c] = wrack_load[c] + sc;",
        "store wrack_load[c] = wrack_load[c];",
    );
    let carbon_leak = NORTHLIGHT_LIVING_WORLD.replace(
        "store wood[st] = wood[st] + cf;",
        "store wood[st] = wood[st];",
    );
    let iron_leak = NORTHLIGHT_LIVING_WORLD.replace(
        "store oxide_fe[st] = oxide_fe[st] + mn_fe;",
        "store oxide_fe[st] = oxide_fe[st];",
    );
    let ceramic_si_leak = NORTHLIGHT_LIVING_WORLD.replace(
        "store weir_stone[st] = weir_stone[st] + wr;",
        "store weir_stone[st] = weir_stone[st];",
    );
    let thermal_leak = NORTHLIGHT_LIVING_WORLD.replace(
        "store heat_mj[st] = heat_mj[st] + stk;",
        "store heat_mj[st] = heat_mj[st];",
    );
    let chess_leak = NORTHLIGHT_LIVING_WORLD.replace(
        "store piece_in_tray[p] = piece_in_tray[p] + cap_mv;",
        "store piece_in_tray[p] = piece_in_tray[p];",
    );
    let human_energy_leak = NORTHLIGHT_LIVING_WORLD.replace(
        "store human_heat_mj[b] = human_heat_mj[b] + spent;",
        "store human_heat_mj[b] = human_heat_mj[b];",
    );
    let res_energy_leak = NORTHLIGHT_LIVING_WORLD.replace(
        "store res_heat_mj[a] = res_heat_mj[a] + spent;",
        "store res_heat_mj[a] = res_heat_mj[a];",
    );

    for (label, mutated, expected_law) in [
        ("water_leak", water_leak, "water_closed"),
        ("soil_leak", soil_leak, "soil_closed"),
        ("carbon_leak", carbon_leak, "carbon_closed"),
        ("iron_leak", iron_leak, "iron_closed"),
        ("ceramic_si_leak", ceramic_si_leak, "ceramic_si_closed"),
        ("thermal_leak", thermal_leak, "kiln_thermal_closed"),
        ("chess_leak", chess_leak, "chess_pieces_closed"),
        ("human_energy_leak", human_energy_leak, "human_energy_closed"),
        ("res_energy_leak", res_energy_leak, "residents_energy_closed"),
    ] {
        assert_ne!(mutated, NORTHLIGHT_LIVING_WORLD);
        let ml = w
            .link_file(&northlight_living_path(), mutated.as_bytes())
            .unwrap();
        assert!(ml.accepted, "{}", ml.metadata);
        let mut world = World::load_checked(&mut w, &ml.artifact).unwrap();
        let cfg = pack_valley_cfg(true, false, None);
        // Script triggers every single ledger in 6 ticks:
        // Agent 0 walks (3,1)->(3,2)->(3,3) (Site 1), chops tree (5), mines ore (9), stokes kiln (7), builds weir (13);
        // Human captures Black pawn a7 with White pawn a2 (sq 8 -> sq 48) on tick 1 to exercise chess_pieces_closed + human_energy_closed!
        let cap_cmd = pack_chess_cmd(1, 8, 48, 0);
        let ticks = [
            (3i32, 0i32, cap_cmd),
            (3, 0, 0),
            (5, 0, 0),
            (9, 0, 0),
            (7, 0, 0),
            (13, 0, 0),
        ];
        for (c0, c1, cc) in ticks {
            assert!(world.push_channel("valley_cfg", &cfg.to_le_bytes()).unwrap());
            assert!(world.push_channel("agent_cmd0", &c0.to_le_bytes()).unwrap());
            assert!(world.push_channel("agent_cmd1", &c1.to_le_bytes()).unwrap());
            assert!(world.push_channel("agent_cmd2", &0i32.to_le_bytes()).unwrap());
            assert!(world.push_channel("shared_payload", &0i32.to_le_bytes()).unwrap());
            assert!(world.push_channel("chess_cmd", &cc.to_le_bytes()).unwrap());
            assert!(world.push_channel("library_cmd", &0i32.to_le_bytes()).unwrap());
        }
        let m_rep = world.cross_check(ticks.len() as u32).unwrap();
        assert_eq!(
            m_rep["lawViolation"], true,
            "mutant {label} MUST trip lawViolation"
        );
        assert!(
            m_rep["lawMonitor"][expected_law]["firstFailedStep"].is_number(),
            "mutant {label} must trip {expected_law}: {}",
            m_rep["lawMonitor"]
        );
    }

    let adapter = gpu.as_ref().unwrap().info.name.clone();
    println!(
        "[phase45_northlight_living] NorthlightLiving proved=10/10 owners=3 privateHistory=true six_path=6 sram_shared_bytes={shared_bytes} adapter={adapter}"
    );
}


// Use the actual Northlight helpers under real committed wall state. This
// test adds a temporary result column; no motion/sensor route is authorized.
#[test]
fn northlight_visitor_motion_checks_the_swept_shared_shell() {
    let cases = [
        ("open diagonal", [0, 8000, -2000], [1800, 8300, -1170], true, true),
        ("x partition", [-8000, 8000, -3500], [-4000, 8000, -3500], true, false),
        ("x partition reverse", [-4000, 8000, -3500], [-8000, 8000, -3500], true, false),
        ("z partition", [-12000, 8000, -2000], [-12000, 8000, 2000], true, false),
        ("z partition reverse", [-12000, 8000, 2000], [-12000, 8000, -2000], true, false),
        ("diagonal into the two arms", [-8000, 8000, -2000], [-4000, 8000, 2000], true, false),
        ("west rim", [-16000, 8000, 6000], [-19000, 8000, 6000], false, false),
        ("east rim", [20000, 8000, 6000], [25000, 8000, 6000], false, false),
        ("north rim", [0, 8000, -12000], [0, 8000, -8000], false, false),
        ("south rim", [0, 8000, 24000], [0, 8000, 30000], false, false),
        ("in-solid start", [-6000, 8000, -3500], [-4000, 8000, -3500], true, false),
        ("ground touch", [0, 8000, -2000], [0, 0, -2000], false, false),
        ("negative-mm rounding touches wall", [-6601, 8000, -3500], [-6600, 8000, -3500], true, false),
        ("same free chart pose", [-6601, 8000, -3500], [-6700, 8000, -3500], true, true),
        ("inclusive work bound", [0, 8000, 4000], [6400, 8000, 4000], true, true),
        ("one past work bound", [0, 8000, 4000], [6500, 8000, 4000], false, false),
        ("oversize mm", [0, 8000, 0], [i32::MAX, 8000, 0], false, false),
        ("invalid start", [0, -1, 0], [0, 8000, 0], false, false),
    ];
    let mut source = NORTHLIGHT_LIVING_WORLD.trim_end().strip_suffix('}').unwrap().to_owned();
    source.push_str(r#"
      channel motion_ox[cap: 8] : i32 @input;
      channel motion_oy[cap: 8] : i32 @input;
      channel motion_oz[cap: 8] : i32 @input;
      channel motion_nx[cap: 8] : i32 @input;
      channel motion_ny[cap: 8] : i32 @input;
      channel motion_nz[cap: 8] : i32 @input;
      field motion_clear[Basin] : i32 = -1 @world;
      dynamics test_visitor_motion @fast (locality: 0, rewind: none) {
        pop ox = motion_ox;
        pop oy = motion_oy;
        pop oz = motion_oz;
        pop nx = motion_nx;
        pop ny = motion_ny;
        pop nz = motion_nz;
        for b: Basin {
          let allowed = northlight_visitor_path_mm(wall_present[b] != 0, ox, oy, oz, nx, ny, nz);
          store motion_clear[b] = if allowed { 1 } else { 0 };
        }
      }
    }
    "#);

    let mut oracle = worker();
    let linked = oracle.link_file(&northlight_living_path(), source.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let abi = oracle.request(Operation::Inspect, &linked.artifact, "abi").unwrap();
    let wasm = oracle.request(Operation::Inspect, &linked.artifact, "wasm").unwrap();
    assert!(abi.accepted && wasm.accepted, "{} / {}", abi.metadata, wasm.metadata);
    let mut reference = World::load_checked(&mut oracle, &linked.artifact).unwrap();
    let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
    let mut vm = WrelaHost::with_layout(manifest.layout().into()).unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest).unwrap();
    vm.state_mut().copy_from_slice(reference.state());
    vm.input_mut().copy_from_slice(reference.input());
    vm.output_mut().copy_from_slice(reference.output());
    // Run open then closed then reopened from the same timeline so a lucky
    // stale result cannot pass. Replay the complete frame on checked routes.
    for closed in [false, true, false] {
        let cfg = pack_valley_cfg(closed, false, None).to_le_bytes();
        for (label, a, b, when_open, when_closed) in cases {
            let fields = ["motion_ox", "motion_oy", "motion_oz", "motion_nx", "motion_ny", "motion_nz"];
            for (name, word) in [("valley_cfg", cfg)].into_iter()
                .chain(fields.into_iter().zip(a.into_iter().chain(b).map(i32::to_le_bytes)))
            {
                assert!(vm.push_channel(name, &word).unwrap());
                assert!(reference.push_channel(name, &word).unwrap());
            }
            assert_eq!(reference.cross_check(1).unwrap()["lawViolation"], false, "{label}; closed={closed}");
            vm.step_v2(200_000_000).unwrap();
            assert_eq!(vm.state(), reference.state());
            assert_eq!(vm.input(), reference.input());
            assert_eq!(vm.output(), reference.output());
            assert_all_ten_conservation_laws(&vm);
            assert_eq!(vm.read_field::<i32>("motion_clear", 0).unwrap(),
                i32::from(if closed { when_closed } else { when_open }), "{label}; closed={closed}");
        }
    }
}

#[test]
fn northlight_visitor_motion_commits_only_checked_current_frame() {
    let mut oracle = worker();
    let linked = oracle.link_file(&northlight_living_path(), NORTHLIGHT_LIVING_WORLD.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let abi = oracle.request(Operation::Inspect, &linked.artifact, "abi").unwrap();
    let wasm = oracle.request(Operation::Inspect, &linked.artifact, "wasm").unwrap();
    assert!(abi.accepted && wasm.accepted, "{} / {}", abi.metadata, wasm.metadata);
    let mut reference = World::load_checked(&mut oracle, &linked.artifact).unwrap();
    let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
    let mut vm = WrelaHost::with_layout(manifest.layout().into()).unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest).unwrap();
    vm.state_mut().copy_from_slice(reference.state());
    vm.input_mut().copy_from_slice(reference.input());
    vm.output_mut().copy_from_slice(reference.output());

    let pose = |vm: &WrelaInstance| {
        ["visitor_pose_x_mm_v1", "visitor_pose_y_mm_v1", "visitor_pose_z_mm_v1"]
            .map(|name| vm.read_field::<i32>(name, 0).unwrap())
    };
    let request = |closed, mode, pins: [Option<i32>; 3], acoustic: (i32, [i32; 3])| {
        let mut pins_out = vec![("valley_cfg", pack_valley_cfg(closed, false, None))];
        if mode != 0 {
            pins_out.push(("visitor_motion_v1", mode));
        }
        for (pin, mm) in ["visitor_motion_x_mm_v1", "visitor_motion_y_mm_v1", "visitor_motion_z_mm_v1"]
            .into_iter().zip(pins)
        {
            if let Some(mm) = mm {
                pins_out.push((pin, mm + 32769));
            }
        }
        // Explicit acoustic fixture pins; this test cannot invent a stored
        // origin. For the real reachability witness below use the new pose.
        if acoustic.0 != 0 {
            pins_out.push(("visitor_speech_v1", acoustic.0));
            pins_out.extend(["visitor_speech_x_mm_v1", "visitor_speech_y_mm_v1", "visitor_speech_z_mm_v1"]
                .into_iter().zip(acoustic.1));
        }
        pins_out
    };
    let mut frame = |closed, mode, pins, acoustic, expected, actual_pose, visitor_mj| {
        for (name, word) in request(closed, mode, pins, acoustic) {
            assert!(vm.push_channel(name, &word.to_le_bytes()).unwrap());
            assert!(reference.push_channel(name, &word.to_le_bytes()).unwrap());
        }
        assert_eq!(reference.cross_check(1).unwrap()["lawViolation"], false);
        vm.step_v2(200_000_000).unwrap();
        assert_eq!(vm.state(), reference.state());
        assert_eq!(vm.input(), reference.input());
        assert_eq!(vm.output(), reference.output());
        assert_all_ten_conservation_laws(&vm);
        assert_eq!(pose(&vm), actual_pose);
        assert_eq!(vm.read_field::<i32>("visitor_motion_receipt_v1", 0).unwrap(), expected);
        assert_eq!(vm.read_field::<i32>("human_energy_mj", 0).unwrap(), visitor_mj);
        (
            ["visitor_speech_x_dm_v1", "visitor_speech_y_dm_v1", "visitor_speech_z_dm_v1"]
                .map(|name| vm.read_field::<i32>(name, 0).unwrap()),
            vm.read_field::<i32>("obs_visitor_byte_v1", 2).unwrap(),
        )
    };
    let no_audio = (0, [0; 3]);
    let idle = [None; 3];
    let words = |xyz: [i32; 3]| xyz.map(Some);
    let home = [0, 8000, 0];
    frame(true, 0, idle, no_audio, 0, home, 20_000);
    frame(true, 2, words([0, 0, 0]), no_audio, 1, home, 20_000);
    frame(true, 2, [Some(-100), None, Some(10)], no_audio, -1, home, 20_000);
    frame(true, 0, [None, Some(8000), None], no_audio, -1, home, 20_000);
    frame(true, 3, words([0, 0, 0]), no_audio, -1, home, 20_000);
    frame(true, 1, words([0, 0, 0]), no_audio, -1, home, 20_000);
    frame(true, 2, words([-6400, 0, 0]), no_audio, -1, home, 20_000);
    frame(true, 2, words([100, 0, 0]), (66, home), -1, home, 20_000);
    frame(true, 2, words([100, 0, 0]), (-1, home), -1, home, 20_000);
    frame(true, 0, idle, no_audio, 0, home, 20_000);

    // Move through an actually open chart along three finite segments.
    let alcove = [-12000, 8000, -2000];
    frame(false, 2, words([0, 0, -2000]), no_audio, 1, [0, 8000, -2000], 20_000);
    frame(false, 2, words([-6000, 0, 0]), no_audio, 1, [-6000, 8000, -2000], 20_000);
    frame(false, 1, words(alcove), no_audio, 1, alcove, 20_000);
    frame(true, 2, words([0, 0, 4000]), no_audio, -1, alcove, 20_000);
    assert_eq!(frame(true, 0, idle, (66, alcove), 0, alcove, 19_992), ([0, 80, 40], 66));
    // Negative signed coordinates use camera's Euclidean convention, not
    // truncation toward zero. At x=-6199 and z=-1, x and z are 58 and 59 dm.
    let (projected, _) = frame(false, 0, idle, (-1, [-6199, 2400, -1]), 0, alcove, 19_992);
    assert_eq!(projected, [58, 24, 59]);
}

#[test]
fn northlight_alcove_observes_the_committed_world_without_scene_transfer() {
    use wrela_host::{HostConfig, ReturnVal, fnv1a_64};
    use wrela_tune::oracle::OracleReply;

    let mut worker = worker();
    let world = worker
        .link_file(&northlight_living_path(), NORTHLIGHT_LIVING_WORLD.as_bytes())
        .unwrap();
    assert!(world.accepted, "{}", world.metadata);
    let abi = worker.request(Operation::Inspect, &world.artifact, "abi").unwrap();
    let wasm = worker.request(Operation::Inspect, &world.artifact, "wasm").unwrap();
    assert!(abi.accepted && wasm.accepted, "{} / {}", abi.metadata, wasm.metadata);
    let init = World::load_checked(&mut worker, &world.artifact)
        .unwrap()
        .state()
        .to_vec();
    let mut variants = Vec::new();
    for (wall, command) in [(false, 0), (true, 0), (true, 2)] {
        let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
        let mut vm = WrelaHost::with_layout(manifest.layout().into())
            .unwrap()
            .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest)
            .unwrap();
        vm.state_mut().copy_from_slice(&init);
        step_northlight(&mut vm, None, pack_valley_cfg(wall, false, None), [command, 0, 0], 0, 0, 0);
        assert_eq!(vm.read_field::<i32>("wall_present", 0).unwrap(), i32::from(wall));
        assert_eq!(vm.read_field::<i32>("agent_x", 0).unwrap(), if command == 2 { 4 } else { 3 });
        assert_eq!(vm.read_field::<i32>("agent_z", 0).unwrap(), 1);
        variants.push(vm.state().to_vec());
    }
    assert_ne!(variants[0], variants[1]);

    // Use the same resolved cartridge for each view and pass every committed
    // state byte directly. No alternate film-world fields are populated.
    let frame = |worker: &mut OracleWorker, state: &[u8], mode: &str, eye: [i32; 7]| -> OracleReply {
        let mut payload = world.artifact.clone();
        payload.extend_from_slice(state);
        let pose = eye.into_iter().map(|n| n.to_string()).collect::<Vec<_>>().join("\n");
        worker
            .request(
                Operation::Scanout,
                &payload,
                &format!("snapshot-v1\n{}\nnorthlight_walled\n9\n9\n{mode}\n{pose}", world.artifact.len()),
            )
            .unwrap()
    };
    for (sign, eye) in [
        ("toward", [0, 24, 0, 0, 64, 0, 64]),
        ("away", [0, 24, 0, 0, -64, 0, 64]),
        ("side", [0, 42, 10, 0, 27, 0, 65]),
        ("shadow", [95, 24, 0, 26, 0, 0, 64]),
        // Identical closed partition, same tick. Walk one body +4 m
        // through the real channel, not through a host scene edit.
        ("old_locus", [120, 80, 60, 0, 64, 0, 0]),
        ("new_locus", [160, 80, 60, 0, 64, 0, 0]),
        ("behind_eye", [120, 80, 60, 0, 0, 0, 64]),
    ] {
        let mut images = Vec::new();
        let relocation = matches!(sign, "old_locus" | "new_locus" | "behind_eye");
        let pair = if relocation { &variants[1..] } else { &variants[..2] };
        for state in pair {
            let reference = frame(&mut worker, state, "reference-view", eye);
            let gpu = frame(&mut worker, state, "wgsl-view", eye);
            let cpu = frame(&mut worker, state, "wasm-view", eye);
            for artifact in [&reference, &gpu, &cpu] {
                assert!(artifact.accepted, "{sign}: {}", artifact.metadata);
                assert_eq!(artifact.metadata["authoredFilm"], true);
                assert_eq!(artifact.metadata["filmPlanChecked"], true);
                assert_eq!(artifact.metadata["filmEntry"], "northlight_walled_pixel");
                assert_eq!(artifact.metadata["filmStateHash"], fnv1a_64(state));
            }
            assert_eq!(reference.metadata["parIRExecuted"], true);
            wrela_gpu::validate_wgsl_zero_float(std::str::from_utf8(&gpu.artifact).unwrap()).unwrap();
            assert_eq!(cpu.metadata["binaryRoundtrip"], true);
            let pages = cpu.metadata["memoryPages"].as_u64().unwrap() as usize;
            let offset = cpu.metadata["filmStateOffset"].as_u64().unwrap() as usize;
            let host = WrelaHost::new(HostConfig { max_memory_bytes: pages * 65_536, ..HostConfig::default() }).unwrap();
            let mut observer = host.compile(&cpu.artifact).unwrap().instantiate().unwrap();
            observer.linear_memory_mut()[offset..].copy_from_slice(state);
            let mut image = Vec::new();
            for y in 0..9 {
                let code = observer.call_args("observe", &[ReturnVal::I32(y)], 576_000_000).unwrap();
                assert_eq!(code.return_val, Some(ReturnVal::I32(0)));
                for pixel in observer.linear_memory()[..36].chunks_exact(4) {
                    assert_eq!(pixel[3], 255);
                    image.extend_from_slice(&pixel[..3]);
                }
            }
            assert_eq!(image.len(), 243);
            assert_eq!(image, reference.artifact, "{sign}: emitter vs reference pixel mismatch");
            assert_eq!(&observer.linear_memory()[offset..], state, "observation wrote world state");
            images.push(image);
        }
        // Reversing the camera is an independent negative control: the
        // identical structural shell must occlude all state-change effects.
        assert_eq!(images[0] == images[1], matches!(sign, "away" | "behind_eye"), "{sign}: wrong visibility scope");
        if sign == "shadow" {
            // The center ray can still see the same floor; the partition
            // intercepts its directional illumination rather than painting it.
            let red = (4 * 9 + 4) * 3;
            assert!(images[0][red] > images[1][red], "expected physical floor shadow");
        }
    }

    // The mutation targets the snapshot signature, never an incidental
    // first instruction in its body. Require both edits before typecheck:
    // an unbound index (E3002) isn't an isolation rejection (E3005).
    let source = "let closed = wall_present[basin] != 0;";
    let (prefix, film) = NORTHLIGHT_LIVING_WORLD
        .split_once("step @snapshot northlight_walled_pixel(")
        .expect("missing live film");
    // Keep every legitimate snapshot parameter, including the Cell anchor.
    let (args, body) = film.split_once(") -> i32 {").expect("missing pixel signature");
    assert!(args.contains("basin: idx<Basin>") && args.contains("cell: idx<Cell>"));
    assert_eq!(body.matches(source).count(), 1);
    let with_private_read = body.replacen(source, "let closed = mind_ssm_state[agent] != 0;", 1);
    let mutant = format!(
        "{prefix}step @snapshot northlight_walled_pixel({args}, agent: idx<Agent>) -> i32 {{{with_private_read}"
    );
    let rejected = worker.link_file(&northlight_living_path(), mutant.as_bytes()).unwrap();
    let result = if rejected.accepted {
        worker.request(Operation::Inspect, &rejected.artifact, "abi").unwrap()
    } else {
        rejected
    };
    assert!(!result.accepted && result.metadata.to_string().contains("E3005"), "{}", result.metadata);
}

#[test]
fn northlight_living_end_to_end_causal_chain_chop_charcoal_mine_smelt_steel_weir_and_controls() {
    let mut w = worker();
    let linked = w
        .link_file(&northlight_living_path(), NORTHLIGHT_LIVING_WORLD.as_bytes())
        .unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let abi = w
        .request(Operation::Inspect, &linked.artifact, "abi")
        .unwrap();
    let wasm = w
        .request(Operation::Inspect, &linked.artifact, "wasm")
        .unwrap();
    let wgsl = w
        .request(Operation::Inspect, &linked.artifact, "wgsl")
        .unwrap();
    let init_state = World::load_checked(&mut w, &linked.artifact)
        .unwrap()
        .state()
        .to_vec();

    let ctx = GpuContext::acquire().expect("GPU/Vulkan adapter required");
    let adapter_name = ctx.info.name.clone();
    let manifest = || CartridgeManifest::parse(&abi.metadata).unwrap();
    let spawn_cpu = || {
        let m = manifest();
        let mut vm = WrelaHost::with_layout(m.layout().into())
            .unwrap()
            .instantiate_cartridge(&wasm.artifact, &wasm.metadata, m)
            .unwrap();
        vm.state_mut().copy_from_slice(&init_state);
        vm
    };
    let mut gpu_session = WrelaGpuSession::new(
        ctx,
        std::str::from_utf8(&wgsl.artifact).unwrap(),
        &wgsl.metadata,
        manifest(),
    )
    .unwrap();

    let mut vm = spawn_cpu();
    let mut vm_no_weir = spawn_cpu();
    let cfg_walled = pack_valley_cfg(true, false, None);
    let cfg_soundproof = pack_valley_cfg(true, true, None);

    // Helper: Library Alcove Agent 2 at (0,0) behind stone partition MUST see ZERO outdoor/Study leak!
    let assert_alcove_occluded = |vm: &WrelaInstance, phase: &str| {
        assert_eq!(vm.read_field::<i32>("obs_cell_x", 2).unwrap(), 0, "{phase}");
        assert_eq!(vm.read_field::<i32>("obs_cell_z", 2).unwrap(), 0, "{phase}");
        assert_eq!(vm.read_field::<i32>("obs_local_water", 2).unwrap(), 0, "{phase}");
        assert_eq!(vm.read_field::<i32>("obs_local_flow", 2).unwrap(), 0, "{phase}");
        assert_eq!(vm.read_field::<i32>("obs_site_wood", 2).unwrap(), 0, "{phase}");
        assert_eq!(vm.read_field::<i32>("obs_site_coke", 2).unwrap(), 0, "{phase}");
        assert_eq!(vm.read_field::<i32>("obs_site_iron", 2).unwrap(), 0, "{phase}");
        assert_eq!(vm.read_field::<i32>("obs_site_temp_k", 2).unwrap(), 0, "{phase}");
        assert_eq!(vm.read_field::<i32>("obs_chess_board_digest", 2).unwrap(), 0, "{phase}");
        assert_eq!(vm.read_field::<i32>("obs_chess_tray_count", 2).unwrap(), 0, "{phase}");
    };

    // --- PHASE A: Indoor Study 3D Chess, Library3D Zone-15 Seal & Negative Proximity Controls ---
    // Tick 1: Agent 0 at Study (3,1) tries indoor chop (cmd=5) -> MUST fail closed;
    //         meanwhile Agent 0 plays Study 3D chess e2->e4 (sq 12 -> sq 28, actor=1)!
    let chess_e2_e4 = pack_chess_cmd(1, 12, 28, 1);
    let lib_open_z0 = pack_library_cmd(1, 0, 0, true, false);
    step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [5, 0, 0], 0x4242, chess_e2_e4, lib_open_z0);
    step_northlight(&mut vm_no_weir, None, cfg_walled, [5, 0, 0], 0x4242, chess_e2_e4, lib_open_z0);
    assert_alcove_occluded(&vm, "phase_a_tick1");
    assert_eq!(vm.read_field::<i32>("valley_tree_felled_bits", 0).unwrap(), 0, "Indoor chop MUST fail closed");
    assert_eq!(vm.read_field::<i32>("chess_moves_applied", 0).unwrap(), 1, "Study chess move e2->e4 must apply");
    assert_ne!(vm.read_field::<i32>("obs_chess_board_digest", 0).unwrap(), 0, "Study Agent 0 sees chess table");
    assert_ne!(vm.read_field::<i32>("obs_library_glyph", 2).unwrap(), 0, "Alcove Agent 2 reads open Zone 0 ShelfBrick");
    assert_eq!(vm.read_field::<i32>("obs_library_zone", 2).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_library_glyph", 0).unwrap(), 0, "Study Agent 0 occluded from Alcove shelf");

    // Inject only a test clock cursor into a fork of the moved board. Both
    // backends must preserve the board and reject a second startup budget.
    let mut wrap_vm = spawn_cpu();
    wrap_vm.state_mut().copy_from_slice(vm.state());
    wrap_vm.input_mut().copy_from_slice(vm.input());
    wrap_vm.output_mut().copy_from_slice(vm.output());
    let tick_col = abi.metadata["columns"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "field.world_tick" && c["seg"] == "state")
        .unwrap();
    let tick_off = usize::try_from(tick_col["off"].as_u64().unwrap()).unwrap();
    let wrap_edge = ((1u32 << 30) - 1).to_le_bytes();
    wrap_vm.state_mut()[..4].copy_from_slice(&wrap_edge);
    wrap_vm.state_mut()[tick_off..tick_off + 4].copy_from_slice(&wrap_edge);

    let board = |v: &WrelaInstance| {
        [
            ("piece_square", 32),
            ("piece_kind", 32),
            ("piece_on_board", 32),
            ("piece_in_tray", 32),
            ("chess_sq_pid", 64),
            ("chess_sq_piece", 64),
            ("chess_board_digest", 1),
            ("chess_moves_applied", 1),
            ("chess_tray_count", 1),
            ("human_energy_mj", 1),
            ("human_reserve_mj", 1),
        ]
        .into_iter()
        .flat_map(|(name, count)| (0..count).map(move |i| v.read_field::<i32>(name, i).unwrap()))
        .collect::<Vec<_>>()
    };
    assert_eq!(wrap_vm.read_field::<i32>("chess_sq_pid", 12).unwrap(), -1);
    assert_eq!(wrap_vm.read_field::<i32>("chess_sq_pid", 28).unwrap(), 12);
    let moved_board = board(&wrap_vm);
    for local_tick in [0, 1] {
        step_northlight(
            &mut wrap_vm,
            Some(&mut gpu_session),
            pack_valley_cfg(true, false, Some(0)),
            [0, 0, 0],
            0,
            0,
            0,
        );
        assert_eq!(wrap_vm.read_field::<i32>("world_tick", 0).unwrap(), local_tick);
        assert_eq!(board(&wrap_vm), moved_board, "Study reset at local tick {local_tick}");
    }

    // Tick 2: Zone 15 sealed volume (vol_id=9600, eval_unlocked=false) MUST fail closed!
    //         AND Alcove Agent 2 (actor=3) attempting Study chess move MUST fail closed!
    let lib_zone15_sealed = pack_library_cmd(1, 9600, 0, true, false);
    let chess_alcove_fail = pack_chess_cmd(1, 52, 36, 3);
    step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [0, 0, 0], 0x9999, chess_alcove_fail, lib_zone15_sealed);
    step_northlight(&mut vm_no_weir, None, cfg_walled, [0, 0, 0], 0x9999, chess_alcove_fail, lib_zone15_sealed);
    assert_alcove_occluded(&vm, "phase_a_zone15");
    assert_eq!(vm.read_field::<i32>("obs_library_glyph", 2).unwrap(), 0, "Sealed Zone 15 MUST return 0!");
    assert_eq!(vm.read_field::<i32>("obs_library_zone", 2).unwrap(), -1, "Sealed Zone 15 MUST return zone -1!");
    assert_eq!(vm.read_field::<i32>("chess_moves_applied", 0).unwrap(), 1, "Out-of-reach Alcove chess move MUST fail closed");

    // --- PHASE B: Walk Outside Northlight +Z Glass Wall & Fell Live Tree at Site 1 (3,3) ---
    // Agent 0 walks south (3,1) -> (3,2) -> (3,3) [Site 1]; Agent 1 walks south (4,2) -> (4,3) -> west (3,3) on `vm` only!
    step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [3, 3, 0], 0, 0, 0);
    step_northlight(&mut vm_no_weir, None, cfg_walled, [3, 0, 0], 0, 0, 0);
    assert_eq!(vm.read_field::<i32>("obs_cell_z", 0).unwrap(), 2);
    assert_eq!(vm.read_field::<i32>("obs_world_z_q8", 0).unwrap(), 512, "Northlight +Z glass wall Q8 anchor");

    step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [3, 4, 0], 0, 0, 0);
    step_northlight(&mut vm_no_weir, None, cfg_walled, [3, 0, 0], 0, 0, 0);
    assert_eq!(vm.read_field::<i32>("obs_cell_x", 0).unwrap(), 3);
    assert_eq!(vm.read_field::<i32>("obs_cell_z", 0).unwrap(), 3);
    assert_eq!(vm.read_field::<i32>("agent_site_id", 0).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("agent_site_id", 1).unwrap(), 1);

    // Agent 0 fells live conifer at Site 1 (3,3) (cmd=5, paid 5 mJ) while Agent 1 rests!
    step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [5, 0, 0], 0, 0, 0);
    step_northlight(&mut vm_no_weir, None, cfg_walled, [5, 0, 0], 0, 0, 0);
    assert_alcove_occluded(&vm, "phase_b_fell");
    assert_eq!(vm.read_field::<i32>("site_fir", 1).unwrap(), 7, "Site 1 fir decremented 8 -> 7");
    assert_eq!(vm.read_field::<i32>("wood", 1).unwrap(), 5, "Site 1 wood incremented 4 -> 5");
    assert_eq!(vm.read_field::<i32>("site_felled", 1).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("tree_felled_mask", 27).unwrap(), 1, "Cell (3,3) felled mask flipped!");
    assert_ne!(vm.read_field::<i32>("valley_tree_felled_bits", 0).unwrap() & (1 << 1), 0);

    // --- PHASE C: Outdoor Site 5 (3,4) — Cold/Open-Air Controls, Mining, Pyrolysis, Smelting, Steel & Ceramic ---
    // Agent 0 walks south (3,3) -> (3,4) [Site 5: Charcoal Kiln / Bloomery / Mine Adit]
    step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [3, 0, 0], 0, 0, 0);
    step_northlight(&mut vm_no_weir, None, cfg_walled, [3, 0, 0], 0, 0, 0);
    assert_eq!(vm.read_field::<i32>("agent_site_id", 0).unwrap(), 5);

    // Cold-kiln negative controls: pyrolyze (8), smelt (10), ceramic (12) MUST all fail closed at ~300 K!
    for cold_cmd in [8i32, 10, 12] {
        step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [cold_cmd, 0, 0], 0, 0, 0);
        step_northlight(&mut vm_no_weir, None, cfg_walled, [cold_cmd, 0, 0], 0, 0, 0);
    }
    assert_eq!(vm.read_field::<i32>("coke", 5).unwrap(), 0, "Cold pyrolysis MUST fail closed");
    assert_eq!(vm.read_field::<i32>("iron", 5).unwrap(), 0, "Cold smelting MUST fail closed");
    assert_eq!(vm.read_field::<i32>("ceramic_si", 5).unwrap(), 0, "Cold ceramic firing MUST fail closed");

    // Mine 4 subterranean iron ore veins (cmd=9 x 4): crust_fe 16 -> 8, oxide_fe 0 -> 8 (4 Fe2O3)
    for _ in 0..4 {
        step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [9, 0, 0], 0, 0, 0);
        step_northlight(&mut vm_no_weir, None, cfg_walled, [9, 0, 0], 0, 0, 0);
    }
    assert_eq!(vm.read_field::<i32>("mine_depth", 5).unwrap(), 4);
    assert_eq!(vm.read_field::<i32>("extracted_ore", 5).unwrap(), 4);
    assert_eq!(vm.read_field::<i32>("oxide_fe", 5).unwrap(), 8);

    // Fell 4 conifers at Site 5 (cmd=5 x 4): site_fir 8 -> 4, wood 4 -> 8
    for _ in 0..4 {
        step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [5, 0, 0], 0, 0, 0);
        step_northlight(&mut vm_no_weir, None, cfg_walled, [5, 0, 0], 0, 0, 0);
    }
    assert_eq!(vm.read_field::<i32>("wood", 5).unwrap(), 8);
    assert_ne!(vm.read_field::<i32>("valley_tree_felled_bits", 0).unwrap() & (1 << 5), 0);

    // Open-air control: stoke twice with payload=1 (open damper -> T > 623 K), verify pyrolyze (8) FAILS CLOSED
    // in open air while oxidize (16) SUCCEEDS (`wood 8 -> 7, gas 0 -> 1`)!
    step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [7, 0, 0], 1, 0, 0);
    step_northlight(&mut vm_no_weir, None, cfg_walled, [7, 0, 0], 1, 0, 0);
    step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [7, 0, 0], 1, 0, 0);
    step_northlight(&mut vm_no_weir, None, cfg_walled, [7, 0, 0], 1, 0, 0);
    step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [8, 0, 0], 0, 0, 0);
    step_northlight(&mut vm_no_weir, None, cfg_walled, [8, 0, 0], 0, 0, 0);
    assert_eq!(vm.read_field::<i32>("coke", 5).unwrap(), 0, "Open-air pyrolysis MUST fail closed!");

    step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [16, 0, 0], 0, 0, 0);
    step_northlight(&mut vm_no_weir, None, cfg_walled, [16, 0, 0], 0, 0, 0);
    assert_eq!(vm.read_field::<i32>("wood", 5).unwrap(), 7, "Open-air wood oxidation must burn 1 wood");
    assert_eq!(vm.read_field::<i32>("gas", 5).unwrap(), 1);

    // Seal damper (cmd=7, payload=0) & pyrolyze 7 wood -> 7 charcoal (`Matter__pyrolyze`)!
    step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [7, 0, 0], 0, 0, 0);
    step_northlight(&mut vm_no_weir, None, cfg_walled, [7, 0, 0], 0, 0, 0);
    for _ in 0..7 {
        step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [8, 0, 0], 0, 0, 0);
        step_northlight(&mut vm_no_weir, None, cfg_walled, [8, 0, 0], 0, 0, 0);
    }
    assert_eq!(vm.read_field::<i32>("wood", 5).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("coke", 5).unwrap(), 7, "7 charcoal pyrolyzed cleanly!");

    // Stoke Bloomery to >= 1450 K & H >= 47820 -> Smelt #1 (oxide_fe 8->4, coke 7->4, iron 0->4)
    for _ in 0..2 {
        step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [7, 0, 0], 0, 0, 0);
        step_northlight(&mut vm_no_weir, None, cfg_walled, [7, 0, 0], 0, 0, 0);
    }
    let tk_pre_smelt1 = vm.read_field::<i32>("temp_k", 5).unwrap();
    assert!(
        (1450..=1900).contains(&tk_pre_smelt1),
        "Bloomery pre-smelt #1 must sit in physical 1450..1900 K range (got {tk_pre_smelt1} K)"
    );
    step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [10, 0, 0], 0, 0, 0);
    step_northlight(&mut vm_no_weir, None, cfg_walled, [10, 0, 0], 0, 0, 0);
    assert_eq!(vm.read_field::<i32>("iron", 5).unwrap(), 4, "Bloomery smelt #1 -> 4 Fe!");
    assert_eq!(vm.read_field::<i32>("coke", 5).unwrap(), 4);

    // Stoke & Smelt #2 (oxide_fe 4->0, coke 4->1, iron 4->8)
    for _ in 0..3 {
        step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [7, 0, 0], 0, 0, 0);
        step_northlight(&mut vm_no_weir, None, cfg_walled, [7, 0, 0], 0, 0, 0);
    }
    let tk_pre_smelt2 = vm.read_field::<i32>("temp_k", 5).unwrap();
    assert!(
        (1450..=1900).contains(&tk_pre_smelt2),
        "Bloomery pre-smelt #2 must sit in physical 1450..1900 K range (got {tk_pre_smelt2} K)"
    );
    step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [10, 0, 0], 0, 0, 0);
    step_northlight(&mut vm_no_weir, None, cfg_walled, [10, 0, 0], 0, 0, 0);
    assert_eq!(vm.read_field::<i32>("iron", 5).unwrap(), 8, "Bloomery smelt #2 -> 8 Fe!");
    assert_eq!(vm.read_field::<i32>("coke", 5).unwrap(), 1);

    // Reheat after endothermic smelt #2 & Carburize Steel (`Matter__bind_carbon`, cmd=11): coke 1->0, alloy 0->1!
    for _ in 0..2 {
        step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [7, 0, 0], 0, 0, 0);
        step_northlight(&mut vm_no_weir, None, cfg_walled, [7, 0, 0], 0, 0, 0);
    }
    step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [11, 0, 0], 0, 0, 0);
    step_northlight(&mut vm_no_weir, None, cfg_walled, [11, 0, 0], 0, 0, 0);
    assert_eq!(vm.read_field::<i32>("alloy", 5).unwrap(), 1, "Steel carburization -> 1 alloy_C!");
    assert_eq!(vm.read_field::<i32>("coke", 5).unwrap(), 0);

    // Reheat to >= 1300 K & Fire Clay Ceramic (`Matter__kiln_fire`, cmd=12): clay_si 16->14, ceramic_si 0->2 (1 ceramic)!
    step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [7, 0, 0], 0, 0, 0);
    step_northlight(&mut vm_no_weir, None, cfg_walled, [7, 0, 0], 0, 0, 0);
    step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [12, 0, 0], 0, 0, 0);
    step_northlight(&mut vm_no_weir, None, cfg_walled, [12, 0, 0], 0, 0, 0);
    assert_eq!(vm.read_field::<i32>("ceramic_si", 5).unwrap(), 2, "Kiln sintered 1 ceramic (2 Si)!");
    assert_eq!(vm.read_field::<i32>("obs_site_iron", 0).unwrap(), 8);
    assert_eq!(vm.read_field::<i32>("obs_site_alloy", 0).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_site_ceramic", 0).unwrap(), 1);

    // --- PHASE D: Build Stone Weir at River Site 1 (3,3) Raising Upstream River Depth! ---
    // Agent 1 at Site 1 (3,3) executes cmd=13 three times on `vm` (resting on `vm_no_weir`):
    for payload in [0, 0x3421, 0] {
        step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [0, 13, 0], payload, 0, 0);
        step_northlight(&mut vm_no_weir, None, cfg_walled, [0, 0, 0], payload, 0, 0);
        assert_eq!(vm.read_field::<i32>("weir_applied_actor_v1", 1).unwrap(), 2);
        assert_eq!(vm.read_field::<i32>("weir_applied_rock_v1", 1).unwrap(), 1);
        assert_eq!(vm.read_field::<i32>("obs_weir_placed_v1", 1).unwrap(), 1);
        assert_eq!(vm_no_weir.read_field::<i32>("weir_applied_actor_v1", 1).unwrap(), 0);
        assert_eq!(vm_no_weir.read_field::<i32>("weir_applied_rock_v1", 1).unwrap(), 0);
    }
    assert_eq!(vm.read_field::<i32>("weir_stone", 1).unwrap(), 3);
    assert_eq!(vm.read_field::<i32>("weir_height", 27).unwrap(), 3);
    assert_eq!(vm.read_field::<i32>("asm_weir_gate", 1).unwrap(), 1);
    for name in ["asm_counter_a", "asm_counter_b", "asm_counter_pc", "asm_counter_halt"] {
        assert_eq!(vm.read_field::<i32>(name, 1).unwrap(), 0, "Stone work must not invent pin contact");
    }

    // Advance 10 ticks so river hydraulics equilibrate behind the stone weir:
    for _ in 0..10 {
        step_northlight(&mut vm, Some(&mut gpu_session), cfg_walled, [0, 0, 0], 0, 0, 0);
        step_northlight(&mut vm_no_weir, None, cfg_walled, [0, 0, 0], 0, 0, 0);
        assert_alcove_occluded(&vm, "phase_d_weir");
    }
    let upstream_with_weir = vm.read_field::<i32>("reach_water_0", 0).unwrap();
    let upstream_no_weir = vm_no_weir.read_field::<i32>("reach_water_0", 0).unwrap();
    assert!(
        upstream_with_weir >= upstream_no_weir + 60,
        "Stone weir MUST physically raise upstream river depth: with_weir={upstream_with_weir} vs no_weir={upstream_no_weir}"
    );

    // --- PHASE E: Soundproof Occlusion & Zero-Energy Negative Controls ---
    // Agent 0 speaks outdoor token (cmd=6, payload=0x55AA) under soundproof stone partition:
    // Agent 1 (open valley LOS) hears it; Agent 2 (behind stone partition) hears ZERO!
    step_northlight(&mut vm, Some(&mut gpu_session), cfg_soundproof, [6, 0, 0], 0x55AA, 0, 0);
    assert_eq!(vm.read_field::<i32>("obs_peer_tok", 1).unwrap(), 0x55AA, "Outdoor Agent 1 hears Agent 0");
    assert_eq!(vm.read_field::<i32>("obs_peer_sees_spk", 1).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_peer_sees_spk", 2).unwrap(), 0, "Alcove Agent 2 LOS blocked");
    assert_eq!(vm.read_field::<i32>("obs_peer_recv_uj", 2).unwrap(), 0, "Soundproof Alcove recv_uj == 0");
    assert_eq!(vm.read_field::<i32>("obs_peer_tok", 2).unwrap(), 0, "Soundproof Alcove hears ZERO");

    // Zero-energy fail-closed control: override energy to 0 mJ on tick 1 -> walking/chopping fail closed!
    let mut vm_zero_e = spawn_cpu();
    let cfg_zero = pack_valley_cfg(true, false, Some(0));
    step_northlight(&mut vm_zero_e, None, cfg_zero, [3, 3, 2], 0, 0, 0);
    assert_eq!(vm_zero_e.read_field::<i32>("agent_z", 0).unwrap(), 1, "Zero-energy Agent 0 cannot move");
    assert_eq!(vm_zero_e.read_field::<i32>("agent_z", 1).unwrap(), 2, "Zero-energy Agent 1 cannot move");
    assert_eq!(vm_zero_e.read_field::<i32>("agent_x", 2).unwrap(), 0, "Zero-energy Agent 2 cannot move");
    assert_eq!(vm_zero_e.read_field::<i32>("res_energy_mj", 0).unwrap(), 0);

    println!(
        "[phase45_northlight_living] 0-LSB Wasmtime=={adapter_name} causal chain PASS: felled_bits=0x{:x}, mine_depth=4, iron=8, steel_alloy=1, ceramic=1, upstream_river_depth={upstream_with_weir} vs no_weir={upstream_no_weir}",
        vm.read_field::<i32>("valley_tree_felled_bits", 0).unwrap()
    );
}

#[test]
fn northlight_living_bloomery_thermal_equilibrium_and_no_iron_vaporization() {
    const IRON_BOILING_POINT_K: i32 = 3134;

    let mut w = worker();
    let linked = w
        .link_file(&northlight_living_path(), NORTHLIGHT_LIVING_WORLD.as_bytes())
        .unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let abi = w
        .request(Operation::Inspect, &linked.artifact, "abi")
        .unwrap();
    let wasm = w
        .request(Operation::Inspect, &linked.artifact, "wasm")
        .unwrap();
    let wgsl = w
        .request(Operation::Inspect, &linked.artifact, "wgsl")
        .unwrap();
    let init_state = World::load_checked(&mut w, &linked.artifact)
        .unwrap()
        .state()
        .to_vec();

    let ctx = GpuContext::acquire().expect("GPU/Vulkan adapter required");
    let manifest = || CartridgeManifest::parse(&abi.metadata).unwrap();
    let mut vm = WrelaHost::with_layout(manifest().layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest())
        .unwrap();
    vm.state_mut().copy_from_slice(&init_state);
    let mut gpu_session = WrelaGpuSession::new(
        ctx,
        std::str::from_utf8(&wgsl.artifact).unwrap(),
        &wgsl.metadata,
        manifest(),
    )
    .unwrap();

    let cfg = pack_valley_cfg(true, false, None);
    // Walk Agent 0 from Study (3,1) -> (3,2) -> (3,3) -> (3,4) [Site 5]:
    for _ in 0..3 {
        step_northlight(&mut vm, Some(&mut gpu_session), cfg, [3, 0, 0], 0, 0, 0);
    }
    assert_eq!(vm.read_field::<i32>("agent_site_id", 0).unwrap(), 5);

    // Continuously pump bellows (cmd=7, sealed damper) for 16 ticks:
    // Stefan-Boltzmann T^4 radiation + linear wall conductance + 1950 K flame transfer MUST settle
    // monotonically into a physical 1300..1900 K bloomery steady state and NEVER vaporize iron (< 3134 K)!
    let mut max_temp_k = 0i32;
    let mut steady_temps = Vec::new();
    for tick in 1..=16 {
        step_northlight(&mut vm, Some(&mut gpu_session), cfg, [7, 0, 0], 0, 0, 0);
        let tk = vm.read_field::<i32>("temp_k", 5).unwrap();
        max_temp_k = max_temp_k.max(tk);
        assert!(
            tk < IRON_BOILING_POINT_K,
            "Bloomery tick {tick} exceeded iron boiling point 3134 K: {tk} K"
        );
        assert!(
            tk <= 1900,
            "Bloomery tick {tick} exceeded physical upper bound 1900 K: {tk} K"
        );
        if tick >= 6 {
            steady_temps.push(tk);
        }
    }
    let min_steady = *steady_temps.iter().min().unwrap();
    let max_steady = *steady_temps.iter().max().unwrap();
    assert!(
        min_steady >= 1300 && max_steady <= 1900,
        "Steady-state bloomery temp must stay in 1300..1900 K: {steady_temps:?}"
    );
    let sink_hot = vm.read_field::<i32>("ambient_sink_mj", 5).unwrap();
    assert!(
        sink_hot > 0,
        "Wall conduction + radiation must transfer heat into conserved ambient_sink_mj while stoking"
    );

    // Stop bellows for 16 ticks: radiative + conductive wall loss MUST cool the kiln monotonically
    // back toward ambient 300 K without ever dropping below ambient 300 K!
    let mut prev_tk = vm.read_field::<i32>("temp_k", 5).unwrap();
    for tick in 1..=16 {
        step_northlight(&mut vm, Some(&mut gpu_session), cfg, [0, 0, 0], 0, 0, 0);
        let tk = vm.read_field::<i32>("temp_k", 5).unwrap();
        assert!(
            tk < prev_tk,
            "Idle kiln must cool monotonically via wall loss (tick {tick}: {prev_tk} -> {tk})"
        );
        assert!(tk >= 300, "Kiln must never cool below ambient 300 K: {tk}");
        prev_tk = tk;
    }
    assert!(
        prev_tk < 900,
        "Kiln should cool substantially after 16 idle ticks (got {prev_tk} K)"
    );
    assert!(
        vm.read_field::<i32>("ambient_sink_mj", 5).unwrap() > sink_hot,
        "Passive cooling must conserve lost heat into ambient_sink_mj"
    );

    println!(
        "[phase45_northlight_living] Bloomery thermal equilibrium PASS: steady={min_steady}..{max_steady} K (max={max_temp_k} K << 3134 K Fe bp), cooled_to={prev_tk} K"
    );
}

#[test]
fn northlight_living_spatial_check_cli() {
    let wrela_bin = env!("CARGO_BIN_EXE_wrela");
    let oracle_s = oracle_path().to_str().unwrap().to_string();
    let nl_s = northlight_living_path().to_str().unwrap().to_string();
    let out = Command::new(wrela_bin)
        .args(["spatial", "--check", &nl_s, "--oracle", &oracle_s])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "wrela spatial --check NorthlightLiving failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}


#[test]
fn northlight_stone_receipt_tracks_paid_local_transfer_and_never_drives_pins() {
    let src = NORTHLIGHT_LIVING_WORLD.as_bytes();
    let mut w = OracleClient::discover(None).unwrap().spawn_worker().unwrap();
    let linked = w.link_file(&northlight_living_path(), src).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let abi = w.request(Operation::Inspect, &linked.artifact, "abi").unwrap();
    let wasm = w.request(Operation::Inspect, &linked.artifact, "wasm").unwrap();
    let initial = World::load_checked(&mut w, &linked.artifact).unwrap();
    let spawn = || {
        let m = CartridgeManifest::parse(&abi.metadata).unwrap();
        let mut vm = WrelaHost::with_layout(m.layout().into())
            .unwrap()
            .instantiate_cartridge(&wasm.artifact, &wasm.metadata, m)
            .unwrap();
        vm.state_mut().copy_from_slice(initial.state());
        vm
    };
    let cfg = pack_valley_cfg(true, true, None);
    let site = 2; // Terrace lane 1 walks south from (4,2) to (4,3).
    let step = |vm: &mut WrelaInstance, cfg, actions| {
        step_northlight(vm, None, cfg, actions, 0x3421, 0, 0);
        // External op 13 places stone; the same number would be a raw
        // Body21 turn. It must not appear as a native settled act.
        for lane in 0..3 {
            assert_eq!(vm.read_field::<i32>("Body__action", lane).unwrap(), 0);
        }
        for name in ["asm_counter_a", "asm_counter_b", "asm_counter_pc", "asm_counter_halt"] {
            for st in 0..16 {
                assert_eq!(vm.read_field::<i32>(name, st).unwrap(), 0, "{name}[{st}]");
            }
        }
    };
    let receipt = |vm: &WrelaInstance, actor, stones| {
        assert_eq!(vm.read_field::<i32>("weir_applied_actor_v1", site).unwrap(), actor);
        assert_eq!(vm.read_field::<i32>("weir_applied_rock_v1", site).unwrap(), stones);
        for lane in 0..3 {
            assert_eq!(vm.read_field::<i32>("obs_weir_placed_v1", lane).unwrap(), if lane == 1 { stones } else { 0 });
        }
    };

    let mut vm = spawn();
    step(&mut vm, cfg, [0, 0, 13]); // Remote Alcove cannot fabricate a receipt anywhere.
    receipt(&vm, 0, 0);
    for st in 0..16 {
        assert_eq!(vm.read_field::<i32>("weir_applied_rock_v1", st).unwrap(), 0);
    }
    step(&mut vm, cfg, [0, 3, 0]);
    assert_eq!(vm.read_field::<i32>("agent_site_id", 1).unwrap(), site as i32);
    step(&mut vm, cfg, [0, 7, 0]); // Other paid, colocated action.
    assert_eq!(vm.read_field::<i32>("Teleop__paid", 1).unwrap(), 7);
    receipt(&vm, 0, 0);
    step(&mut vm, cfg, [0, 65_549, 0]); // Low bits of op 13 don't grant a placement.
    assert_eq!(vm.read_field::<i32>("Teleop__paid", 1).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("rock", site).unwrap(), 8);
    receipt(&vm, 0, 0);
    for n in 1..=8 {
        step(&mut vm, cfg, [0, 13, 0]);
        receipt(&vm, 2, 1);
        assert_eq!(vm.read_field::<i32>("rock", site).unwrap(), 8 - n);
        assert_eq!(vm.read_field::<i32>("weir_stone", site).unwrap(), n);
    }
    step(&mut vm, cfg, [0, 13, 0]); // Paid attempt; no remaining rock means no material receipt.
    assert_eq!(vm.read_field::<i32>("Teleop__paid", 1).unwrap(), 13);
    receipt(&vm, 0, 0);

    let mut empty_energy = spawn();
    let low = pack_valley_cfg(true, true, Some(7));
    step(&mut empty_energy, low, [0, 3, 0]); // Get there with 5 mJ, at Layer A floor.
    assert_eq!(empty_energy.read_field::<i32>("agent_site_id", 1).unwrap(), site as i32);
    step(&mut empty_energy, low, [0, 13, 0]);
    assert_eq!(empty_energy.read_field::<i32>("Teleop__paid", 1).unwrap(), 0);
    assert_eq!(empty_energy.read_field::<i32>("rock", site).unwrap(), 8);
    receipt(&empty_energy, 0, 0);

    let leaked_op = NORTHLIGHT_LIVING_WORLD.replace(
        "store mind_craft_hint[a] = safe_intent;",
        "store mind_craft_hint[a] = Teleop__paid[a];",
    );
    assert_ne!(leaked_op, NORTHLIGHT_LIVING_WORLD);
    let linked = w
        .link_file(&northlight_living_path(), leaked_op.as_bytes())
        .unwrap();
    let checked = if linked.accepted {
        w.request(Operation::Check, &linked.artifact, "").unwrap()
    } else {
        linked
    };
    assert!(!checked.accepted, "BlanketScope admitted a raw external operation");
    assert!(checked.metadata.to_string().contains("E3005"), "{}", checked.metadata);
}
