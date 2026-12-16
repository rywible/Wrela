//! Phase 45 M16 Multi-Resident Alien Village (`VillageDialogue.Wrela`) Verification Suite:
//!   1. Checked 3-resident courtyard cartridge (`cartridges/showcase/VillageDialogue.Wrela`):
//!      - `wrela check`, `wrela prove --v2 --require-all --require-integer` (2/2 static proofs:
//!        `human_energy_closed == 20000` and `residents_energy_closed == 60000`),
//!      - `wrela inspect --stage isolation` (`owners: 3`, `privateHistory: true`,
//!        `physicalDependencies: false`),
//!      - 6-path bit-exact parity (`Typed`, `ParIR`, `AuditWasm`, `Wasmtime`, `WGSL`, `2-step SRAM WGSL`,
//!        `sram_shared_bytes <= 16_384`),
//!      - BlanketScope telepathy negative mutant + BOTH conservation leak mutants.
//!   2. Physical 3D courtyard acoustics, movable visitor, SDF dual-LOS, partial stone alcove
//!      partition, resident-to-resident peer speech, physical `WaveScroll` library shelf,
//!      and fail-closed zero-energy controls across all 3 residents (`Agent 0` Open Study Hearth,
//!      `Agent 1` Mill/Riverbank Terrace, `Agent 2` Library Alcove).
//!   3. Live 3-resident 3,252,500-param `RealMindDialogueResident` (`AgentMindV2`) integration
//!      strictly driven by `@sensorium` packets emitted by compiled `VillageDialogue.Wrela`:
//!      courtyard teaching reaches Hearth & Terrace (`>= 7/9` unseen 3-word compositional recovery)
//!      while Library Alcove behind the physical SDF stone partition remains isolated (`0/9`),
//!      and walking the visitor into the Alcove flips dual-LOS & acoustics cleanly onto Alcove!

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use wrela_cli::inspect::WatchPrograms;
use wrela_flash::gutenberg_pack::{
    pack_curriculum_to_cold_bank, starter_curriculum_corpus, CurriculumStage, LibraryAccessPolicy,
    LibraryPager,
};
use wrela_flash::{FLASH_SLAB_MIN_BYTES, OpfsMemorySlabStore};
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

const VILLAGE_WORLD: &str = include_str!("../../../cartridges/showcase/VillageDialogue.Wrela");

const COLORS: [&str; 3] = ["red", "blue", "green"];
const SHAPES: [&str; 3] = ["cube", "sphere", "prism"];
const MATERIALS: [&str; 3] = ["wood", "stone", "glass"];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn village_path() -> PathBuf {
    root().join("cartridges/showcase/VillageDialogue.Wrela")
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

fn pack_village_cfg(
    wall_present: bool,
    soundproof_wall: bool,
    energy_override_mj: Option<u16>,
    scroll_cmd: u8,
) -> i32 {
    let e_field: i32 = match energy_override_mj {
        None => 0,
        Some(e) => i32::from(e) + 1,
    };
    i32::from(wall_present)
        | (i32::from(soundproof_wall) << 1)
        | ((e_field & 4095) << 2)
        | (i32::from(scroll_cmd & 3) << 14)
}

fn pack_speaker_pos(x_dm: i32, z_dm: i32) -> i32 {
    let bx = (x_dm + 2048).clamp(0, 4095);
    let bz = (z_dm + 2048).clamp(0, 4095);
    bx | (bz << 12) | (1 << 24)
}

fn pack_speaker_cmd(
    token_count: u8,
    token_intensity_mj: u8,
    pointed_obj_id: u8,
    speaker_source: u8,
) -> i32 {
    i32::from(token_count)
        | (i32::from(token_intensity_mj) << 8)
        | (i32::from(pointed_obj_id) << 16)
        | (i32::from(speaker_source & 3) << 24)
}

fn pack_chess_cmd(op: u8, src_sq: u8, dst_sq: u8, actor: u8) -> i32 {
    i32::from(op & 3)
        | (i32::from(src_sq & 63) << 2)
        | (i32::from(dst_sq & 63) << 8)
        | (i32::from(actor & 3) << 14)
}

fn pack_library_cmd(
    lib_op: u8,
    vol_id: u16,
    page_idx: u8,
    license_open: bool,
    eval_unlocked: bool,
) -> i32 {
    i32::from(lib_op & 3)
        | (i32::from(vol_id & 16383) << 2)
        | (i32::from(page_idx & 7) << 16)
        | (i32::from(license_open) << 19)
        | (i32::from(eval_unlocked) << 20)
}

fn assert_village_conservation(vm: &WrelaInstance) {
    let he = vm.read_field::<i32>("human_energy_mj", 0).unwrap();
    let hr = vm.read_field::<i32>("human_reserve_mj", 0).unwrap();
    let hh = vm.read_field::<i32>("human_heat_mj", 0).unwrap();
    let ha = vm.read_field::<i32>("human_acoustic_mj", 0).unwrap();
    assert!(
        he >= 0 && hr >= 0 && hh >= 0 && ha >= 0 && he + hr + hh + ha == 20_000,
        "human_energy_closed drift: {he}+{hr}+{hh}+{ha}"
    );
    let mut r_sum = 0i32;
    for a in 0..3 {
        let re = vm.read_field::<i32>("res_energy_mj", a).unwrap();
        let rr = vm.read_field::<i32>("res_reserve_mj", a).unwrap();
        let rh = vm.read_field::<i32>("res_heat_mj", a).unwrap();
        let ra = vm.read_field::<i32>("res_acoustic_mj", a).unwrap();
        assert!(
            re >= 0 && rr >= 0 && rh >= 0 && ra >= 0 && re + rr + rh + ra == 20_000,
            "resident {a} energy drift: {re}+{rr}+{rh}+{ra}"
        );
        r_sum += re + rr + rh + ra;
    }
    assert_eq!(r_sum, 60_000, "residents_energy_closed drift");
    let mut p_sum = 0i32;
    for p in 0..32 {
        let ob = vm.read_field::<i32>("piece_on_board", p).unwrap();
        let tr = vm.read_field::<i32>("piece_in_tray", p).unwrap();
        assert!(
            ob >= 0 && tr >= 0 && ob + tr == 1,
            "chess piece {p} conservation drift: on_board={ob} in_tray={tr}"
        );
        p_sum += ob + tr;
    }
    assert_eq!(p_sum, 32, "chess_pieces_closed drift");
}

fn step_village_ext(
    vm: &mut WrelaInstance,
    cfg: i32,
    pos: i32,
    cmd: i32,
    toks: [i32; 3],
    chess_cmd: i32,
    library_cmd: i32,
) {
    assert!(vm.push_channel("village_cfg", &cfg.to_le_bytes()).unwrap());
    assert!(vm.push_channel("speaker_pos", &pos.to_le_bytes()).unwrap());
    assert!(vm.push_channel("speaker_cmd", &cmd.to_le_bytes()).unwrap());
    assert!(vm.push_channel("speaker_tok0", &toks[0].to_le_bytes()).unwrap());
    assert!(vm.push_channel("speaker_tok1", &toks[1].to_le_bytes()).unwrap());
    assert!(vm.push_channel("speaker_tok2", &toks[2].to_le_bytes()).unwrap());
    assert!(vm.push_channel("chess_cmd", &chess_cmd.to_le_bytes()).unwrap());
    assert!(vm.push_channel("library_cmd", &library_cmd.to_le_bytes()).unwrap());
    vm.step_v2(100_000_000).unwrap();
    assert_village_conservation(vm);
}

fn step_village(
    vm: &mut WrelaInstance,
    cfg: i32,
    pos: i32,
    cmd: i32,
    toks: [i32; 3],
) {
    assert!(vm.push_channel("village_cfg", &cfg.to_le_bytes()).unwrap());
    assert!(vm.push_channel("speaker_pos", &pos.to_le_bytes()).unwrap());
    assert!(vm.push_channel("speaker_cmd", &cmd.to_le_bytes()).unwrap());
    assert!(vm.push_channel("speaker_tok0", &toks[0].to_le_bytes()).unwrap());
    assert!(vm.push_channel("speaker_tok1", &toks[1].to_le_bytes()).unwrap());
    assert!(vm.push_channel("speaker_tok2", &toks[2].to_le_bytes()).unwrap());
    vm.step_v2(100_000_000).unwrap();
    assert_village_conservation(vm);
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
fn village_dialogue_check_prove_isolation_six_path_and_negative_mutants() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    let wrela_bin = env!("CARGO_BIN_EXE_wrela");
    let oracle_s = oracle_path().to_str().unwrap().to_string();
    let vil_s = village_path().to_str().unwrap().to_string();

    // 1a. Live `wrela check`
    let chk = Command::new(wrela_bin)
        .args(["check", &vil_s, "--oracle", &oracle_s])
        .output()
        .unwrap();
    assert!(
        chk.status.success(),
        "wrela check VillageDialogue failed: {}",
        String::from_utf8_lossy(&chk.stderr)
    );

    // 1b. Live `wrela prove --v2 --require-all --require-integer` (3/3 static proofs!)
    let prv = Command::new(wrela_bin)
        .args([
            "prove",
            &vil_s,
            "--v2",
            "--require-all",
            "--require-integer",
            "human_energy_closed",
            "--require-integer",
            "residents_energy_closed",
            "--require-integer",
            "chess_pieces_closed",
            "--oracle",
            &oracle_s,
        ])
        .output()
        .unwrap();
    let prv_out = String::from_utf8_lossy(&prv.stdout);
    assert!(
        prv.status.success(),
        "wrela prove VillageDialogue failed:\n{prv_out}\n{}",
        String::from_utf8_lossy(&prv.stderr)
    );
    assert!(
        prv_out.contains("world=VillageDialogue proved=3/3 route=v2"),
        "{prv_out}"
    );

    // 1c. Live `wrela inspect --stage isolation` (3 owners, privateHistory: true, physicalDependencies: false)
    let iso = Command::new(wrela_bin)
        .args(["inspect", &vil_s, "--stage", "isolation", "--oracle", &oracle_s])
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
    let linked = w.link_file(&village_path(), VILLAGE_WORLD.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let rep = compare_all_six_paths(&mut programs, &mut w, &linked.artifact, 6, &mut gpu);
    assert_eq!(rep["verified"].as_array().unwrap().len(), 6);
    let shared_bytes = rep["sram"]["sharedBytes"].as_u64().unwrap();
    assert!(shared_bytes <= 16_384);

    // 3. BlanketScope telepathy negative mutant (reading @world `human_x_dm` inside `policy blanket(a)`):
    let telepathy_src = VILLAGE_WORLD.replace(
        "store mind_ticks_seen[a] = mind_ticks_seen[a] + 1;",
        "store mind_ticks_seen[a] = mind_ticks_seen[a] + human_x_dm[agent_village[a]];",
    );
    assert_ne!(telepathy_src, VILLAGE_WORLD);
    let tel = w.link_file(&village_path(), telepathy_src.as_bytes()).unwrap();
    let tel_rejected = if !tel.accepted {
        true
    } else {
        !w.request(Operation::Check, &tel.artifact, "").unwrap().accepted
    };
    assert!(
        tel_rejected,
        "BlanketScope MUST reject human_x_dm read inside policy blanket(a)!"
    );

    // 4. ALL 3 conservation leak mutants MUST trip their exact named laws:
    let human_leak = VILLAGE_WORLD.replace(
        "store human_heat_mj[v] = human_heat_mj[v] + spent;",
        "store human_heat_mj[v] = human_heat_mj[v];",
    );
    let resident_leak = VILLAGE_WORLD.replace(
        "store res_heat_mj[a] = res_heat_mj[a] + spent;",
        "store res_heat_mj[a] = res_heat_mj[a];",
    );
    let chess_leak = VILLAGE_WORLD.replace(
        "store piece_in_tray[p] = piece_in_tray[p] + cap_mv;",
        "store piece_in_tray[p] = piece_in_tray[p];",
    );
    for (label, mutated, expected_law, src, ccmd) in [
        ("human_energy_leak", human_leak, "human_energy_closed", 0u8, 0i32),
        ("resident_energy_leak", resident_leak, "residents_energy_closed", 1u8, 0i32),
        (
            "chess_piece_leak",
            chess_leak,
            "chess_pieces_closed",
            0u8,
            pack_chess_cmd(1, 0, 59, 0),
        ),
    ] {
        assert_ne!(mutated, VILLAGE_WORLD);
        let ml = w.link_file(&village_path(), mutated.as_bytes()).unwrap();
        assert!(ml.accepted, "{}", ml.metadata);
        let mut world = World::load_checked(&mut w, &ml.artifact).unwrap();
        let cfg = pack_village_cfg(true, false, None, 0);
        let pos = pack_speaker_pos(0, 0);
        let cmd = pack_speaker_cmd(2, 4, 5, src);
        for _ in 0..2 {
            assert!(world.push_channel("village_cfg", &cfg.to_le_bytes()).unwrap());
            assert!(world.push_channel("speaker_pos", &pos.to_le_bytes()).unwrap());
            assert!(world.push_channel("speaker_cmd", &cmd.to_le_bytes()).unwrap());
            assert!(world.push_channel("speaker_tok0", &101i32.to_le_bytes()).unwrap());
            assert!(world.push_channel("speaker_tok1", &102i32.to_le_bytes()).unwrap());
            assert!(world.push_channel("speaker_tok2", &0i32.to_le_bytes()).unwrap());
            assert!(world.push_channel("chess_cmd", &ccmd.to_le_bytes()).unwrap());
            assert!(world.push_channel("library_cmd", &0i32.to_le_bytes()).unwrap());
        }
        let m_rep = world.cross_check(2).unwrap();
        assert_eq!(m_rep["lawViolation"], true, "mutant {label} MUST trip lawViolation");
        assert!(
            m_rep["lawMonitor"][expected_law]["firstFailedStep"].is_number(),
            "mutant {label} must trip {expected_law}: {}",
            m_rep["lawMonitor"]
        );
    }

    println!(
        "[phase45_village_dialogue] VillageDialogue proved=3/3 owners=3 privateHistory=true six_path=6 sram_shared_bytes={shared_bytes}"
    );
}

#[test]
fn village_dialogue_spatial_acoustics_dual_los_alcove_wall_peer_speech_and_wavescroll() {
    let mut w = worker();
    let linked = w.link_file(&village_path(), VILLAGE_WORLD.as_bytes()).unwrap();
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

    // 1. Visitor in Open Courtyard (0, 0) with partial stone alcove wall present, normal 4 mJ/tok:
    //    - Agent 0 (Hearth, 4.0 m): clear dual-LOS, loud open acoustics (250 uJ).
    //    - Agent 1 (Terrace, 6.7 m): clear dual-LOS, quieter 1/r^2 acoustics (88 uJ < 250 uJ).
    //    - Agent 2 (Library Alcove, 10.7 m behind stone partition): sees gallery shelf (sees_referent=1),
    //      CANNOT see speaker (sees_speaker=0 -> dual_los=0, zero visual signature!), and silent (<40 uJ)!
    let mut vm = spawn();
    let cfg_wall = pack_village_cfg(true, false, None, 0);
    let cfg_soundproof = pack_village_cfg(true, true, None, 0);
    let cfg_open = pack_village_cfg(false, false, None, 0);
    let pos_courtyard = pack_speaker_pos(0, 0);
    let pos_alcove = pack_speaker_pos(-90, 10);
    let pos_doorway = pack_speaker_pos(-55, 130);

    step_village(
        &mut vm,
        cfg_wall,
        pos_courtyard,
        pack_speaker_cmd(3, 4, 14, 0),
        [1001, 1002, 1003],
    );
    assert_eq!(vm.read_field::<i32>("obs_dual_los", 0).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_dual_los", 1).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_sees_speaker", 2).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_sees_referent", 2).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_dual_los", 2).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_heard_count", 0).unwrap(), 3);
    assert_eq!(vm.read_field::<i32>("obs_heard_count", 1).unwrap(), 3);
    assert_eq!(vm.read_field::<i32>("obs_heard_count", 2).unwrap(), 0);
    let uj0 = vm.read_field::<i32>("obs_recv_uj", 0).unwrap();
    let uj1 = vm.read_field::<i32>("obs_recv_uj", 1).unwrap();
    let uj2 = vm.read_field::<i32>("obs_recv_uj", 2).unwrap();
    assert!(uj0 > uj1 && uj1 >= 40 && uj2 < 40, "1/r^2 ordering failed: {uj0}, {uj1}, {uj2}");
    let pkt0: [i16; 24] = vm.read_field("obs_packet", 0).unwrap();
    let pkt2: [i16; 24] = vm.read_field("obs_packet", 2).unwrap();
    assert!(pkt0[0..8].iter().any(|&b| b != 0), "Hearth must perceive physical signature");
    assert!(pkt2[0..8].iter().all(|&b| b == 0), "Alcove behind stone wall MUST get 0 signature");

    // 2. Raised voice (16 mJ/tok) through standard stone wall vs soundproof wall:
    //    Alcove hears muffled through stone (800‰) while still visually occluded; soundproof -> 0 uJ!
    step_village(
        &mut vm,
        cfg_wall,
        pos_courtyard,
        pack_speaker_cmd(3, 16, 14, 0),
        [2001, 2002, 2003],
    );
    assert_eq!(vm.read_field::<i32>("obs_wall_trans", 2).unwrap(), 800);
    assert_eq!(vm.read_field::<i32>("obs_heard_count", 2).unwrap(), 3);
    assert_eq!(vm.read_field::<i32>("obs_dual_los", 2).unwrap(), 0);
    step_village(
        &mut vm,
        cfg_soundproof,
        pos_courtyard,
        pack_speaker_cmd(3, 16, 14, 0),
        [2001, 2002, 2003],
    );
    assert_eq!(vm.read_field::<i32>("obs_wall_trans", 2).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_recv_uj", 2).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_heard_count", 2).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_heard_count", 0).unwrap(), 3);

    // 3. Movable Visitor walks INTO Library Alcove (-90, 10):
    //    Alcove (Agent 2) now has clear dual-LOS + open 400 uJ acoustics, while Hearth & Terrace are occluded!
    step_village(
        &mut vm,
        cfg_wall,
        pos_alcove,
        pack_speaker_cmd(2, 4, 14, 0),
        [3001, 3002, 0],
    );
    assert_eq!(vm.read_field::<i32>("obs_dual_los", 2).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_wall_trans", 2).unwrap(), 1000);
    assert_eq!(vm.read_field::<i32>("obs_heard_count", 2).unwrap(), 2);
    assert!(vm.read_field::<i32>("obs_recv_uj", 2).unwrap() >= 350);
    assert_eq!(vm.read_field::<i32>("obs_sees_speaker", 0).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_dual_los", 0).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_sees_speaker", 1).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_dual_los", 1).unwrap(), 0);

    // 4. Movable Visitor walks to North Doorway (-55, 130) past the partial partition (z > 90):
    //    ALL 3 residents simultaneously achieve dual_los == 1!
    step_village(
        &mut vm,
        cfg_wall,
        pos_doorway,
        pack_speaker_cmd(1, 8, 14, 0),
        [4001, 0, 0],
    );
    for a in 0..3 {
        assert_eq!(
            vm.read_field::<i32>("obs_dual_los", a).unwrap(),
            1,
            "Doorway speaker at (-55, 130) must give dual_los=1 to agent {a}"
        );
    }

    // 5. Resident -> Other Residents Physical Acoustic Propagation (src = 1, 3):
    let h_before = vm.read_field::<i32>("human_energy_mj", 0).unwrap();
    let r0_before = vm.read_field::<i32>("res_energy_mj", 0).unwrap();
    step_village(
        &mut vm,
        cfg_wall,
        pos_courtyard,
        pack_speaker_cmd(2, 4, 255, 1), // Agent 0 (Hearth) speaks at 4 mJ/tok
        [5001, 5002, 0],
    );
    // Deducts strictly from Agent 0's own energy ledger (`2 + 2*2 + 2*4 = 14 mJ`), human untouched!
    assert_eq!(vm.read_field::<i32>("human_energy_mj", 0).unwrap(), h_before);
    assert_eq!(vm.read_field::<i32>("res_energy_mj", 0).unwrap(), r0_before - 14);
    assert_eq!(vm.read_field::<i32>("obs_heard_count", 0).unwrap(), 0); // no self-echo
    assert_eq!(vm.read_field::<i32>("obs_heard_count", 1).unwrap(), 2); // Terrace hears Hearth!
    assert_eq!(vm.read_field::<i32>("obs_tok0", 1).unwrap(), 5001);
    assert_eq!(vm.read_field::<i32>("obs_heard_count", 2).unwrap(), 0); // Alcove silent at 4 mJ across stone!

    // Agent 0 raises voice to 8 mJ/tok -> Alcove now hears muffled (64 uJ >= 40) through stone!
    step_village(
        &mut vm,
        cfg_wall,
        pos_courtyard,
        pack_speaker_cmd(2, 8, 255, 1),
        [6001, 6002, 0],
    );
    assert_eq!(vm.read_field::<i32>("obs_heard_count", 2).unwrap(), 2);
    assert_eq!(vm.read_field::<i32>("obs_tok0", 2).unwrap(), 6001);
    assert_eq!(vm.read_field::<i32>("obs_wall_trans", 2).unwrap(), 800);

    // Agent 2 (Alcove) replies at 8 mJ/tok -> Hearth hears muffled (64 uJ), Terrace (16 m) is silent!
    let r2_before = vm.read_field::<i32>("res_energy_mj", 2).unwrap();
    step_village(
        &mut vm,
        cfg_wall,
        pos_courtyard,
        pack_speaker_cmd(2, 8, 255, 3),
        [7001, 7002, 0],
    );
    assert_eq!(vm.read_field::<i32>("res_energy_mj", 2).unwrap(), r2_before - 22);
    assert_eq!(vm.read_field::<i32>("obs_heard_count", 0).unwrap(), 2);
    assert_eq!(vm.read_field::<i32>("obs_tok0", 0).unwrap(), 7001);
    assert_eq!(vm.read_field::<i32>("obs_heard_count", 1).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_heard_count", 2).unwrap(), 0);

    // 6. Physical WaveScroll Library Shelf (inscribe 0x1357_2468, read gated by alcove partition):
    step_village(
        &mut vm,
        pack_village_cfg(true, false, None, 2),
        pos_alcove,
        pack_speaker_cmd(0, 4, 255, 0),
        [0x1357_2468, 0, 0],
    );
    for a in 0..3 {
        assert_eq!(vm.read_field::<i32>("obs_scroll_out", a).unwrap(), 0);
    }
    step_village(
        &mut vm,
        pack_village_cfg(true, false, None, 1),
        pos_alcove,
        pack_speaker_cmd(0, 4, 255, 0),
        [0, 0, 0],
    );
    assert_eq!(vm.read_field::<i32>("obs_scroll_out", 2).unwrap(), 0x1357_2468);
    assert_eq!(vm.read_field::<i32>("obs_scroll_out", 0).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_scroll_out", 1).unwrap(), 0);
    step_village(
        &mut vm,
        pack_village_cfg(false, false, None, 1),
        pos_courtyard,
        pack_speaker_cmd(0, 4, 255, 0),
        [0, 0, 0],
    );
    for a in 0..3 {
        assert_eq!(vm.read_field::<i32>("obs_scroll_out", a).unwrap(), 0x1357_2468);
    }

    // 6b. Open courtyard control (`wall_present = 0`): Alcove gains clear dual-LOS from courtyard!
    step_village(
        &mut vm,
        cfg_open,
        pos_courtyard,
        pack_speaker_cmd(3, 8, 14, 0),
        [8001, 8002, 8003],
    );
    assert_eq!(vm.read_field::<i32>("obs_dual_los", 2).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_wall_trans", 2).unwrap(), 1000);
    assert_eq!(vm.read_field::<i32>("obs_heard_count", 2).unwrap(), 3);

    // 7. Fail-closed zero-energy emission controls (both human src=0 and resident src=1):
    for src in [0u8, 1u8] {
        let mut vm_z = spawn();
        step_village(
            &mut vm_z,
            pack_village_cfg(false, false, Some(0), 0),
            pos_courtyard,
            pack_speaker_cmd(3, 4, 5, src),
            [9001, 9002, 9003],
        );
        for a in 0..3 {
            assert_eq!(
                vm_z.read_field::<i32>("obs_heard_count", a).unwrap(),
                0,
                "Zero-energy src={src} MUST fail closed with 0 heard tokens for agent {a}"
            );
        }
    }
    println!(
        "[phase45_village_dialogue] Spatial acoustics/LOS/alcove/peer/WaveScroll PASS: courtyard uj=({uj0},{uj1},{uj2}), alcove_reversal=true, doorway_all3=true, peer_speech=true"
    );
}

#[test]
fn village_dialogue_drives_3_distinct_3m_agent_mind_v2_residents_with_alcove_occlusion_and_peer_hearing() {
    let mut w = worker();
    let linked = w.link_file(&village_path(), VILLAGE_WORLD.as_bytes()).unwrap();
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

    // Deterministic opaque token <-> symbol codec (matching phase43_wrela_live_mind.rs)
    let mut sym_to_id: BTreeMap<String, i32> = BTreeMap::new();
    let mut id_to_sym: BTreeMap<i32, String> = BTreeMap::new();
    let mut next_id = 100i32;
    for &word in COLORS.iter().chain(SHAPES.iter()).chain(MATERIALS.iter()) {
        sym_to_id.insert(word.to_string(), next_id);
        id_to_sym.insert(next_id, word.to_string());
        next_id += 1;
    }

    // 3 distinct genuine 3,252,500-param `RealMindDialogueResident`s with distinct seeds & private memory!
    let mut residents = [
        RealMindDialogueResident::new(0, 4501),
        RealMindDialogueResident::new(1, 4502),
        RealMindDialogueResident::new(2, 4503),
    ];
    for r in &residents {
        assert_eq!(r.mind.accounting().total_learned_params, 3_252_500);
    }

    // Helper: extract strict `@sensorium`-only PhysicalSensoryTurn for resident `a` (ZERO @world reads!)
    let build_sensory_turn = |vm: &WrelaInstance, a: usize, id_to_sym: &BTreeMap<i32, String>| -> PhysicalSensoryTurn {
        let pkt: [i16; 24] = vm.read_field("obs_packet", a).unwrap();
        let heard_cnt = vm.read_field::<i32>("obs_heard_count", a).unwrap().clamp(0, 3) as usize;
        let dual_los = vm.read_field::<i32>("obs_dual_los", a).unwrap() != 0;
        let recv_uj = vm.read_field::<i32>("obs_recv_uj", a).unwrap().max(0) as u64;
        let inv_sq = vm.read_field::<i32>("obs_inv_sq_q16", a).unwrap().max(0) as u32;
        let wall_trans = vm.read_field::<i32>("obs_wall_trans", a).unwrap().max(0) as u32;
        let self_e_mj = vm.read_field::<i32>("obs_self_energy_mj", a).unwrap().max(0) as u64;
        let tick = vm.read_field::<i32>("obs_tick", a).unwrap().max(0) as u64;

        let raw_toks = [
            vm.read_field::<i32>("obs_tok0", a).unwrap(),
            vm.read_field::<i32>("obs_tok1", a).unwrap(),
            vm.read_field::<i32>("obs_tok2", a).unwrap(),
        ];
        let mut received_tokens = Vec::with_capacity(heard_cnt);
        for &tid in raw_toks.iter().take(heard_cnt) {
            if let Some(sym) = id_to_sym.get(&tid) {
                received_tokens.push(ReceivedAcousticToken {
                    token: PhonemeToken::from_symbol(sym, DEFAULT_TOKEN_INTENSITY_MJ, 0),
                    received_energy_uj: recv_uj,
                    snr_q12: ((recv_uj * 64).min(65535)) as u16,
                });
            }
        }
        let perceived_pointing = if dual_los {
            let mut sig = [0i16; 8];
            sig.copy_from_slice(&pkt[0..8]);
            Some(PerceivedPointing {
                target_signature: sig,
                target_relative_mm: Vec3Mm::new(
                    i32::from(pkt[16]) * 100,
                    i32::from(pkt[17]) * 100,
                    i32::from(pkt[18]) * 100,
                ),
                speaker_to_target_mm: 2_200,
            })
        } else {
            None
        };
        let pos_mm = match a {
            0 => Vec3Mm::new(0, 1600, 4000),
            1 => Vec3Mm::new(6000, 1600, 3000),
            _ => Vec3Mm::new(-10000, 1600, 4000),
        };
        PhysicalSensoryTurn {
            tick,
            self_pose: SpeakerPose {
                position_mm: pos_mm,
                look_dir: Dir3Q14::from_delta(0, 0, 1).unwrap(),
            },
            self_available_mj: self_e_mj,
            acoustic_arrival: AcousticArrival {
                distance_mm: 4_000,
                inv_square_gain_q16: inv_sq,
                wall_transmission_permille: wall_trans,
                occluded_by_wall: wall_trans < 1_000,
                out_of_range: recv_uj < 40 && heard_cnt == 0,
                received_tokens,
            },
            perceived_pointing,
            visible_objects: Vec::new(),
        }
    };

    // Balanced 18-train / 9-held-out unseen compositional split (`(c + s + m) % 3 == 0` held out).
    let mut train_objs = Vec::new();
    let mut heldout_objs = Vec::new();
    for c in 0..3usize {
        for s in 0..3usize {
            for m in 0..3usize {
                let obj_id = (c * 9 + s * 3 + m) as u8;
                let words = [COLORS[c], SHAPES[s], MATERIALS[m]];
                if (c + s + m) % 3 == 0 {
                    heldout_objs.push((obj_id, words));
                } else {
                    train_objs.push((obj_id, words));
                }
            }
        }
    }
    assert_eq!(train_objs.len(), 18);
    assert_eq!(heldout_objs.len(), 9);

    // Human teaches 18 training compositions from Open Courtyard (0, 0) with partial stone partition ON
    // at 4 mJ/tok -> Hearth (0) & Terrace (1) see + hear; Library Alcove (2) is physically occluded!
    let cfg_wall = pack_village_cfg(true, false, None, 0);
    let pos_courtyard = pack_speaker_pos(0, 0);
    for round in 0..20usize {
        for step_i in 0..train_objs.len() {
            let (obj_id, words) = train_objs[(step_i * 5 + round * 7) % train_objs.len()];
            let toks = [
                sym_to_id[words[0]],
                sym_to_id[words[1]],
                sym_to_id[words[2]],
            ];
            step_village(
                &mut vm,
                cfg_wall,
                pos_courtyard,
                pack_speaker_cmd(3, 4, obj_id, 0),
                toks,
            );
            for a in 0..3 {
                let turn = build_sensory_turn(&vm, a, &id_to_sym);
                let _ = residents[a].observe_and_respond(&turn);
            }
        }
    }
    for r in &mut residents {
        let _ = r.sleep_consolidate(10);
    }

    // Evaluate all 3 residents on all 9 strictly held-out unseen 3-word compositions (pointing only,
    // 0 spoken tokens -> pure grounded visual-to-compositional utterance generation!).
    let mut exact_hits = [0usize; 3];
    for &(obj_id, words) in &heldout_objs {
        step_village(
            &mut vm,
            cfg_wall,
            pos_courtyard,
            pack_speaker_cmd(0, 4, obj_id, 0),
            [0, 0, 0],
        );
        for a in 0..3 {
            let turn = build_sensory_turn(&vm, a, &id_to_sym);
            let resp = residents[a].observe_and_respond(&turn);
            let got: Vec<&str> = resp
                .utterance_tokens
                .iter()
                .map(|t| t.symbol.as_str())
                .collect();
            if got == words.as_slice() {
                exact_hits[a] += 1;
            }
        }
    }

    // Finally, verify walking into Library Alcove (-90, 10) gives Alcove (Agent 2) live dual-LOS
    // while Hearth (0) & Terrace (1) lose LOS behind the partial stone partition!
    step_village(
        &mut vm,
        cfg_wall,
        pack_speaker_pos(-90, 10),
        pack_speaker_cmd(3, 4, 0, 0),
        [sym_to_id["red"], sym_to_id["cube"], sym_to_id["wood"]],
    );
    let t_alcove = build_sensory_turn(&vm, 2, &id_to_sym);
    assert!(t_alcove.perceived_pointing.is_some());
    assert_eq!(t_alcove.acoustic_arrival.received_tokens.len(), 3);
    assert!(build_sensory_turn(&vm, 0, &id_to_sym).perceived_pointing.is_none());
    assert!(build_sensory_turn(&vm, 1, &id_to_sym).perceived_pointing.is_none());

    println!(
        "[phase45_village_dialogue] 3x 3.25M AgentMindV2 on compiled VillageDialogue.Wrela (9 unseen 3-word comps): \
         Hearth0={}/9, Terrace1={}/9, Alcove2_BehindStoneWall={}/9, energy_drift_mj=0",
        exact_hits[0], exact_hits[1], exact_hits[2]
    );
    assert!(
        exact_hits[0] >= 7,
        "Sighted Hearth Agent 0 must generalize on unseen 3-word comps: {}/9",
        exact_hits[0]
    );
    assert!(
        exact_hits[1] >= 7,
        "Sighted Terrace Agent 1 must generalize on unseen 3-word comps: {}/9",
        exact_hits[1]
    );
    assert_eq!(
        exact_hits[2], 0,
        "Occluded Library Alcove Agent 2 behind partial SDF stone wall MUST score 0/9!"
    );
}

#[test]
fn village_dialogue_physical_3d_chess_library3d_zone15_socratic_and_pred_lang() {
    let mut w = worker();
    let linked = w.link_file(&village_path(), VILLAGE_WORLD.as_bytes()).unwrap();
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
    let cfg_wall = pack_village_cfg(true, false, None, 0);
    let cfg_soundproof = pack_village_cfg(true, true, None, 0);
    let pos_courtyard = pack_speaker_pos(0, 0);
    let pos_alcove = pack_speaker_pos(-90, 10);

    // 1. Tick 1 idle: verify 64-square board initializes with exact 32 pieces, 0 tray, and LOS-gated optics.
    step_village_ext(
        &mut vm,
        cfg_wall,
        pos_courtyard,
        pack_speaker_cmd(0, 4, 255, 0),
        [0, 0, 0],
        0,
        0,
    );
    let mut occ_count = 0usize;
    for sq in 0..64usize {
        let k = vm.read_field::<i32>("chess_sq_piece", sq).unwrap();
        if sq < 16 || sq >= 48 {
            assert!(k > 0 && k <= 12, "sq {sq} must start occupied, got {k}");
            occ_count += 1;
        } else {
            assert_eq!(k, 0, "sq {sq} must start empty");
        }
    }
    assert_eq!(occ_count, 32);
    assert_eq!(vm.read_field::<i32>("chess_sq_piece", 0).unwrap(), 2); // a1 = White Rook
    assert_eq!(vm.read_field::<i32>("chess_sq_piece", 12).unwrap(), 1); // e2 = White Pawn
    assert_eq!(vm.read_field::<i32>("chess_sq_piece", 59).unwrap(), 11); // d8 = Black Queen
    let init_digest = vm.read_field::<i32>("obs_chess_board_digest", 0).unwrap();
    assert_ne!(init_digest, 0);
    assert_eq!(vm.read_field::<i32>("obs_chess_board_digest", 1).unwrap(), init_digest);
    assert_eq!(vm.read_field::<i32>("obs_chess_board_digest", 2).unwrap(), 0); // occluded behind stone wall!
    assert_eq!(vm.read_field::<i32>("obs_chess_in_reach", 0).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_chess_in_reach", 1).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_chess_in_reach", 2).unwrap(), 0);

    // 2. Human in Courtyard moves White pawn e2 (12) -> e4 (28): 2 mJ paid from human_energy_mj!
    let h_before = vm.read_field::<i32>("human_energy_mj", 0).unwrap();
    step_village_ext(
        &mut vm,
        cfg_wall,
        pos_courtyard,
        pack_speaker_cmd(0, 4, 255, 0),
        [0, 0, 0],
        pack_chess_cmd(1, 12, 28, 0),
        0,
    );
    assert_eq!(vm.read_field::<i32>("human_energy_mj", 0).unwrap(), h_before - 2);
    assert_eq!(vm.read_field::<i32>("chess_sq_piece", 12).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("chess_sq_piece", 28).unwrap(), 1);
    let dig_after_e4 = vm.read_field::<i32>("obs_chess_board_digest", 0).unwrap();
    assert_ne!(dig_after_e4, init_digest);
    assert_eq!(vm.read_field::<i32>("obs_chess_board_digest", 1).unwrap(), dig_after_e4);
    assert_eq!(vm.read_field::<i32>("obs_chess_board_digest", 2).unwrap(), 0);
    assert_ne!(vm.read_field::<i32>("obs_chess_last_move", 0).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_chess_last_move", 2).unwrap(), 0);

    // 3. ZERO hardcoded move-legality engine proof:
    //    Hearth resident (Agent 0, actor=1) lifts White Rook a1 (0) directly over its own pawn
    //    onto Black Queen d8 (59) -> physically moves Rook to d8 and displaces Black Queen (pid=27)
    //    into the physical capture tray (`piece_on_board[27]=0, piece_in_tray[27]=1, tray_count=1`)!
    let r0_before = vm.read_field::<i32>("res_energy_mj", 0).unwrap();
    step_village_ext(
        &mut vm,
        cfg_wall,
        pos_courtyard,
        pack_speaker_cmd(0, 4, 255, 0),
        [0, 0, 0],
        pack_chess_cmd(1, 0, 59, 1),
        0,
    );
    assert_eq!(vm.read_field::<i32>("res_energy_mj", 0).unwrap(), r0_before - 2);
    assert_eq!(vm.read_field::<i32>("chess_sq_piece", 0).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("chess_sq_piece", 59).unwrap(), 2); // White Rook now on d8
    assert_eq!(vm.read_field::<i32>("piece_on_board", 27).unwrap(), 0); // Black Queen in tray!
    assert_eq!(vm.read_field::<i32>("piece_in_tray", 27).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_chess_tray_count", 0).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_chess_tray_count", 1).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_chess_tray_count", 2).unwrap(), 0); // occluded

    // 4. Physical reach & zero-energy fail-closed controls:
    //    4a. Human behind alcove partition (-90, 10) CANNOT reach courtyard chess table!
    let h_pre_occ = vm.read_field::<i32>("human_energy_mj", 0).unwrap();
    let dig_pre_occ = vm.read_field::<i32>("obs_chess_board_digest", 0).unwrap();
    step_village_ext(
        &mut vm,
        cfg_wall,
        pos_alcove,
        pack_speaker_cmd(0, 4, 255, 0),
        [0, 0, 0],
        pack_chess_cmd(1, 28, 36, 0),
        0,
    );
    assert_eq!(vm.read_field::<i32>("human_energy_mj", 0).unwrap(), h_pre_occ);
    assert_eq!(vm.read_field::<i32>("obs_chess_board_digest", 0).unwrap(), dig_pre_occ);
    assert_eq!(vm.read_field::<i32>("chess_sq_piece", 28).unwrap(), 1);

    //    4b. Alcove resident (Agent 2, actor=3, x=-100) is out of arm's reach -> fails closed!
    let r2_pre = vm.read_field::<i32>("res_energy_mj", 2).unwrap();
    step_village_ext(
        &mut vm,
        cfg_wall,
        pos_courtyard,
        pack_speaker_cmd(0, 4, 255, 0),
        [0, 0, 0],
        pack_chess_cmd(1, 28, 36, 3),
        0,
    );
    assert_eq!(vm.read_field::<i32>("res_energy_mj", 2).unwrap(), r2_pre);
    assert_eq!(vm.read_field::<i32>("chess_sq_piece", 28).unwrap(), 1);

    //    4c. Zero-energy human actor fails closed on chess move!
    let mut vm_z = spawn();
    step_village_ext(
        &mut vm_z,
        pack_village_cfg(false, false, Some(0), 0),
        pos_courtyard,
        pack_speaker_cmd(0, 4, 255, 0),
        [0, 0, 0],
        pack_chess_cmd(1, 12, 28, 0),
        0,
    );
    assert_eq!(vm_z.read_field::<i32>("chess_sq_piece", 12).unwrap(), 1);
    assert_eq!(vm_z.read_field::<i32>("chess_sq_piece", 28).unwrap(), 0);

    // 5. Physical place_from_tray (op=3) + reset_board_from_tray (op=2):
    step_village_ext(
        &mut vm,
        cfg_wall,
        pos_courtyard,
        pack_speaker_cmd(0, 4, 255, 0),
        [0, 0, 0],
        pack_chess_cmd(3, 27, 36, 2), // Terrace (Agent 1) lifts Black Queen pid=27 from tray onto e5 (36)
        0,
    );
    assert_eq!(vm.read_field::<i32>("piece_on_board", 27).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("piece_in_tray", 27).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("chess_sq_piece", 36).unwrap(), 11);
    assert_eq!(vm.read_field::<i32>("obs_chess_tray_count", 0).unwrap(), 0);

    step_village_ext(
        &mut vm,
        cfg_wall,
        pos_courtyard,
        pack_speaker_cmd(0, 4, 255, 0),
        [0, 0, 0],
        pack_chess_cmd(2, 0, 0, 0), // Human resets physical board cleanly
        0,
    );
    assert_eq!(vm.read_field::<i32>("obs_chess_board_digest", 0).unwrap(), init_digest);
    assert_eq!(vm.read_field::<i32>("chess_sq_piece", 0).unwrap(), 2);
    assert_eq!(vm.read_field::<i32>("chess_sq_piece", 12).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("chess_sq_piece", 59).unwrap(), 11);
    assert_eq!(vm.read_field::<i32>("chess_sq_piece", 36).unwrap(), 0);

    // 6. Library3D Zone-15 E4 Access Guard + Physical Chess Rulebook WaveScroll + gutenberg_pack bridge:
    let mut mem_store = OpfsMemorySlabStore::default();
    let corpus = starter_curriculum_corpus();
    let (catalog, manifest) =
        pack_curriculum_to_cold_bank(&corpus, &mut mem_store, FLASH_SLAB_MIN_BYTES).unwrap();
    assert_eq!(manifest.stage_count(CurriculumStage::Stage1PrimersLexicon), 4);
    assert_eq!(manifest.e4_receipt.intersecting_windows, 0);
    let chess_primer_glyph = catalog.find(2).unwrap().glyph_word;
    let mut pager = LibraryPager::new(catalog, LibraryAccessPolicy::default()).unwrap();
    let rulebook_p0 = pager.read_page(2, 0, &mem_store).unwrap();
    assert!(rulebook_p0.contains("sixty four alternating squares"));

    //    6a. Open Stage 1 volume (vol_id=2, Zone 0, license_open=1) reads cleanly on Alcove (Agent 2)
    //        and stays occluded behind stone partition for Hearth (0) & Terrace (1)!
    step_village_ext(
        &mut vm,
        cfg_wall,
        pos_alcove,
        pack_speaker_cmd(0, 4, 255, 0),
        [0, 0, chess_primer_glyph],
        0,
        pack_library_cmd(1, 2, 0, true, false),
    );
    assert_eq!(vm.read_field::<i32>("obs_library_glyph", 2).unwrap(), chess_primer_glyph);
    assert_eq!(vm.read_field::<i32>("obs_library_zone", 2).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_library_glyph", 0).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_library_glyph", 1).unwrap(), 0);

    //    6b. Physical Chess Rulebook WaveScroll page read (lib_op=2, page_idx=1) emits nonzero 8D glyph!
    step_village_ext(
        &mut vm,
        cfg_wall,
        pos_alcove,
        pack_speaker_cmd(0, 4, 255, 0),
        [0, 0, 0],
        0,
        pack_library_cmd(2, 2, 1, true, false),
    );
    let rb_glyph = vm.read_field::<i32>("obs_library_glyph", 2).unwrap();
    assert_eq!(rb_glyph, 0x2461_3572);

    //    6c. Sealed Zone 15 (vol_id=9600, eval_unlocked=0) MUST fail closed even on Alcove!
    step_village_ext(
        &mut vm,
        cfg_wall,
        pos_alcove,
        pack_speaker_cmd(0, 4, 255, 0),
        [0, 0, chess_primer_glyph],
        0,
        pack_library_cmd(1, 9600, 0, true, false),
    );
    assert_eq!(vm.read_field::<i32>("obs_library_glyph", 2).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_library_zone", 2).unwrap(), -1);

    //    6d. Unlicensed volume (license_open=0) MUST fail closed!
    step_village_ext(
        &mut vm,
        cfg_wall,
        pos_alcove,
        pack_speaker_cmd(0, 4, 255, 0),
        [0, 0, chess_primer_glyph],
        0,
        pack_library_cmd(1, 2, 0, false, false),
    );
    assert_eq!(vm.read_field::<i32>("obs_library_glyph", 2).unwrap(), 0);

    //    6e. Authorized eval unlock (vol_id=9600, eval_unlocked=1) unlocks Zone 15 cleanly on Alcove!
    step_village_ext(
        &mut vm,
        cfg_wall,
        pos_alcove,
        pack_speaker_cmd(0, 4, 255, 0),
        [0, 0, chess_primer_glyph],
        0,
        pack_library_cmd(1, 9600, 0, true, true),
    );
    assert_eq!(vm.read_field::<i32>("obs_library_glyph", 2).unwrap(), chess_primer_glyph);
    assert_eq!(vm.read_field::<i32>("obs_library_zone", 2).unwrap(), 15);

    // 7. SocraticTutor + PredLang inside `policy @fast blanket(a)` (with soundproof wall on Alcove):
    let mut vm_soc = spawn();
    step_village_ext(
        &mut vm_soc,
        cfg_soundproof,
        pos_courtyard,
        pack_speaker_cmd(3, 8, 14, 0),
        [240, 241, 242],
        0,
        0,
    );
    assert_ne!(vm_soc.read_field::<i32>("mind_ostensive_bind", 0).unwrap(), 0);
    assert_ne!(vm_soc.read_field::<i32>("mind_ostensive_bind", 1).unwrap(), 0);
    assert_eq!(vm_soc.read_field::<i32>("mind_ostensive_bind", 2).unwrap(), 0);
    assert_eq!(vm_soc.read_field::<i32>("mind_draft_grounded", 0).unwrap(), 1);
    assert_eq!(vm_soc.read_field::<i32>("mind_draft_grounded", 1).unwrap(), 1);
    assert_eq!(vm_soc.read_field::<i32>("mind_draft_grounded", 2).unwrap(), 0);
    assert_ne!(vm_soc.read_field::<i32>("mind_ssm_state", 0).unwrap(), 0);
    assert_ne!(vm_soc.read_field::<i32>("mind_eprop_elig", 0).unwrap(), 0);
    assert_ne!(vm_soc.read_field::<i32>("mind_socratic_chord", 0).unwrap(), 0);
    assert_eq!(vm_soc.read_field::<i32>("mind_socratic_chord", 2).unwrap(), 0);

    println!(
        "[phase45_village_dialogue] Physical 3D Chess (ZERO legality engine, 32-piece conserved) + Library3D Zone15 + SocraticTutor + PredLang PASS: \
         init_digest={init_digest:#x}, rb_glyph={rb_glyph:#x}, laws_3_of_3_drift=0"
    );
}
