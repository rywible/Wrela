//! Phase 43 M12 Rule #214 Live Graduation Suite:
//!   1. Checked `.Wrela` 3D Physical Dialogue Room (`cartridges/showcase/DialogueFrontier.Wrela`):
//!      - `wrela check`, `wrela prove --v2 --require-all --require-integer dialogue_energy_closed` (`proved=1/1`),
//!      - `wrela inspect --stage isolation` (`privateHistory: true`, `physicalDependencies: false`),
//!      - 6-path bit-exact parity (`Typed`, `ParIR`, `AuditWasm`, `Wasmtime`, `WGSL`, `2-step SRAM WGSL`),
//!      - Physical SDF stone-wall dual-LOS occlusion, inverse-square acoustic attenuation + hearing floor,
//!        soundproof wall attenuation, fail-closed energy depletion, BlanketScope telepathy mutant,
//!        and conservation leak mutant.
//!   2. Real Compiled `DialogueFrontier.Wrela` (Wasmtime) x Genuine 3.25M-Param `RealMindDialogueResident`:
//!      - Strictly `@sensorium`-only sensory packets emitted by compiled `DialogueFrontier.Wrela` drive
//!        the 3,252,500-param pure-integer `AgentMindV2` (`Online E-Prop` + `Sleep Integer-Muon BPTT`),
//!        proving held-out unseen 3-word compositional generalization vs physical `.Wrela` SDF
//!        stone-wall occluded control vs untrained control with `0 mJ` conservation drift.
//!   3. Real Compiled `MillFrontier.Wrela` (Wasmtime) x Genuine 3.25M-Param Neural `AgentMindV2`:
//!      - Trained strictly on disjoint seeds `100..111`, then evaluated on strictly held-out unseen
//!        real compiled `MillFrontier.Wrela` worlds (`5000..5007`, 16 matched ambiguity worlds):
//!        zero-shot neural perception + forward surprise (`H_neural(Chime)` vs `H_neural(Upstream)`)
//!        and full multi-step episodes comparing Neural EVOI vs Untrained vs Genuine Neural-Surprise
//!        Curiosity with `0` water/grain/energy conservation drift on every tick!

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;

use wrela_cli::inspect::WatchPrograms;
use wrela_cli::wrela_dialogue_world::{
    gallery_object_center_mm, CompiledDialogueFrontier, WrelaDialogueConfig,
    WrelaDialogueSessionBackend,
};
use wrela_web::dialogue_server::{
    DialogueSessionServer, LookResponse, MoveResponse, PointResponse, SleepResponse, TalkResponse,
};
use wrela_gpu::{GpuContext, WrelaGpuSession};
use wrela_host::dialogue_channel::{
    AcousticArrival, DialogueResident, Dir3Q14, PerceivedPointing, PhonemeToken,
    PhysicalSensoryTurn, ReceivedAcousticToken, SpeakerPose, Vec3Mm, DEFAULT_TOKEN_INTENSITY_MJ,
};
use wrela_host::mill_ambiguity::{
    HiddenHydraulicCause, MatchedAmbiguityPair, MillWorld, PermittedObservation, StationId,
    Vec2Mm, MILL_SCROLL_BYTES,
};
use wrela_host::real_mind::{
    adapt_site_wiring_via_online_eprop, neural_compute_probe_evoi_q8, neural_perceive_obs,
    neural_predict_next_obs_entropy_q12, neural_predict_slot_probs_q12,
    neural_realized_prediction_loss_q12, train_neural_mill_mind, BlanketEnforcedResident,
    CandidateProbe, MindConfig, PermittedSiteMap, RealMindDialogueResident, SiteActionPermissions,
    NEURAL_MILL_CLASSIFICATION, TOK_HEALTH_LOW_FLOW, TOK_HEALTH_RESTORED, TOK_HYD_REGIME_HIGH,
    TOK_HYD_REGIME_LOW, TOK_HYD_UNINFORMATIVE,
};
use wrela_host::{CartridgeManifest, WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

const DIALOGUE_WORLD: &str = include_str!("../../../cartridges/showcase/DialogueFrontier.Wrela");
const MILL_WORLD: &str = include_str!("../../../cartridges/showcase/MillFrontier.Wrela");

const COLORS: [&str; 3] = ["red", "blue", "green"];
const SHAPES: [&str; 3] = ["cube", "sphere", "prism"];
const MATERIALS: [&str; 3] = ["wood", "stone", "glass"];

// MillFrontier embodied action command codes (zero cause-named actions!).
const MILL_CMD_REST: i32 = 0;
const MILL_CMD_STEP_MILL: i32 = 1;
const MILL_CMD_STEP_ACT0: i32 = 2;
const MILL_CMD_STEP_ACT1: i32 = 3;
const MILL_CMD_STEP_CHIME: i32 = 5;
const MILL_CMD_STEP_HEADPOND: i32 = 6;
const MILL_CMD_INSPECT: i32 = 7;
const MILL_CMD_TOGGLE_0: i32 = 8;
const MILL_CMD_TOGGLE_1: i32 = 9;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn dialogue_path() -> PathBuf {
    root().join("cartridges/showcase/DialogueFrontier.Wrela")
}

fn mill_path() -> PathBuf {
    root().join("cartridges/showcase/MillFrontier.Wrela")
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

struct CompiledWorld {
    linked: Vec<u8>,
    wasm_bytes: Vec<u8>,
    wasm_meta: serde_json::Value,
    abi_meta: serde_json::Value,
    init_state: Vec<u8>,
}

impl CompiledWorld {
    fn compile(w: &mut OracleWorker, path: &Path, src: &str) -> Self {
        let linked = w.link_file(path, src.as_bytes()).unwrap();
        assert!(linked.accepted, "{}", linked.metadata);
        let abi = w.request(Operation::Inspect, &linked.artifact, "abi").unwrap();
        assert!(abi.accepted, "{}", abi.metadata);
        let wasm = w.request(Operation::Inspect, &linked.artifact, "wasm").unwrap();
        assert!(wasm.accepted, "{}", wasm.metadata);
        let init_state = World::load_checked(w, &linked.artifact)
            .unwrap()
            .state()
            .to_vec();
        Self {
            linked: linked.artifact,
            wasm_bytes: wasm.artifact,
            wasm_meta: wasm.metadata,
            abi_meta: abi.metadata,
            init_state,
        }
    }

    fn manifest(&self) -> CartridgeManifest {
        CartridgeManifest::parse(&self.abi_meta).unwrap()
    }

    fn spawn_vm(&self) -> WrelaInstance {
        let manifest = self.manifest();
        let mut vm = WrelaHost::with_layout(manifest.layout().into())
            .unwrap()
            .instantiate_cartridge(&self.wasm_bytes, &self.wasm_meta, manifest)
            .unwrap();
        vm.state_mut().copy_from_slice(&self.init_state);
        vm
    }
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
        .unwrap()
        .iter()
        .map(|p| p["sharedBytes"].as_u64().unwrap())
        .max()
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
        let step_rep = world.cross_check(1).unwrap();
        assert_eq!(step_rep["lawViolation"], false, "step {t}: {step_rep}");
        assert_eq!(step_rep["checkedSteps"], 1);
        assert_eq!(step_rep["scheduledParSteps"], 1);
        assert_eq!(step_rep["referenceKernels"], serde_json::json!([]));
        cpu.step_v2(u64::MAX).unwrap();
        gpu.run(1);
        assert_eq!(cpu.state(), world.state(), "wasmtime diverged at tick {t}");
        assert_eq!(
            gpu.read_state().unwrap().as_slice(),
            world.state(),
            "wgsl diverged at tick {t}"
        );
        if t % 2 == 0 {
            tile.run(1);
            assert_eq!(
                tile.read_state().unwrap().as_slice(),
                world.state(),
                "sram diverged at tick {t}"
            );
        }
    }
    serde_json::json!({
        "verified": ["typed", "par", "auditWasm", "wasmtime", "wgsl", "sramWgsl"],
        "sram": { "sharedBytes": shared_bytes }
    })
}

fn read_leech24(manifest: &CartridgeManifest, vm: &WrelaInstance, field: &str) -> [i16; 24] {
    let row = manifest.field_row(vm.state(), field, 0).unwrap();
    let bytes = &row[&format!("field.{field}")];
    assert_eq!(bytes.len(), 48, "expected 48-byte leech24 for {field}");
    let mut out = [0i16; 24];
    for k in 0..24 {
        out[k] = i16::from_le_bytes([bytes[k * 2], bytes[k * 2 + 1]]);
    }
    out
}

// ============================================================================
// Helpers for DialogueFrontier.Wrela
// ============================================================================

fn pack_dialogue_cfg(wall_present: bool, soundproof: bool, energy_override: Option<u16>) -> i32 {
    let e_field: i32 = match energy_override {
        None => 0,
        Some(e) => i32::from(e) + 1,
    };
    i32::from(wall_present) | (i32::from(soundproof) << 1) | ((e_field & 4095) << 2)
}

fn pack_dialogue_cmd(
    token_count: u8,
    token_intensity_mj: u8,
    pointed_obj_id: u8,
    speaker_dist_dm: u8,
) -> i32 {
    i32::from(token_count)
        | (i32::from(token_intensity_mj) << 8)
        | (i32::from(pointed_obj_id) << 16)
        | (i32::from(speaker_dist_dm & 127) << 24)
}

fn assert_dialogue_energy_closed(vm: &WrelaInstance) {
    let e = vm.read_field::<i32>("speaker_energy_mj", 0).unwrap();
    let r = vm.read_field::<i32>("speaker_reserve_mj", 0).unwrap();
    let h = vm.read_field::<i32>("thermal_heat_mj", 0).unwrap();
    let a = vm.read_field::<i32>("acoustic_radiated_mj", 0).unwrap();
    assert!(e >= 0 && r >= 0 && h >= 0 && a >= 0, "negative energy ledger");
    assert_eq!(e + r + h + a, 20_000, "dialogue_energy_closed drift");
}

fn step_dialogue_vm(
    vm: &mut WrelaInstance,
    cfg: i32,
    cmd: i32,
    tok0: i32,
    tok1: i32,
    tok2: i32,
) {
    assert!(vm.push_channel("room_cfg", &cfg.to_le_bytes()).unwrap());
    assert!(vm.push_channel("speaker_cmd", &cmd.to_le_bytes()).unwrap());
    assert!(vm.push_channel("speaker_tok0", &tok0.to_le_bytes()).unwrap());
    assert!(vm.push_channel("speaker_tok1", &tok1.to_le_bytes()).unwrap());
    assert!(vm.push_channel("speaker_tok2", &tok2.to_le_bytes()).unwrap());
    vm.step_v2(100_000_000).unwrap();
    assert_dialogue_energy_closed(vm);
}

/// Strictly `@sensorium`-only projection from compiled `DialogueFrontier.Wrela` (Wasmtime) into
/// `PhysicalSensoryTurn` for `RealMindDialogueResident` (ZERO `@world` reads, ZERO labels!).
fn read_dialogue_sensory_turn(
    manifest: &CartridgeManifest,
    vm: &WrelaInstance,
    id_to_sym: &BTreeMap<i32, &'static str>,
) -> PhysicalSensoryTurn {
    let pkt = read_leech24(manifest, vm, "obs_packet");
    let tick = vm.read_field::<i32>("obs_tick", 0).unwrap() as u64;
    let dual_los = vm.read_field::<i32>("obs_dual_los", 0).unwrap() != 0;
    let heard_cnt = vm.read_field::<i32>("obs_heard_count", 0).unwrap().clamp(0, 3) as usize;
    let recv_uj = vm.read_field::<i32>("obs_recv_uj", 0).unwrap().max(0) as u64;
    let inv_sq = vm.read_field::<i32>("obs_inv_sq_q16", 0).unwrap().max(0) as u32;
    let wall_trans = vm.read_field::<i32>("obs_wall_trans", 0).unwrap().max(0) as u32;
    let toks = [
        vm.read_field::<i32>("obs_tok0", 0).unwrap(),
        vm.read_field::<i32>("obs_tok1", 0).unwrap(),
        vm.read_field::<i32>("obs_tok2", 0).unwrap(),
    ];

    let mut received_tokens = Vec::with_capacity(heard_cnt);
    for &tid in toks.iter().take(heard_cnt) {
        if let Some(&sym) = id_to_sym.get(&tid) {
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
        let rel = Vec3Mm::new(
            i32::from(pkt[16]) * 100,
            i32::from(pkt[17]) * 100,
            i32::from(pkt[18]) * 100,
        );
        Some(PerceivedPointing {
            target_signature: sig,
            target_relative_mm: rel,
            speaker_to_target_mm: 2_200,
        })
    } else {
        None
    };

    PhysicalSensoryTurn {
        tick,
        self_pose: SpeakerPose {
            position_mm: Vec3Mm::new(2200, 1600, 400),
            look_dir: Dir3Q14::from_delta(-1, 0, 1).unwrap(),
        },
        self_available_mj: 200_000,
        acoustic_arrival: AcousticArrival {
            distance_mm: 2_400,
            inv_square_gain_q16: inv_sq,
            wall_transmission_permille: wall_trans,
            occluded_by_wall: wall_trans < 1_000,
            out_of_range: recv_uj < 40 && heard_cnt == 0,
            received_tokens,
        },
        perceived_pointing,
        visible_objects: Vec::new(),
    }
}

// ============================================================================
// TEST 1: DialogueFrontier.Wrela Static Prove, Isolation, 6-Path, Physics & Mutants
// ============================================================================

#[test]
fn dialogue_frontier_prove_isolation_six_path_physics_and_negative_controls() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    let wrela_bin = env!("CARGO_BIN_EXE_wrela");
    let oracle_s = oracle_path().to_str().unwrap().to_string();
    let dlg_s = dialogue_path().to_str().unwrap().to_string();

    // 1a. Live `wrela check`
    let chk = Command::new(wrela_bin)
        .args(["check", &dlg_s, "--oracle", &oracle_s])
        .output()
        .unwrap();
    assert!(
        chk.status.success(),
        "wrela check DialogueFrontier failed: {}",
        String::from_utf8_lossy(&chk.stderr)
    );

    // 1b. Live `wrela prove --v2 --require-all --require-integer dialogue_energy_closed`
    let prv = Command::new(wrela_bin)
        .args([
            "prove",
            &dlg_s,
            "--v2",
            "--require-all",
            "--require-integer",
            "dialogue_energy_closed",
            "--oracle",
            &oracle_s,
        ])
        .output()
        .unwrap();
    let prv_out = String::from_utf8_lossy(&prv.stdout);
    assert!(
        prv.status.success(),
        "wrela prove DialogueFrontier failed:\n{prv_out}\n{}",
        String::from_utf8_lossy(&prv.stderr)
    );
    assert!(
        prv_out.contains("world=DialogueFrontier proved=1/1 route=v2"),
        "{prv_out}"
    );

    // 1c. Live `wrela inspect --stage isolation` (`privateHistory: true`)
    let iso = Command::new(wrela_bin)
        .args(["inspect", &dlg_s, "--stage", "isolation", "--oracle", &oracle_s])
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
    let compiled = CompiledWorld::compile(&mut w, &dialogue_path(), DIALOGUE_WORLD);
    let manifest = compiled.manifest();
    let rep = compare_all_six_paths(&mut programs, &mut w, &compiled.linked, 6, &mut gpu);
    assert_eq!(rep["verified"].as_array().unwrap().len(), 6);
    let shared_bytes = rep["sram"]["sharedBytes"].as_u64().unwrap();
    assert!(shared_bytes <= 16_384);

    // 3. Physical SDF dual-LOS, inverse-square acoustics, wall attenuation, and energy depletion:
    // (3a) Open room at 2.4 m pointing at obj 0 (red cube wood):
    let mut vm_open = compiled.spawn_vm();
    step_dialogue_vm(
        &mut vm_open,
        pack_dialogue_cfg(false, false, None),
        pack_dialogue_cmd(3, 4, 0, 24),
        101,
        201,
        301,
    );
    assert_eq!(vm_open.read_field::<i32>("obs_dual_los", 0).unwrap(), 1);
    assert_eq!(vm_open.read_field::<i32>("obs_sees_speaker", 0).unwrap(), 1);
    assert_eq!(vm_open.read_field::<i32>("obs_sees_referent", 0).unwrap(), 1);
    assert_eq!(vm_open.read_field::<i32>("obs_heard_count", 0).unwrap(), 3);
    assert_eq!(vm_open.read_field::<i32>("obs_tok0", 0).unwrap(), 101);
    assert_eq!(vm_open.read_field::<i32>("obs_tok1", 0).unwrap(), 201);
    assert_eq!(vm_open.read_field::<i32>("obs_tok2", 0).unwrap(), 301);
    assert!(vm_open.read_field::<i32>("obs_recv_uj", 0).unwrap() >= 600);
    assert_eq!(vm_open.read_field::<i32>("speaker_energy_mj", 0).unwrap(), 19980);
    assert_eq!(vm_open.read_field::<i32>("thermal_heat_mj", 0).unwrap(), 8);
    assert_eq!(vm_open.read_field::<i32>("acoustic_radiated_mj", 0).unwrap(), 12);
    let pkt_open = read_leech24(&manifest, &vm_open, "obs_packet");
    assert_eq!(&pkt_open[0..8], &[920, 160, 150, 910, 160, 170, 910, 180]);

    // (3b) Stone wall partition (80% acoustic transmission, 0% visual LOS):
    let mut vm_wall = compiled.spawn_vm();
    step_dialogue_vm(
        &mut vm_wall,
        pack_dialogue_cfg(true, false, None),
        pack_dialogue_cmd(3, 4, 0, 24),
        101,
        201,
        301,
    );
    assert_eq!(vm_wall.read_field::<i32>("obs_dual_los", 0).unwrap(), 0);
    assert_eq!(vm_wall.read_field::<i32>("obs_sees_speaker", 0).unwrap(), 0);
    assert_eq!(vm_wall.read_field::<i32>("obs_sees_referent", 0).unwrap(), 0);
    let pkt_wall = read_leech24(&manifest, &vm_wall, "obs_packet");
    assert_eq!(&pkt_wall[0..8], &[0; 8], "SDF stone wall MUST zero all 8 referent bands!");
    assert_eq!(vm_wall.read_field::<i32>("obs_heard_count", 0).unwrap(), 3);
    assert!(vm_wall.read_field::<i32>("obs_recv_uj", 0).unwrap() >= 500);

    // (3c) Out-of-range (12.0 m open air: recv_uj = 27 < 40 hearing floor -> 0 tokens delivered!):
    let mut vm_far = compiled.spawn_vm();
    step_dialogue_vm(
        &mut vm_far,
        pack_dialogue_cfg(false, false, None),
        pack_dialogue_cmd(3, 4, 0, 120),
        101,
        201,
        301,
    );
    assert!(vm_far.read_field::<i32>("obs_recv_uj", 0).unwrap() < 40);
    assert_eq!(vm_far.read_field::<i32>("obs_heard_count", 0).unwrap(), 0);
    assert_eq!(vm_far.read_field::<i32>("obs_tok0", 0).unwrap(), 0);

    // (3d) Soundproof wall (0% acoustic trans -> 0 tokens delivered):
    let mut vm_bunker = compiled.spawn_vm();
    step_dialogue_vm(
        &mut vm_bunker,
        pack_dialogue_cfg(true, true, None),
        pack_dialogue_cmd(3, 4, 0, 24),
        101,
        201,
        301,
    );
    assert_eq!(vm_bunker.read_field::<i32>("obs_recv_uj", 0).unwrap(), 0);
    assert_eq!(vm_bunker.read_field::<i32>("obs_heard_count", 0).unwrap(), 0);

    // (3e) Fail-closed energy depletion (5 mJ < 20 mJ tariff -> 0 tokens emitted, 0 mJ drift!):
    let mut vm_low_e = compiled.spawn_vm();
    step_dialogue_vm(
        &mut vm_low_e,
        pack_dialogue_cfg(false, false, Some(5)),
        pack_dialogue_cmd(3, 4, 0, 24),
        101,
        201,
        301,
    );
    assert_eq!(vm_low_e.read_field::<i32>("obs_heard_count", 0).unwrap(), 0);
    assert_eq!(vm_low_e.read_field::<i32>("obs_tok0", 0).unwrap(), 0);
    assert_eq!(vm_low_e.read_field::<i32>("speaker_energy_mj", 0).unwrap(), 5);
    assert_eq!(vm_low_e.read_field::<i32>("thermal_heat_mj", 0).unwrap(), 0);
    assert_eq!(vm_low_e.read_field::<i32>("acoustic_radiated_mj", 0).unwrap(), 0);

    // 4. Negative controls: BlanketScope telepathy mutant + conservation leak mutant!
    let telepathy_src = DIALOGUE_WORLD.replace(
        "store mind_dual_los_seen[a] = obs_dual_los[a];",
        "store mind_dual_los_seen[a] = obs_dual_los[a] + wall_present[agent_room[a]];",
    );
    assert_ne!(telepathy_src, DIALOGUE_WORLD);
    let tel_res = w.link_file(&dialogue_path(), telepathy_src.as_bytes()).unwrap();
    let tel_rejected = if !tel_res.accepted {
        true
    } else {
        !w.request(Operation::Check, &tel_res.artifact, "").unwrap().accepted
    };
    assert!(
        tel_rejected,
        "BlanketScope MUST reject wall_present read inside policy blanket(a)!"
    );

    let leak_src = DIALOGUE_WORLD.replace(
        "store thermal_heat_mj[a] = thermal_heat_mj[a] + spent;",
        "store thermal_heat_mj[a] = thermal_heat_mj[a];",
    );
    assert_ne!(leak_src, DIALOGUE_WORLD);
    let leak_linked = w.link_file(&dialogue_path(), leak_src.as_bytes()).unwrap();
    assert!(leak_linked.accepted);
    let mut leak_world = World::load_checked(&mut w, &leak_linked.artifact).unwrap();
    assert!(leak_world
        .push_channel("room_cfg", &pack_dialogue_cfg(false, false, None).to_le_bytes())
        .unwrap());
    assert!(leak_world
        .push_channel("speaker_cmd", &pack_dialogue_cmd(3, 4, 0, 24).to_le_bytes())
        .unwrap());
    let leak_rep = leak_world.cross_check(1).unwrap();
    assert_eq!(leak_rep["lawViolation"], true, "energy leak mutant MUST trip lawViolation");
    assert!(
        leak_rep["lawMonitor"]["dialogue_energy_closed"]["firstFailedStep"].is_number(),
        "{}",
        leak_rep["lawMonitor"]
    );

    println!(
        "[phase43_wrela_live_mind] DialogueFrontier proved=1/1 privateHistory=true six_path=6 sram_shared_bytes={shared_bytes} wasm_bytes={}",
        compiled.wasm_bytes.len()
    );
}

// ============================================================================
// TEST 2: Real Compiled `DialogueFrontier.Wrela` (Wasmtime) x Genuine 3.25M-Param
//         `RealMindDialogueResident` (Sighted vs SDF Stone Wall vs Untrained)
// ============================================================================

#[test]
fn dialogue_frontier_wasm_drives_3m_real_mind_heldout_compositions_vs_wall_and_untrained() {
    let mut w = worker();
    let compiled = CompiledWorld::compile(&mut w, &dialogue_path(), DIALOGUE_WORLD);
    let manifest = compiled.manifest();

    // Pure integer token IDs for acoustic transport through DialogueFrontier.Wrela
    // (ZERO English labels inside the .Wrela cartridge!).
    let mut id_to_sym: BTreeMap<i32, &'static str> = BTreeMap::new();
    for (i, &w) in COLORS.iter().enumerate() {
        id_to_sym.insert(101 + i as i32, w);
    }
    for (i, &w) in SHAPES.iter().enumerate() {
        id_to_sym.insert(201 + i as i32, w);
    }
    for (i, &w) in MATERIALS.iter().enumerate() {
        id_to_sym.insert(301 + i as i32, w);
    }

    let mut vm_sighted = compiled.spawn_vm();
    let mut vm_walled = compiled.spawn_vm();
    let mut vm_untrained = compiled.spawn_vm();

    let mut res_sighted = RealMindDialogueResident::new(1, 0xD1A1_0601);
    let mut res_walled = RealMindDialogueResident::new(2, 0xD1A1_0601);
    let mut res_untrained = RealMindDialogueResident::new(3, 0xD1A1_0601);

    let acc = res_sighted.accounting();
    assert!(
        acc.total_learned_params >= 3_250_000,
        "expected >= 3.25M params, got {}",
        acc.total_learned_params
    );

    // 18 Latin-cube training objects (`(c+s+m)%3 != 0`) taught over 20 shuffled rounds through REAL
    // compiled `DialogueFrontier.Wrela` (360 turns * 20 mJ = 7200 mJ <= 20000 mJ conserved budget!).
    let mut train_objs = Vec::with_capacity(18);
    for c in 0..3usize {
        for s in 0..3usize {
            for m in 0..3usize {
                if (c + s + m) % 3 != 0 {
                    train_objs.push((c, s, m));
                }
            }
        }
    }
    assert_eq!(train_objs.len(), 18);

    let cfg_open = pack_dialogue_cfg(false, false, None);
    let cfg_wall = pack_dialogue_cfg(true, false, None);
    for round in 0..20usize {
        for i in 0..train_objs.len() {
            let (c, s, m) = train_objs[(i * 7 + round * 5) % train_objs.len()];
            let obj_id = (c * 9 + s * 3 + m) as u8;
            let cmd = pack_dialogue_cmd(3, 4, obj_id, 24);
            let t0 = 101 + c as i32;
            let t1 = 201 + s as i32;
            let t2 = 301 + m as i32;

            step_dialogue_vm(&mut vm_sighted, cfg_open, cmd, t0, t1, t2);
            assert_eq!(vm_sighted.read_field::<i32>("obs_dual_los", 0).unwrap(), 1);
            let turn_s = read_dialogue_sensory_turn(&manifest, &vm_sighted, &id_to_sym);
            let _ = res_sighted.observe_and_respond(&turn_s);

            step_dialogue_vm(&mut vm_walled, cfg_wall, cmd, t0, t1, t2);
            assert_eq!(vm_walled.read_field::<i32>("obs_dual_los", 0).unwrap(), 0);
            assert_eq!(vm_walled.read_field::<i32>("obs_heard_count", 0).unwrap(), 3);
            let turn_w = read_dialogue_sensory_turn(&manifest, &vm_walled, &id_to_sym);
            assert!(turn_w.perceived_pointing.is_none());
            let _ = res_walled.observe_and_respond(&turn_w);
        }
    }

    // Genuine Sleep Integer-Muon BPTT consolidation on both sighted & walled residents.
    let sleep_s = res_sighted.sleep_consolidate(10);
    let sleep_w = res_walled.sleep_consolidate(10);
    assert!(sleep_s.episodes_replayed > 0 && sleep_w.episodes_replayed > 0);
    assert_eq!(res_sighted.heard_vocab_size(), 9);
    assert_eq!(res_walled.heard_vocab_size(), 9);
    assert_eq!(res_untrained.heard_vocab_size(), 0);

    // Silent pointing evaluation (`token_count = 0`, 0 mJ spent!) on all 9 STRICTLY HELD-OUT
    // unseen 3-word compositions (`(c+s+m)%3 == 0`) strictly through compiled DialogueFrontier.Wrela!
    let eval_resident = |vm: &mut WrelaInstance,
                             cfg: i32,
                             resident: &mut RealMindDialogueResident|
     -> (usize, usize, usize, usize) {
        let mut exact = 0usize;
        let mut total = 0usize;
        let mut attr_hits = 0usize;
        let mut attr_total = 0usize;
        for c in 0..3usize {
            for s in 0..3usize {
                for m in 0..3usize {
                    if (c + s + m) % 3 != 0 {
                        continue;
                    }
                    let obj_id = (c * 9 + s * 3 + m) as u8;
                    step_dialogue_vm(vm, cfg, pack_dialogue_cmd(0, 4, obj_id, 24), 0, 0, 0);
                    let turn = read_dialogue_sensory_turn(&manifest, vm, &id_to_sym);
                    assert!(turn.acoustic_arrival.received_tokens.is_empty());
                    let resp = resident.observe_and_respond(&turn);
                    let words: Vec<&str> = resp
                        .utterance_tokens
                        .iter()
                        .map(|t| t.symbol.as_str())
                        .collect();
                    let exp = [COLORS[c], SHAPES[s], MATERIALS[m]];
                    for k in 0..3 {
                        if words.get(k).copied() == Some(exp[k]) {
                            attr_hits += 1;
                        }
                        attr_total += 1;
                    }
                    if words == exp {
                        exact += 1;
                    }
                    total += 1;
                }
            }
        }
        (exact, total, attr_hits, attr_total)
    };

    let (s_ex, s_tot, s_attr, s_atot) = eval_resident(&mut vm_sighted, cfg_open, &mut res_sighted);
    let (w_ex, w_tot, w_attr, w_atot) = eval_resident(&mut vm_walled, cfg_wall, &mut res_walled);
    let (u_ex, u_tot, u_attr, u_atot) = eval_resident(&mut vm_untrained, cfg_open, &mut res_untrained);

    println!(
        "[phase43_wrela_live_mind] DialogueFrontier x 3.25M AgentMindV2 ({} params): sighted={s_ex}/{s_tot} exact ({s_attr}/{s_atot} attrs) | sdf_wall_occluded={w_ex}/{w_tot} ({w_attr}/{w_atot} attrs) | untrained={u_ex}/{u_tot} ({u_attr}/{u_atot} attrs) | energy_rem_mj={}",
        acc.total_learned_params,
        vm_sighted.read_field::<i32>("speaker_energy_mj", 0).unwrap()
    );

    assert_eq!(s_tot, 9);
    assert!(
        s_ex >= 7 && s_attr >= 24,
        "Sighted 3.25M AgentMindV2 driven by compiled DialogueFrontier.Wrela failed held-out compositional grounding: {s_ex}/9 exact, {s_attr}/27 attrs"
    );
    assert_eq!(
        w_ex, 0,
        "Physical .Wrela SDF stone-wall occluded control must NOT solve unseen 3-word compositions: got {w_ex}/9"
    );
    assert_eq!(
        u_ex, 0,
        "Untrained 3.25M AgentMindV2 control must score 0/9: got {u_ex}/9"
    );
    assert_eq!(u_attr, 0);
    assert_eq!(vm_sighted.read_field::<i32>("speaker_energy_mj", 0).unwrap(), 12_800);
}

// ============================================================================
// Helpers for Real Compiled `MillFrontier.Wrela` x Genuine 3.25M Neural AgentMindV2
// ============================================================================

fn pack_mill_cfg(
    pair_seed: u16,
    hidden_cause: u8,
    shuttered_upstream: bool,
    initial_energy_override: Option<u16>,
) -> i32 {
    let e_field: i32 = match initial_energy_override {
        None => 0,
        Some(e) => i32::from(e) + 1,
    };
    i32::from(pair_seed)
        | (i32::from(hidden_cause & 1) << 16)
        | (i32::from(shuttered_upstream) << 17)
        | ((e_field & 4095) << 18)
}

fn assert_mill_conservation(vm: &WrelaInstance) {
    let w_sum = vm.read_field::<i32>("main_spring_stock", 0).unwrap()
        + vm.read_field::<i32>("aux_spring_stock", 0).unwrap()
        + vm.read_field::<i32>("headpond_water", 0).unwrap()
        + vm.read_field::<i32>("channel_water", 0).unwrap()
        + vm.read_field::<i32>("race_water", 0).unwrap()
        + vm.read_field::<i32>("tailrace_water", 0).unwrap()
        + vm.read_field::<i32>("spillway_water", 0).unwrap();
    assert_eq!(w_sum, 12_000, "mill_water_closed drift");
    let g = vm.read_field::<i32>("grain_hopper_g", 0).unwrap();
    let f = vm.read_field::<i32>("flour_milled_g", 0).unwrap();
    assert!(g >= 0 && f >= 0 && g + f == 4_000, "mill_grain_closed drift");
    let e = vm.read_field::<i32>("energy_mj", 0).unwrap();
    let r = vm.read_field::<i32>("energy_reserve_mj", 0).unwrap();
    let h = vm.read_field::<i32>("heat_mj", 0).unwrap();
    let a = vm.read_field::<i32>("acoustic_mj", 0).unwrap();
    assert!(e >= 0 && r >= 0 && h >= 0 && a >= 0 && e + r + h + a == 2_000);
}

// Public cause-independent layout hash matching `cartridges/std/mill_hydraulics.Wrela`
// (strictly determined by `pair_seed`, zero hidden cause or mechanism data!).
fn mix31(x: i32, salt: i32) -> i32 {
    let a = (x ^ salt).wrapping_mul(1_103_515_245).wrapping_add(12_345) & 2_147_483_647;
    let b = (a ^ (a >> 13))
        .wrapping_mul(1_664_525)
        .wrapping_add(1_013_904_223)
        & 2_147_483_647;
    (b ^ (b >> 16)) & 2_147_483_647
}

fn range_i32(h: i32, lo: i32, hi: i32) -> i32 {
    let span = hi - lo + 1;
    lo + ((h & 2_147_483_647) % span)
}

fn wrela_mill_site_map(seed: u16) -> PermittedSiteMap {
    let s = i32::from(seed);
    let mx = range_i32(mix31(s, 101), -2000, 2000);
    let mz = range_i32(mix31(s, 103), -2000, 2000);
    let side = if (mix31(s, 107) & 1) == 0 { 1 } else { -1 };
    let rz = mz + range_i32(mix31(s, 157), 4200, 5600);
    PermittedSiteMap {
        station_coords: [
            Vec2Mm { x: mx, z: mz },
            Vec2Mm {
                x: mx + side * range_i32(mix31(s, 109), 2000, 3600),
                z: mz + range_i32(mix31(s, 113), -1200, 1200),
            },
            Vec2Mm {
                x: mx - side * range_i32(mix31(s, 127), 2000, 3600),
                z: mz + range_i32(mix31(s, 131), -1200, 1200),
            },
            Vec2Mm {
                x: mx + range_i32(mix31(s, 137), -1400, 1400),
                z: mz - range_i32(mix31(s, 139), 1800, 3000),
            },
            Vec2Mm {
                x: mx + side * range_i32(mix31(s, 149), 4200, 6200),
                z: mz + range_i32(mix31(s, 151), -2200, 2200),
            },
            Vec2Mm {
                x: mx + range_i32(mix31(s, 163), -2400, 2400),
                z: rz + range_i32(mix31(s, 167), 3600, 6000),
            },
        ],
    }
}

/// Strictly `@sensorium`-only wrapper around a live compiled `MillFrontier.Wrela` Wasmtime VM.
struct WrelaMillActor {
    vm: WrelaInstance,
    manifest: CartridgeManifest,
    cfg: i32,
    site_map: PermittedSiteMap,
}

impl WrelaMillActor {
    fn new(compiled: &CompiledWorld, seed: u16, cause: u8, shuttered: bool, energy: Option<u16>) -> Self {
        Self {
            vm: compiled.spawn_vm(),
            manifest: compiled.manifest(),
            cfg: pack_mill_cfg(seed, cause, shuttered, energy),
            site_map: wrela_mill_site_map(seed),
        }
    }

    fn step(&mut self, cmd: i32) -> PermittedObservation {
        assert!(self.vm.push_channel("env_config", &self.cfg.to_le_bytes()).unwrap());
        assert!(self.vm.push_channel("actor_cmd", &cmd.to_le_bytes()).unwrap());
        assert!(self.vm.push_channel("actor_payload", &0i32.to_le_bytes()).unwrap());
        self.vm.step_v2(100_000_000).unwrap();
        assert_mill_conservation(&self.vm);
        self.read_permitted_obs()
    }

    fn read_permitted_obs(&self) -> PermittedObservation {
        let pkt = read_leech24(&self.manifest, &self.vm, "obs_packet");
        let mut optical_8d = [0i16; 8];
        let mut acoustic_8d = [0i16; 8];
        let mut tactile_4d = [0i16; 4];
        let mut local_marker = [0i16; 4];
        optical_8d.copy_from_slice(&pkt[0..8]);
        acoustic_8d.copy_from_slice(&pkt[8..16]);
        tactile_4d.copy_from_slice(&pkt[16..20]);
        local_marker.copy_from_slice(&pkt[20..24]);
        let st = match self.vm.read_field::<i32>("obs_nearest", 0).unwrap() {
            0 => StationId::MillRace,
            1 => StationId::ActuatorSlot0,
            2 => StationId::ActuatorSlot1,
            3 => StationId::WaveScrollShelf,
            4 => StationId::DistractorChime,
            _ => StationId::UpstreamHeadpond,
        };
        let mut observed_scroll = [0u8; MILL_SCROLL_BYTES];
        let sw = self.vm.read_field::<i32>("obs_scroll_word", 0).unwrap();
        observed_scroll[0..4].copy_from_slice(&sw.to_le_bytes());
        PermittedObservation {
            tick: self.vm.read_field::<i32>("obs_tick", 0).unwrap() as u32,
            pos_mm: Vec2Mm {
                x: self.vm.read_field::<i32>("obs_pos_x", 0).unwrap(),
                z: self.vm.read_field::<i32>("obs_pos_z", 0).unwrap(),
            },
            nearest_station: st,
            at_station: self.vm.read_field::<i32>("obs_at_station", 0).unwrap() != 0,
            energy_mj: self.vm.read_field::<i32>("obs_energy_mj", 0).unwrap(),
            optical_8d,
            acoustic_8d,
            tactile_4d,
            local_marker,
            observed_mill_rpm_q8: self.vm.read_field::<i32>("obs_mill_rpm_q8", 0).unwrap(),
            observed_flour_g: self.vm.read_field::<i32>("obs_flour_g", 0).unwrap(),
            observed_scroll,
            scroll_valid: self.vm.read_field::<i32>("obs_scroll_valid", 0).unwrap() != 0,
            action_executed: self.vm.read_field::<i32>("obs_action_executed", 0).unwrap() != 0,
            energy_spent_mj: self.vm.read_field::<i32>("obs_energy_spent_mj", 0).unwrap(),
        }
    }

    fn walk_to(&mut self, target: StationId, max_steps: usize) -> PermittedObservation {
        let cmd = match target {
            StationId::MillRace => MILL_CMD_STEP_MILL,
            StationId::ActuatorSlot0 => MILL_CMD_STEP_ACT0,
            StationId::ActuatorSlot1 => MILL_CMD_STEP_ACT1,
            StationId::DistractorChime => MILL_CMD_STEP_CHIME,
            StationId::UpstreamHeadpond => MILL_CMD_STEP_HEADPOND,
            StationId::WaveScrollShelf => 4,
        };
        let mut obs = self.read_permitted_obs();
        for _ in 0..max_steps {
            obs = self.step(cmd);
            if obs.at_station && obs.nearest_station == target {
                break;
            }
        }
        obs
    }
}

#[derive(Clone, Copy)]
enum WrelaMillPolicy {
    NeuralEvoi,
    NeuralSurpriseCuriosity,
}

struct WrelaEpisodeOutcome {
    repaired: bool,
    visited_upstream: bool,
    visited_chime: bool,
    wrong_toggles: u32,
    flour_g: i32,
}

/// Site-wiring acquaintance strictly on compiled `MillFrontier.Wrela` via Online E-Prop
/// (reads ONLY `@sensorium` `PermittedObservation`, ZERO privileged access!).
fn wrela_site_acquaintance(
    compiled: &CompiledWorld,
    mind: &mut BlanketEnforcedResident,
    seed: u16,
) {
    let mut env = WrelaMillActor::new(compiled, seed, 0, false, None);
    let init = env.step(MILL_CMD_REST);
    let site_marker = init.local_marker;
    let _ = env.walk_to(StationId::UpstreamHeadpond, 16);
    let obs_up = env.step(MILL_CMD_INSPECT);
    let up_perc = neural_perceive_obs(mind, &obs_up);
    // Test slot 0 physically on compiled MillFrontier.Wrela and check neural perceived mill health!
    let _ = env.walk_to(StationId::ActuatorSlot0, 16);
    let _ = env.step(MILL_CMD_TOGGLE_0);
    let _ = env.walk_to(StationId::MillRace, 16);
    let obs_m = env.step(MILL_CMD_REST);
    let perc = neural_perceive_obs(mind, &obs_m);
    let winning_slot = if perc.predicted_health_tok == TOK_HEALTH_RESTORED {
        0u8
    } else {
        1u8
    };
    adapt_site_wiring_via_online_eprop(mind, up_perc.predicted_hyd_tok, winning_slot, site_marker);
}

/// Run one full embodied episode on REAL compiled `MillFrontier.Wrela` (Wasmtime) under a tight
/// equal `78 mJ` budget using strictly `@sensorium` observations and genuine 3.25M-param `AgentMindV2`!
fn run_wrela_mill_episode(
    compiled: &CompiledWorld,
    mind: &mut BlanketEnforcedResident,
    seed: u16,
    cause: u8,
    policy: WrelaMillPolicy,
) -> WrelaEpisodeOutcome {
    let mut env = WrelaMillActor::new(compiled, seed, cause, false, Some(78));
    let mut obs = env.step(MILL_CMD_REST);
    let site_marker = obs.local_marker;
    let site_map = env.site_map;
    let perms = SiteActionPermissions::FULL;

    let mut visited_upstream = false;
    let mut visited_chime = false;
    let mut wrong_toggles = 0u32;

    // 1. Choose epistemic probe strictly from `AgentMindV2`'s 3.25M neural logits!
    let candidates = [
        CandidateProbe::InspectUpstreamHeadpond,
        CandidateProbe::InspectDistractorChime,
    ];
    let chosen_probe = match policy {
        WrelaMillPolicy::NeuralEvoi => {
            let mut best = None;
            let mut best_evoi = 0i32;
            for p in candidates {
                if let Some((evoi, _, _)) =
                    neural_compute_probe_evoi_q8(mind, &obs, p, [2048, 2048], site_map, perms, false)
                {
                    if evoi > best_evoi {
                        best_evoi = evoi;
                        best = Some(p);
                    }
                }
            }
            best
        }
        WrelaMillPolicy::NeuralSurpriseCuriosity => {
            // Genuine neural predictive Shannon entropy H_neural(o' | s, probe) from AgentMindV2!
            let mut best = None;
            let mut best_ent = i32::MIN;
            for p in candidates {
                let ent = neural_predict_next_obs_entropy_q12(mind, &obs, p);
                if ent > best_ent {
                    best_ent = ent;
                    best = Some(p);
                }
            }
            best
        }
    };

    let mut probe_obs = obs.clone();
    match chosen_probe {
        Some(CandidateProbe::InspectUpstreamHeadpond) => {
            visited_upstream = true;
            let _ = env.walk_to(StationId::UpstreamHeadpond, 16);
            probe_obs = env.step(MILL_CMD_INSPECT);
        }
        Some(CandidateProbe::InspectDistractorChime) => {
            visited_chime = true;
            let _ = env.walk_to(StationId::DistractorChime, 16);
            probe_obs = env.step(MILL_CMD_INSPECT);
        }
        _ => {}
    }

    // 2. Select first actuator slot strictly from `AgentMindV2`'s neural action-slot head!
    let probe_perc = neural_perceive_obs(mind, &probe_obs);
    let slot_probs = neural_predict_slot_probs_q12(mind, probe_perc.predicted_hyd_tok, site_marker);
    let first_slot = if slot_probs[0] >= slot_probs[1] { 0u8 } else { 1u8 };

    // Symmetric calibrated EVOI abstention: if NeuralEvoi finds no positive-EVOI probe to resolve
    // ambiguity, abstain cleanly (identical code path for BOTH trained and untrained weights!).
    let mut repaired = false;
    if !(matches!(policy, WrelaMillPolicy::NeuralEvoi) && chosen_probe.is_none()) {
        for &slot in &[first_slot, 1 - first_slot] {
            let (st, tog_cmd) = if slot == 0 {
                (StationId::ActuatorSlot0, MILL_CMD_TOGGLE_0)
            } else {
                (StationId::ActuatorSlot1, MILL_CMD_TOGGLE_1)
            };
            let _ = env.walk_to(st, 16);
            obs = env.step(tog_cmd);
            if !obs.action_executed {
                break;
            }
            let _ = env.walk_to(StationId::MillRace, 16);
            obs = env.step(MILL_CMD_REST);
            let h_perc = neural_perceive_obs(mind, &obs);
            if h_perc.predicted_health_tok == TOK_HEALTH_RESTORED {
                repaired = true;
                break;
            } else {
                wrong_toggles += 1;
                // Reversible revert of ineffective toggle if budget allows
                let _ = env.walk_to(st, 16);
                let _ = env.step(tog_cmd);
            }
        }
    }

    // Settle to tick 48 so milled flour reflects sustained physical wheel restoration!
    while env.read_permitted_obs().tick < 48 {
        let _ = env.step(MILL_CMD_REST);
    }
    let final_flow = env.vm.read_field::<i32>("last_gate_flow", 0).unwrap();
    let final_flour = env.vm.read_field::<i32>("flour_milled_g", 0).unwrap();

    WrelaEpisodeOutcome {
        repaired: repaired && final_flow == 32,
        visited_upstream,
        visited_chime,
        wrong_toggles,
        flour_g: final_flour,
    }
}

// ============================================================================
// TEST 3: Real Compiled `MillFrontier.Wrela` (Wasmtime) x Genuine 3.25M-Param
//         Neural `AgentMindV2` (EVOI vs Untrained vs Genuine Neural-Surprise Curiosity)
// ============================================================================

#[test]
fn mill_frontier_wasm_drives_3m_neural_agent_mind_v2_evoi_vs_curiosity_and_untrained() {
    let mut w = worker();
    let compiled = CompiledWorld::compile(&mut w, &mill_path(), MILL_WORLD);

    // 1. Train genuine 3.25M-param `AgentMindV2` ONCE strictly on disjoint training seeds `100..111`.
    let mut base_mind = BlanketEnforcedResident::new(
        41,
        MindConfig::default_verified(0x4E30_2026),
        1_000_000_000,
    );
    let mut train_triples = Vec::with_capacity(12);
    for s in 100u64..112u64 {
        let pair = MatchedAmbiguityPair::from_seed(s);
        let layout = pair.gate_restricted.layout().clone();
        let shut_cause = if (s & 1) == 0 {
            HiddenHydraulicCause::RestrictedInletGate
        } else {
            HiddenHydraulicCause::LowUpstreamSupply
        };
        let w_shut = MillWorld::new(layout, shut_cause, false);
        train_triples.push((pair.gate_restricted, pair.supply_low, w_shut));
    }
    let train_rep = train_neural_mill_mind(&mut base_mind, &mut train_triples, 9);
    assert_eq!(train_rep.classification, NEURAL_MILL_CLASSIFICATION);
    assert!(train_rep.learned_params >= 3_250_000);

    // 2. Zero-Shot Neural Perception & Forward Surprise directly on REAL COMPILED `MillFrontier.Wrela`
    //    across strictly held-out unseen seeds `5000..5007` (8 seeds x 3 regimes = 24 regimes)!
    let mut perc_mind = base_mind.clone();
    let mut unt_mind = BlanketEnforcedResident::new(
        42,
        MindConfig::default_verified(0x0000_4E30),
        1_000_000_000,
    );
    let mut tr_hyd_hits = 0u32;
    let mut un_hyd_hits = 0u32;
    let mut chime_ent_sum = 0i64;
    let mut up_ent_sum = 0i64;
    let mut chime_loss_sum = 0i64;
    let mut up_loss_sum = 0i64;

    for seed in 5000u16..5008u16 {
        let mut e_g = WrelaMillActor::new(&compiled, seed, 0, false, None);
        let mut e_s = WrelaMillActor::new(&compiled, seed, 1, false, None);
        let mut e_sh = WrelaMillActor::new(&compiled, seed, 0, true, None);

        let init_g = e_g.step(MILL_CMD_REST);
        let _ = e_g.walk_to(StationId::DistractorChime, 16);
        let chime_g = e_g.step(MILL_CMD_INSPECT);
        let _ = e_g.walk_to(StationId::UpstreamHeadpond, 16);
        let up_g = e_g.step(MILL_CMD_INSPECT);

        let _ = e_s.step(MILL_CMD_REST);
        let _ = e_s.walk_to(StationId::UpstreamHeadpond, 16);
        let up_s = e_s.step(MILL_CMD_INSPECT);

        let _ = e_sh.step(MILL_CMD_REST);
        let _ = e_sh.walk_to(StationId::UpstreamHeadpond, 16);
        let up_sh = e_sh.step(MILL_CMD_INSPECT);

        // Verify zero-shot hydraulic regime perception (High vs Low vs Shuttered) on compiled .Wrela!
        for (obs, exp_tok) in [
            (&up_g, TOK_HYD_REGIME_HIGH),
            (&up_s, TOK_HYD_REGIME_LOW),
            (&up_sh, TOK_HYD_UNINFORMATIVE),
        ] {
            if neural_perceive_obs(&mut perc_mind, obs).predicted_hyd_tok == exp_tok {
                tr_hyd_hits += 1;
            }
            if neural_perceive_obs(&mut unt_mind, obs).predicted_hyd_tok == exp_tok {
                un_hyd_hits += 1;
            }
        }
        assert_eq!(
            neural_perceive_obs(&mut perc_mind, &init_g).predicted_health_tok,
            TOK_HEALTH_LOW_FLOW
        );

        chime_ent_sum += i64::from(neural_predict_next_obs_entropy_q12(
            &mut perc_mind,
            &init_g,
            CandidateProbe::InspectDistractorChime,
        ));
        up_ent_sum += i64::from(neural_predict_next_obs_entropy_q12(
            &mut perc_mind,
            &init_g,
            CandidateProbe::InspectUpstreamHeadpond,
        ));
        chime_loss_sum += i64::from(neural_realized_prediction_loss_q12(
            &mut perc_mind,
            &init_g,
            CandidateProbe::InspectDistractorChime,
            &chime_g,
        ));
        up_loss_sum += i64::from(neural_realized_prediction_loss_q12(
            &mut perc_mind,
            &init_g,
            CandidateProbe::InspectUpstreamHeadpond,
            &up_g,
        ));
    }

    assert!(
        tr_hyd_hits >= 22 && tr_hyd_hits > un_hyd_hits + 6,
        "Trained 3.25M AgentMindV2 zero-shot perception on MillFrontier.Wrela too weak: {tr_hyd_hits}/24 vs untrained {un_hyd_hits}/24"
    );
    assert!(
        chime_ent_sum > up_ent_sum + 8 * 4096,
        "Neural predictive entropy must be much higher for MillFrontier DistractorChime than Upstream"
    );
    assert!(
        chime_loss_sum > up_loss_sum,
        "Realized neural CE loss must be higher for MillFrontier DistractorChime than Upstream"
    );

    // 3. Full Embodied Multi-Step Episode Comparison on REAL COMPILED `MillFrontier.Wrela`
    //    across 16 unseen matched ambiguity worlds (seeds 5000..5007 x 2 causes, 78 mJ budget)!
    let mut evoi_rep = 0u32;
    let mut evoi_up = 0u32;
    let mut evoi_chime = 0u32;
    let mut evoi_wrong = 0u32;
    let mut evoi_flour = 0i64;

    let mut cur_rep = 0u32;
    let mut cur_chime = 0u32;
    let mut cur_wrong = 0u32;
    let mut cur_flour = 0i64;

    let mut unt_rep = 0u32;
    let mut unt_flour = 0i64;

    for seed in 5000u16..5008u16 {
        let mut site_mind = base_mind.clone();
        wrela_site_acquaintance(&compiled, &mut site_mind, seed);

        for cause in [0u8, 1u8] {
            let mut m_evoi = site_mind.clone();
            let o_evoi =
                run_wrela_mill_episode(&compiled, &mut m_evoi, seed, cause, WrelaMillPolicy::NeuralEvoi);
            evoi_rep += u32::from(o_evoi.repaired);
            evoi_up += u32::from(o_evoi.visited_upstream);
            evoi_chime += u32::from(o_evoi.visited_chime);
            evoi_wrong += o_evoi.wrong_toggles;
            evoi_flour += i64::from(o_evoi.flour_g);

            let mut m_cur = site_mind.clone();
            let o_cur = run_wrela_mill_episode(
                &compiled,
                &mut m_cur,
                seed,
                cause,
                WrelaMillPolicy::NeuralSurpriseCuriosity,
            );
            cur_rep += u32::from(o_cur.repaired);
            cur_chime += u32::from(o_cur.visited_chime);
            cur_wrong += o_cur.wrong_toggles;
            cur_flour += i64::from(o_cur.flour_g);

            let mut m_unt = BlanketEnforcedResident::new(
                43 + u32::from(seed),
                MindConfig::default_verified(0x9999 ^ u64::from(seed)),
                1_000_000_000,
            );
            let o_unt = run_wrela_mill_episode(
                &compiled,
                &mut m_unt,
                seed,
                cause,
                WrelaMillPolicy::NeuralEvoi,
            );
            unt_rep += u32::from(o_unt.repaired);
            unt_flour += i64::from(o_unt.flour_g);
        }
    }

    println!(
        "[phase43_wrela_live_mind] MillFrontier.Wrela x 3.25M AgentMindV2 (16 unseen worlds, 78mJ):\n  \
         zero_shot_hyd: trained={tr_hyd_hits}/24 vs untrained={un_hyd_hits}/24 | H_chime={:.2}b vs H_up={:.2}b | CE_chime={:.2}b vs CE_up={:.2}b\n  \
         NeuralEVOI: repaired={evoi_rep}/16 upstream={evoi_up}/16 chime={evoi_chime}/16 wrong_tog={evoi_wrong} avg_flour={:.1}g\n  \
         NeuralCuriosity: repaired={cur_rep}/16 chime={cur_chime}/16 wrong_tog={cur_wrong} avg_flour={:.1}g\n  \
         Untrained: repaired={unt_rep}/16 avg_flour={:.1}g",
        (chime_ent_sum as f64) / (8.0 * 4096.0),
        (up_ent_sum as f64) / (8.0 * 4096.0),
        (chime_loss_sum as f64) / (8.0 * 4096.0),
        (up_loss_sum as f64) / (8.0 * 4096.0),
        (evoi_flour as f64) / 16.0,
        (cur_flour as f64) / 16.0,
        (unt_flour as f64) / 16.0,
    );

    assert_eq!(evoi_rep, 16, "Neural EVOI must repair 16/16 unseen MillFrontier.Wrela worlds");
    assert_eq!(evoi_up, 16, "Neural EVOI must probe UpstreamHeadpond on 16/16 worlds");
    assert_eq!(evoi_chime, 0, "Neural EVOI must reject DistractorChime on 16/16 worlds");
    assert_eq!(evoi_wrong, 0, "Neural EVOI must commit 0 wrong actuator toggles");
    assert_eq!(cur_chime, 16, "Genuine neural-surprise curiosity must be trapped by DistractorChime");
    assert!(
        evoi_rep > cur_rep && evoi_flour > cur_flour,
        "Neural EVOI ({evoi_rep}/16, {evoi_flour}g) must beat Neural-Surprise Curiosity ({cur_rep}/16, {cur_flour}g)"
    );
    assert!(
        unt_rep <= 4 && evoi_rep > unt_rep + 10,
        "Untrained 3.25M AgentMindV2 should fail without learning: got {unt_rep}/16"
    );
}

// ============================================================================
// TEST 4: Live HTTP/JSON + SSE `DialogueSessionServer` Backed Directly by REAL
//         Compiled `DialogueFrontier.Wrela` (Wasmtime) x 3.25M `RealMindDialogueResident`
// ============================================================================

fn http_call(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).expect("connect DialogueSessionServer");
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    let payload = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut raw = String::new();
    let _ = stream.read_to_string(&mut raw);
    let mut parts = raw.splitn(2, "\r\n\r\n");
    let head = parts.next().unwrap_or("");
    let body_out = parts.next().unwrap_or("").to_string();
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (status, body_out)
}

#[test]
fn live_http_dialogue_frontier_wasm_drives_3m_real_mind_vs_wall_untrained_and_422_depletion() {
    let mut w = worker();
    let compiled = CompiledDialogueFrontier::compile(&mut w, &dialogue_path()).unwrap();

    let start_srv = |cfg: WrelaDialogueConfig, rid: u32, seed: u64| {
        let resident = RealMindDialogueResident::new(rid, seed);
        let backend = WrelaDialogueSessionBackend::new(&compiled, cfg, "real-mind-v2", resident)
            .expect("WrelaDialogueSessionBackend::new");
        DialogueSessionServer::start("127.0.0.1:0", Box::new(backend))
            .expect("start DialogueSessionServer")
    };

    let srv_sighted = start_srv(WrelaDialogueConfig::default(), 1, 0xD1A1_0601);
    let srv_walled = start_srv(
        WrelaDialogueConfig {
            wall_present: true,
            soundproof_wall: false,
            energy_override_mj: None,
        },
        2,
        0xD1A1_0601,
    );
    let srv_untrained = start_srv(WrelaDialogueConfig::default(), 3, 0xD1A1_0601);
    let srv_depleted = start_srv(
        WrelaDialogueConfig {
            wall_present: false,
            soundproof_wall: false,
            energy_override_mj: Some(5),
        },
        4,
        0xD1A1_0601,
    );

    let addr_s = srv_sighted.local_addr();
    let addr_w = srv_walled.local_addr();
    let addr_u = srv_untrained.local_addr();
    let addr_d = srv_depleted.local_addr();

    // 1. GET /api/state anti-telepathy check (zero private weights or secret internals leaked!):
    let (st_state, raw_state) = http_call(addr_s, "GET", "/api/state", None);
    assert_eq!(st_state, 200);
    assert!(!raw_state.contains("w_lm_head"));
    assert!(!raw_state.contains("episodic_slots"));
    assert!(!raw_state.contains("spatial_transport"));

    // 2. Exercise live /api/move, /api/look, and /api/point on compiled DialogueFrontier.Wrela:
    let mv_body = serde_json::json!({ "position_mm": [0, 1600, -400] }).to_string();
    let lk_body = serde_json::json!({ "target_mm": gallery_object_center_mm(0) }).to_string();
    for addr in [addr_s, addr_w, addr_u] {
        let (stm, rawm) = http_call(addr, "POST", "/api/move", Some(&mv_body));
        assert_eq!(stm, 200, "move failed: {rawm}");
        let mr: MoveResponse = serde_json::from_str(&rawm).unwrap();
        assert!(mr.ok && mr.position_mm == [0, 1600, -400]);

        let (stl, rawl) = http_call(addr, "POST", "/api/look", Some(&lk_body));
        assert_eq!(stl, 200, "look failed: {rawl}");
        let lr: LookResponse = serde_json::from_str(&rawl).unwrap();
        assert!(lr.ok);
    }

    let pt_body = serde_json::json!({ "target_mm": gallery_object_center_mm(1) }).to_string();
    let (stp_s, rawp_s) = http_call(addr_s, "POST", "/api/point", Some(&pt_body));
    assert_eq!(stp_s, 200, "point sighted failed: {rawp_s}");
    let pr_s: PointResponse = serde_json::from_str(&rawp_s).unwrap();
    assert!(pr_s.resident_los[0].dual_los_clear);

    let (stp_w, rawp_w) = http_call(addr_w, "POST", "/api/point", Some(&pt_body));
    assert_eq!(stp_w, 200, "point walled failed: {rawp_w}");
    let pr_w: PointResponse = serde_json::from_str(&rawp_w).unwrap();
    assert!(
        !pr_w.resident_los[0].dual_los_clear,
        "SDF stone wall in DialogueFrontier.Wrela must block dual-LOS over HTTP /api/point!"
    );

    // 3. Fail-closed HTTP 422 energy depletion control on compiled DialogueFrontier.Wrela!
    let deplete_talk = serde_json::json!({
        "text": "red cube wood",
        "point_target_mm": gallery_object_center_mm(0),
    })
    .to_string();
    let (st_422, raw_422) = http_call(addr_d, "POST", "/api/talk", Some(&deplete_talk));
    assert_eq!(
        st_422, 422,
        "Under-powered speaker (5 mJ < 20 mJ) MUST return HTTP 422 fail-closed: {raw_422}"
    );
    let err_resp: TalkResponse = serde_json::from_str(&raw_422).unwrap();
    assert!(!err_resp.ok);
    assert!(err_resp
        .error
        .as_deref()
        .unwrap_or("")
        .contains("required 20 mJ, available 5 mJ"));
    assert!(err_resp.emitted_tokens.is_empty());
    assert_eq!(err_resp.speaker_energy_ledger.available_mj, 5);
    assert_eq!(err_resp.speaker_energy_ledger.drift_mj, 0);

    // 4. Ostensive 3-word teaching over live HTTP `/api/talk` (18 train objects x 20 shuffled rounds):
    let mut train_objs = Vec::with_capacity(18);
    for c in 0..3usize {
        for s in 0..3usize {
            for m in 0..3usize {
                if (c + s + m) % 3 != 0 {
                    train_objs.push((c, s, m));
                }
            }
        }
    }
    for round in 0..20usize {
        for i in 0..train_objs.len() {
            let (c, s, m) = train_objs[(i * 7 + round * 5) % train_objs.len()];
            let obj_id = (c * 9 + s * 3 + m) as u8;
            let body = serde_json::json!({
                "text": format!("{} {} {}", COLORS[c], SHAPES[s], MATERIALS[m]),
                "point_target_mm": gallery_object_center_mm(obj_id),
            })
            .to_string();

            let (st1, raw1) = http_call(addr_s, "POST", "/api/talk", Some(&body));
            assert_eq!(st1, 200, "sighted talk failed: {raw1}");
            let r1: TalkResponse = serde_json::from_str(&raw1).unwrap();
            assert_eq!(r1.speaker_energy_ledger.drift_mj, 0);
            assert_eq!(r1.resident_outcomes[0].resident_energy_ledger.drift_mj, 0);
            assert!(r1.resident_outcomes[0].pointing_los.as_ref().unwrap().dual_los_clear);

            let (st2, raw2) = http_call(addr_w, "POST", "/api/talk", Some(&body));
            assert_eq!(st2, 200, "walled talk failed: {raw2}");
            let r2: TalkResponse = serde_json::from_str(&raw2).unwrap();
            assert_eq!(r2.speaker_energy_ledger.drift_mj, 0);
            assert!(!r2.resident_outcomes[0].pointing_los.as_ref().unwrap().dual_los_clear);
            assert_eq!(r2.resident_outcomes[0].acoustic_arrival.received_tokens.len(), 3);
        }
    }

    // 5. Genuine Sleep Integer-Muon BPTT over live HTTP `/api/sleep`:
    let slp_body = serde_json::json!({ "ticks": 10 }).to_string();
    for addr in [addr_s, addr_w] {
        let (sts, raws) = http_call(addr, "POST", "/api/sleep", Some(&slp_body));
        assert_eq!(sts, 200, "sleep failed: {raws}");
        let sr: SleepResponse = serde_json::from_str(&raws).unwrap();
        assert!(sr.ok && sr.reports[0].episodes_replayed > 0);
    }

    // 6. Silent pointing HTTP `/api/talk` evaluation on all 9 STRICTLY HELD-OUT unseen 3-word objects!
    let eval_http = |addr: SocketAddr| -> (usize, usize, usize, usize) {
        let mut exact = 0usize;
        let mut total = 0usize;
        let mut attr_hits = 0usize;
        let mut attr_total = 0usize;
        for c in 0..3usize {
            for s in 0..3usize {
                for m in 0..3usize {
                    if (c + s + m) % 3 != 0 {
                        continue;
                    }
                    let obj_id = (c * 9 + s * 3 + m) as u8;
                    let body = serde_json::json!({
                        "text": "",
                        "point_target_mm": gallery_object_center_mm(obj_id),
                    })
                    .to_string();
                    let (st, raw) = http_call(addr, "POST", "/api/talk", Some(&body));
                    assert_eq!(st, 200, "eval talk failed: {raw}");
                    let tr: TalkResponse = serde_json::from_str(&raw).unwrap();
                    assert_eq!(tr.speaker_energy_ledger.drift_mj, 0);
                    assert_eq!(tr.resident_outcomes[0].resident_energy_ledger.drift_mj, 0);
                    let got = tr.resident_outcomes[0].response_transcript.trim().to_string();
                    let parts: Vec<&str> = got.split_whitespace().collect();
                    let exp = [COLORS[c], SHAPES[s], MATERIALS[m]];
                    for k in 0..3 {
                        if parts.get(k).copied() == Some(exp[k]) {
                            attr_hits += 1;
                        }
                        attr_total += 1;
                    }
                    if parts == exp {
                        exact += 1;
                    }
                    total += 1;
                }
            }
        }
        (exact, total, attr_hits, attr_total)
    };

    let (s_ex, s_tot, s_attr, s_atot) = eval_http(addr_s);
    let (w_ex, w_tot, w_attr, w_atot) = eval_http(addr_w);
    let (u_ex, u_tot, u_attr, u_atot) = eval_http(addr_u);

    // 7. Verify SSE `/api/events` streams real `text/event-stream` events from compiled DialogueFrontier:
    let mut sse = TcpStream::connect(addr_s).unwrap();
    sse.set_read_timeout(Some(std::time::Duration::from_secs(2)))
        .unwrap();
    sse.write_all(b"GET /api/events HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut sse_raw = String::new();
    let _ = sse.read_to_string(&mut sse_raw);
    assert!(
        sse_raw.contains("text/event-stream") && sse_raw.contains("event: talk") && sse_raw.contains("event: sleep"),
        "SSE /api/events did not stream expected events: {}",
        &sse_raw[..sse_raw.len().min(512)]
    );

    println!(
        "[phase43_wrela_live_mind] LIVE HTTP DialogueSessionServer on compiled DialogueFrontier.Wrela: sighted={s_ex}/{s_tot} ({s_attr}/{s_atot} attrs) | sdf_wall={w_ex}/{w_tot} ({w_attr}/{w_atot} attrs) | untrained={u_ex}/{u_tot} ({u_attr}/{u_atot} attrs) | http_422_depletion=OK | sse=OK"
    );

    assert_eq!(s_tot, 9);
    assert!(
        s_ex >= 7 && s_attr >= 24,
        "Live HTTP sighted 3.25M AgentMindV2 on DialogueFrontier.Wrela failed: {s_ex}/9, {s_attr}/27"
    );
    assert_eq!(w_ex, 0, "Live HTTP SDF wall control must score 0/9: got {w_ex}/9");
    assert_eq!(u_ex, 0, "Live HTTP untrained control must score 0/9: got {u_ex}/9");
    assert_eq!(u_attr, 0);
}
