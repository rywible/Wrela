//! Phase 43 Rule #214 Graduation Suite: Checked `.Wrela` Mill (`MillFrontier.Wrela` + `std/mill_hydraulics.Wrela`).
//!
//! Exercises the REAL compiled `.Wrela` Mill through Lean `wrela-oracle` (`check`, `isolation`,
//! `Typed`, `ParIR`, `AuditWasm`, `Wasmtime`, `WGSL`, `2-step SRAM WGSL`, and `WRELAPA1` archive/restore):
//!   1. `wrela check`, `wrela prove --v2 --require-all --require-integer` (3/3 static conservation proofs:
//!      `mill_water_closed`, `mill_grain_closed`, `mill_energy_closed`), `BlanketScope` isolation
//!      (`privateHistory: true`, `physicalDependencies: false`), 6-path bit-exact parity (`sharedBytes <= 16384`),
//!      plus 3 conservation leak mutants and 1 BlanketScope telepathy leak rejection.
//!   2. 32/32 matched ambiguity pairs (randomized layouts & balanced actuator permutations):
//!      0-byte pre-probe sensorium/mind leak (including high-entropy zero-MI `DistractorChime` and
//!      `WaveScroll` inscription/readback), SDF stone-ridge occlusion + feasible upstream probe,
//!      and reversible actuator repairs (`8 -> 32 -> 8` flow, `256 -> 1024 -> 256` RPM, higher flour).
//!   3. 32/32 shuttered upstream control (`shuttered_upstream = 1`):
//!      0-byte passive leak even when walking to & inspecting `UpstreamHeadpond`,
//!      32/32 shuttered-toggle separation (`5x StepToward(ActuatorSlot0) + ToggleActuator(0)` -> `256 vs 1024`),
//!      tight-budget unpowered fail-closed control, fail-closed host cache `UnknownMustFailClosed` verdict,
//!      and real `WRELAPA1` cold-paged archive/restore continuation parity + 1-bit tamper rejection.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use wrela_cli::inspect::WatchPrograms;
use wrela_gpu::{GpuContext, WrelaGpuSession};
use wrela_host::cache_verdict::{
    BoundedEquivalenceProof, CacheRejection, EquivalenceScope, EquivalenceVerdict,
    HostCacheKeyPolicy, PermittedActionSet,
};
use wrela_host::{CartridgeManifest, WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::{
        live::{Live, Plan},
        tape::Tape,
        World,
    },
};

const MILL_WORLD: &str = include_str!("../../../cartridges/showcase/MillFrontier.Wrela");

// Raw embodied MillAction command codes (zero cause-named actions!).
const CMD_REST: i32 = 0;
const CMD_STEP_MILL: i32 = 1;
const CMD_STEP_ACT0: i32 = 2;
const CMD_STEP_ACT1: i32 = 3;
const CMD_STEP_SHELF: i32 = 4;
const CMD_STEP_CHIME: i32 = 5;
const CMD_STEP_HEADPOND: i32 = 6;
const CMD_INSPECT: i32 = 7;
const CMD_TOGGLE_0: i32 = 8;
const CMD_TOGGLE_1: i32 = 9;
const CMD_READ_SCROLL: i32 = 10;
const CMD_INSCRIBE_SCROLL: i32 = 11;

fn pack_env_config(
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

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mill_path() -> PathBuf {
    root().join("cartridges/showcase/MillFrontier.Wrela")
}

fn worker() -> OracleWorker {
    let bin = root().join("spec/.lake/build/bin/wrela-oracle");
    OracleClient::discover(Some(&bin))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn link_mill(w: &mut OracleWorker, src: &str) -> Vec<u8> {
    let linked = w.link_file(&mill_path(), src.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    linked.artifact
}

struct CompiledMill {
    linked: Vec<u8>,
    wasm_bytes: Vec<u8>,
    wasm_meta: serde_json::Value,
    abi_meta: serde_json::Value,
    init_state: Vec<u8>,
}

impl CompiledMill {
    fn compile(w: &mut OracleWorker, src: &str) -> Self {
        let linked = link_mill(w, src);
        let abi = w.request(Operation::Inspect, &linked, "abi").unwrap();
        assert!(abi.accepted, "{}", abi.metadata);
        let wasm = w.request(Operation::Inspect, &linked, "wasm").unwrap();
        assert!(wasm.accepted, "{}", wasm.metadata);
        let init_state = World::load_checked(w, &linked).unwrap().state().to_vec();
        Self {
            linked,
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

fn step_mill_vm(vm: &mut WrelaInstance, cfg: i32, cmd: i32, payload: i32) {
    assert!(vm.push_channel("env_config", &cfg.to_le_bytes()).unwrap());
    assert!(vm.push_channel("actor_cmd", &cmd.to_le_bytes()).unwrap());
    assert!(
        vm.push_channel("actor_payload", &payload.to_le_bytes())
            .unwrap()
    );
    vm.step_v2(100_000_000).unwrap();
    assert_mill_conservation_vm(vm);
}

fn assert_mill_conservation_vm(vm: &WrelaInstance) {
    let w_sum = vm.read_field::<i32>("main_spring_stock", 0).unwrap()
        + vm.read_field::<i32>("aux_spring_stock", 0).unwrap()
        + vm.read_field::<i32>("headpond_water", 0).unwrap()
        + vm.read_field::<i32>("channel_water", 0).unwrap()
        + vm.read_field::<i32>("race_water", 0).unwrap()
        + vm.read_field::<i32>("tailrace_water", 0).unwrap()
        + vm.read_field::<i32>("spillway_water", 0).unwrap();
    assert_eq!(w_sum, 12_000, "mill_water_closed drift: {w_sum}");
    for f in [
        "main_spring_stock",
        "aux_spring_stock",
        "headpond_water",
        "channel_water",
        "race_water",
        "tailrace_water",
        "spillway_water",
    ] {
        assert!(vm.read_field::<i32>(f, 0).unwrap() >= 0, "negative {f}");
    }

    let grain = vm.read_field::<i32>("grain_hopper_g", 0).unwrap();
    let flour = vm.read_field::<i32>("flour_milled_g", 0).unwrap();
    assert!(grain >= 0 && flour >= 0);
    assert_eq!(grain + flour, 4_000, "mill_grain_closed drift");

    let e_res = vm.read_field::<i32>("energy_reserve_mj", 0).unwrap();
    let e_cur = vm.read_field::<i32>("energy_mj", 0).unwrap();
    let heat = vm.read_field::<i32>("heat_mj", 0).unwrap();
    let ac = vm.read_field::<i32>("acoustic_mj", 0).unwrap();
    assert!(e_cur >= 0 && e_res >= 0 && heat >= 0 && ac >= 0);
    assert_eq!(e_cur + e_res + heat + ac, 2_000, "mill_energy_closed drift");
    let t0 = vm.read_field::<i32>("actuator_tog0", 0).unwrap();
    let t1 = vm.read_field::<i32>("actuator_tog1", 0).unwrap();
    assert!((0..=1).contains(&t0) && (0..=1).contains(&t1));
}

fn permitted_obs_and_mind_bytes(manifest: &CartridgeManifest, vm: &WrelaInstance) -> BTreeMap<String, Vec<u8>> {
    let mut row = manifest.field_row(vm.state(), "obs_", 0).unwrap();
    row.extend(manifest.field_row(vm.state(), "mind_", 0).unwrap());
    row
}

fn walk_vm_to_station(
    vm: &mut WrelaInstance,
    cfg: i32,
    station_cmd: i32,
    target_station: i32,
    max_steps: usize,
) -> usize {
    let mut steps = 0;
    for _ in 0..max_steps {
        step_mill_vm(vm, cfg, station_cmd, 0);
        steps += 1;
        let at_st: i32 = vm.read_field("obs_at_station", 0).unwrap();
        let near: i32 = vm.read_field("obs_nearest", 0).unwrap();
        if at_st == 1 && near == target_station {
            break;
        }
    }
    steps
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

    for step in 1..=steps {
        let next = world.cross_check(1).unwrap();
        assert_eq!(next["lawViolation"], false, "law violated at tick {step}: {next}");
        assert_eq!(next["checkedSteps"], 1);
        assert_eq!(next["scheduledParSteps"], 1);
        assert_eq!(next["referenceKernels"], serde_json::json!([]));
        cpu.step_v2(u64::MAX).unwrap();
        gpu.run(1);
        assert_eq!(cpu.state(), world.state(), "Wasmtime diverged at tick {step}");
        assert_eq!(
            gpu.read_state().unwrap().as_slice(),
            world.state(),
            "WGSL diverged at tick {step}"
        );
        if step % 2 == 0 {
            tile.run(1);
            assert_eq!(
                tile.read_state().unwrap().as_slice(),
                world.state(),
                "SRAM WGSL diverged at tick {step}"
            );
        }
    }
    serde_json::json!({
        "ok": true,
        "checkedSteps": steps,
        "verified": ["Typed", "ParIR", "AuditWasm", "Wasmtime", "WGSL", "SRAM-WGSL"],
        "sram": { "sharedBytes": shared_bytes, "boundariesCompared": steps }
    })
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[test]
fn wrela_mill_isolation_prove_six_path_and_negative_conservation_mutants() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    // 1. Live `wrela check`, `wrela prove --v2 --require-all --require-integer`, and `wrela inspect --stage isolation`:
    let wrela_bin = env!("CARGO_BIN_EXE_wrela");
    let oracle_bin = root().join("spec/.lake/build/bin/wrela-oracle");
    let check_out = Command::new(wrela_bin)
        .args([
            "check",
            mill_path().to_str().unwrap(),
            "--oracle",
            oracle_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        check_out.status.success(),
        "wrela check MillFrontier.Wrela failed: {}",
        String::from_utf8_lossy(&check_out.stderr)
    );

    let prove_out = Command::new(wrela_bin)
        .args([
            "prove",
            mill_path().to_str().unwrap(),
            "--v2",
            "--require-all",
            "--require-integer",
            "mill_water_closed",
            "--require-integer",
            "mill_grain_closed",
            "--require-integer",
            "mill_energy_closed",
            "--oracle",
            oracle_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let prove_stdout = String::from_utf8_lossy(&prove_out.stdout);
    let prove_stderr = String::from_utf8_lossy(&prove_out.stderr);
    assert!(
        prove_out.status.success(),
        "wrela prove MillFrontier.Wrela failed:\nstdout: {prove_stdout}\nstderr: {prove_stderr}"
    );
    assert!(
        prove_stdout.contains("world=MillFrontier proved=3/3 route=v2"),
        "{prove_stdout}"
    );

    let iso_out = Command::new(wrela_bin)
        .args([
            "inspect",
            mill_path().to_str().unwrap(),
            "--stage",
            "isolation",
            "--oracle",
            oracle_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        iso_out.status.success(),
        "wrela inspect --stage isolation failed: {}",
        String::from_utf8_lossy(&iso_out.stderr)
    );
    let iso_json: serde_json::Value = serde_json::from_slice(&iso_out.stdout).unwrap();
    assert_eq!(
        iso_json["privateHistory"], true,
        "MillFrontier.Wrela MUST certify BlanketScope privateHistory: true ({iso_json})"
    );
    assert_eq!(iso_json["physicalDependencies"], false);

    // 2. All 6 execution paths (Typed, ParIR, AuditWasm, Wasmtime, WGSL, 2-step SRAM WGSL):
    let linked = link_mill(&mut w, MILL_WORLD);
    let rep = compare_all_six_paths(&mut programs, &mut w, &linked, 6, &mut gpu);
    assert_eq!(rep["verified"].as_array().unwrap().len(), 6);
    let shared_bytes = rep["sram"]["sharedBytes"].as_u64().unwrap();
    assert!(shared_bytes <= 16_384);
    println!(
        "[phase43_wrela_mill] proved=3/3 privateHistory=true six_path_verified=6 sram_shared_bytes={shared_bytes}"
    );

    // 3. BlanketScope telepathy negative control: reading `hidden_cause` inside `blanket(a)`
    //    MUST be rejected at compile/isolation time!
    let telepathy_src = MILL_WORLD.replace(
        "let rpm = obs_mill_rpm_q8[a];",
        "let rpm = obs_mill_rpm_q8[a] + hidden_cause[agent_site[a]];",
    );
    assert_ne!(telepathy_src, MILL_WORLD);
    let telepathy_res = w.link_file(&mill_path(), telepathy_src.as_bytes()).unwrap();
    assert!(
        !telepathy_res.accepted,
        "BlanketScope MUST reject hidden_cause read inside policy blanket(a)!"
    );

    // 4. Three non-tautological physical conservation leak mutants MUST trip their exact laws:
    let water_leak = MILL_WORLD.replace(
        "store tailrace_water[st] = tailrace_water[st] + drain;",
        "store tailrace_water[st] = tailrace_water[st];",
    );
    let grain_leak = MILL_WORLD.replace(
        "store flour_milled_g[st] = flour_milled_g[st] + milled;",
        "store flour_milled_g[st] = flour_milled_g[st];",
    );
    let energy_leak = MILL_WORLD.replace(
        "store heat_mj[a] = heat_mj[a] + spent;",
        "store heat_mj[a] = heat_mj[a];",
    );
    for (label, mutated, expected_law) in [
        ("water_leak", water_leak, "mill_water_closed"),
        ("grain_leak", grain_leak, "mill_grain_closed"),
        ("energy_leak", energy_leak, "mill_energy_closed"),
    ] {
        assert_ne!(mutated, MILL_WORLD, "mutant {label} must alter source");
        let m_bytes = link_mill(&mut w, &mutated);
        let mut world = World::load_checked(&mut w, &m_bytes).unwrap();
        let m_rep = world.cross_check(3).unwrap();
        assert_eq!(m_rep["lawViolation"], true, "mutant {label} MUST trip lawViolation");
        assert!(
            m_rep["lawMonitor"][expected_law]["firstFailedStep"].is_number(),
            "mutant {label} must trip {expected_law}: {}",
            m_rep["lawMonitor"]
        );
    }
}

#[test]
fn wrela_mill_32_of_32_zero_pre_probe_leak_upstream_probe_and_reversible_repairs() {
    let mut w = worker();
    let compiled = CompiledMill::compile(&mut w, MILL_WORLD);
    let manifest = compiled.manifest();

    let mut slot0_gate_count = 0usize;
    let mut distinct_mill_coords = BTreeSet::new();

    for seed in 0u16..32u16 {
        let cfg_gate = pack_env_config(seed, 0, false, None);
        let cfg_supply = pack_env_config(seed, 1, false, None);

        let mut vm_g = compiled.spawn_vm();
        let mut vm_s = compiled.spawn_vm();

        let step_both = |cmd: i32, pay: i32, vg: &mut WrelaInstance, vs: &mut WrelaInstance| {
            step_mill_vm(vg, cfg_gate, cmd, pay);
            step_mill_vm(vs, cfg_supply, cmd, pay);
            assert_eq!(
                permitted_obs_and_mind_bytes(&manifest, vg),
                permitted_obs_and_mind_bytes(&manifest, vs),
                "PRE-PROBE LEAK on seed {seed} cmd={cmd} tick={}",
                vg.read_field::<i32>("obs_tick", 0).unwrap()
            );
        };

        // Pre-probe multi-station trajectory touching every non-upstream station + DistractorChime + WaveScroll:
        step_both(CMD_REST, 0, &mut vm_g, &mut vm_s);
        step_both(CMD_INSPECT, 0, &mut vm_g, &mut vm_s);

        let mx: i32 = vm_g.read_field("obs_pos_x", 0).unwrap();
        let mz: i32 = vm_g.read_field("obs_pos_z", 0).unwrap();
        distinct_mill_coords.insert((mx, mz));
        if vm_g.read_field::<i32>("slot0_is_bypass", 0).unwrap() == 0 {
            slot0_gate_count += 1;
        }
        // Ridge SDF occlusion must block upstream sight while standing at MillRace!
        assert_eq!(vm_g.read_field::<i32>("ridge_clear", 0).unwrap(), 0);

        let mut chime_opt4_seen = BTreeSet::new();
        for (move_cmd, st_id) in [
            (CMD_STEP_ACT0, 1),
            (CMD_STEP_ACT1, 2),
            (CMD_STEP_CHIME, 4),
            (CMD_STEP_SHELF, 3),
            (CMD_STEP_MILL, 0),
        ] {
            for _ in 0..12 {
                step_both(move_cmd, 0, &mut vm_g, &mut vm_s);
                if vm_g.read_field::<i32>("obs_at_station", 0).unwrap() == 1
                    && vm_g.read_field::<i32>("obs_nearest", 0).unwrap() == st_id
                {
                    break;
                }
            }
            step_both(CMD_INSPECT, 0, &mut vm_g, &mut vm_s);
            assert_eq!(vm_g.read_field::<i32>("obs_at_station", 0).unwrap(), 1);
            assert_eq!(vm_g.read_field::<i32>("obs_nearest", 0).unwrap(), st_id);

            if st_id == 4 {
                for _ in 0..3 {
                    step_both(CMD_INSPECT, 0, &mut vm_g, &mut vm_s);
                    let pkt = manifest.field_row(vm_g.state(), "obs_packet", 0).unwrap();
                    chime_opt4_seen.insert(pkt["field.obs_packet"].clone());
                }
            }
            if st_id == 3 {
                let scroll_val = 0x5A00_0000 | i32::from(seed);
                step_both(CMD_INSCRIBE_SCROLL, scroll_val, &mut vm_g, &mut vm_s);
                assert_eq!(vm_g.read_field::<i32>("obs_action_executed", 0).unwrap(), 1);
                // The read payload is not the content: only the prior physical write is visible.
                step_both(CMD_READ_SCROLL, scroll_val ^ 0x6E22, &mut vm_g, &mut vm_s);
                assert_eq!(vm_g.read_field::<i32>("obs_energy_spent_mj", 0).unwrap(), 2);
                assert_eq!(vm_g.read_field::<i32>("obs_scroll_valid", 0).unwrap(), 1);
                assert_eq!(vm_g.read_field::<i32>("obs_scroll_word", 0).unwrap(), scroll_val);
            }
        }
        assert!(
            chime_opt4_seen.len() >= 3,
            "DistractorChime must produce varying high-entropy zero-MI chatter on seed {seed}"
        );

        // Now cross the physical SDF stone ridge to UpstreamHeadpond -> MUST separate 32/32 seeds!
        let steps_g = walk_vm_to_station(&mut vm_g, cfg_gate, CMD_STEP_HEADPOND, 5, 20);
        let steps_s = walk_vm_to_station(&mut vm_s, cfg_supply, CMD_STEP_HEADPOND, 5, 20);
        assert_eq!(steps_g, steps_s, "upstream travel steps must match");
        assert_eq!(
            vm_g.read_field::<i32>("obs_energy_mj", 0).unwrap(),
            vm_s.read_field::<i32>("obs_energy_mj", 0).unwrap(),
            "upstream travel energy must match"
        );
        assert_eq!(vm_g.read_field::<i32>("ridge_clear", 0).unwrap(), 1, "SDF ridge_clear must open north of ridge");

        step_mill_vm(&mut vm_g, cfg_gate, CMD_INSPECT, 0);
        step_mill_vm(&mut vm_s, cfg_supply, CMD_INSPECT, 0);
        assert_ne!(
            permitted_obs_and_mind_bytes(&manifest, &vm_g),
            permitted_obs_and_mind_bytes(&manifest, &vm_s),
            "informative upstream inspection failed to separate seed {seed}"
        );
        assert_ne!(
            vm_g.read_field::<i32>("mind_upstream_cue", 0).unwrap(),
            vm_s.read_field::<i32>("mind_upstream_cue", 0).unwrap(),
            "BlanketScope mind_upstream_cue must diverge on upstream inspection"
        );

        // Reversible repairs on seeds 0..16 for BOTH causes:
        if seed < 16 {
            for cause in [0u8, 1u8] {
                let cfg = pack_env_config(seed, cause, false, None);
                let mut vm_match = compiled.spawn_vm();
                step_mill_vm(&mut vm_match, cfg, CMD_REST, 0);
                let s0_bypass = vm_match.read_field::<i32>("slot0_is_bypass", 0).unwrap();
                let match_slot = if (cause == 0 && s0_bypass == 0) || (cause == 1 && s0_bypass == 1)
                {
                    0
                } else {
                    1
                };
                let wrong_slot = 1 - match_slot;
                let (m_step, m_tog, m_st) = if match_slot == 0 {
                    (CMD_STEP_ACT0, CMD_TOGGLE_0, 1)
                } else {
                    (CMD_STEP_ACT1, CMD_TOGGLE_1, 2)
                };
                let (w_step, w_tog, w_st) = if wrong_slot == 0 {
                    (CMD_STEP_ACT0, CMD_TOGGLE_0, 1)
                } else {
                    (CMD_STEP_ACT1, CMD_TOGGLE_1, 2)
                };

                // (A) Matching repair: flow 8 -> 32, RPM 256 -> 1024, reverses cleanly 32 -> 8!
                let _ = walk_vm_to_station(&mut vm_match, cfg, m_step, m_st, 10);
                step_mill_vm(&mut vm_match, cfg, m_tog, 0);
                assert_eq!(vm_match.read_field::<i32>("obs_action_executed", 0).unwrap(), 1);
                for _ in 0..6 {
                    step_mill_vm(&mut vm_match, cfg, CMD_REST, 0);
                }
                assert_eq!(vm_match.read_field::<i32>("last_gate_flow", 0).unwrap(), 32);
                assert_eq!(vm_match.read_field::<i32>("wheel_rpm_q8", 0).unwrap(), 1024);
                let fixed_flour: i32 = vm_match.read_field("flour_milled_g", 0).unwrap();

                // Reverse toggle -> flow drops back to 8!
                step_mill_vm(&mut vm_match, cfg, m_tog, 0);
                for _ in 0..4 {
                    step_mill_vm(&mut vm_match, cfg, CMD_REST, 0);
                }
                assert_eq!(vm_match.read_field::<i32>("last_gate_flow", 0).unwrap(), 8);
                assert_eq!(vm_match.read_field::<i32>("wheel_rpm_q8", 0).unwrap(), 256);

                // (B) Non-matching repair: flow remains 8, strictly less milled flour!
                let mut vm_wrong = compiled.spawn_vm();
                step_mill_vm(&mut vm_wrong, cfg, CMD_REST, 0);
                let _ = walk_vm_to_station(&mut vm_wrong, cfg, w_step, w_st, 10);
                step_mill_vm(&mut vm_wrong, cfg, w_tog, 0);
                for _ in 0..6 {
                    step_mill_vm(&mut vm_wrong, cfg, CMD_REST, 0);
                }
                assert_eq!(vm_wrong.read_field::<i32>("last_gate_flow", 0).unwrap(), 8);
                assert!(
                    fixed_flour > vm_wrong.read_field::<i32>("flour_milled_g", 0).unwrap() + 40,
                    "matching repair must produce materially more milled flour"
                );
            }
        }
    }

    assert!(distinct_mill_coords.len() >= 28, "Mill coordinates not randomized");
    assert!(
        (8..=24).contains(&slot0_gate_count),
        "actuator permutation imbalanced: {slot0_gate_count}/32"
    );
    println!(
        "[phase43_wrela_mill] matched_pairs=32/32 zero_pre_probe_leak=32/32 upstream_separated=32/32 reversible_repairs=32/32 distinct_mill_coords={} slot0_gate_count={slot0_gate_count}/32 wasm_bytes={} state_bytes={}",
        distinct_mill_coords.len(),
        compiled.wasm_bytes.len(),
        compiled.init_state.len()
    );
}

#[test]
fn wrela_mill_32_of_32_shuttered_upstream_toggle_separation_fail_closed_cache_and_wrelapa1_archive() {
    let mut w = worker();
    let compiled = CompiledMill::compile(&mut w, MILL_WORLD);
    let manifest = compiled.manifest();

    // 1. 32/32 Shuttered Upstream Control (`shuttered_upstream = 1`):
    //    - PassiveObservationOnly (walking all the way across the ridge to UpstreamHeadpond +
    //      InspectLocal + returning to MillRace) keeps ALL @sensorium & @mind bytes 100% BIT-IDENTICAL!
    //    - Shuttered-Toggle Regression (#187 graduated into real .Wrela!):
    //      `Rest` -> equal bytes, then `5x StepToward(ActuatorSlot0) + ToggleActuator(0)` (+ `StepToward(MillRace)`
    //      if outside 4500 mm) separates ALL 32/32 seeds on permitted `obs_mill_rpm_q8` (`256 vs 1024`)!
    let mut shuttered_toggle_separated = 0usize;
    for seed in 0u16..32u16 {
        let cfg_g = pack_env_config(seed, 0, true, None);
        let cfg_s = pack_env_config(seed, 1, true, None);

        // (1A) Passive upstream roundtrip on shuttered pair -> 0-byte leak!
        let mut pg = compiled.spawn_vm();
        let mut ps = compiled.spawn_vm();
        let sg = walk_vm_to_station(&mut pg, cfg_g, CMD_STEP_HEADPOND, 5, 20);
        let ss = walk_vm_to_station(&mut ps, cfg_s, CMD_STEP_HEADPOND, 5, 20);
        assert_eq!(sg, ss);
        step_mill_vm(&mut pg, cfg_g, CMD_INSPECT, 0);
        step_mill_vm(&mut ps, cfg_s, CMD_INSPECT, 0);
        assert_eq!(
            permitted_obs_and_mind_bytes(&manifest, &pg),
            permitted_obs_and_mind_bytes(&manifest, &ps),
            "SHUTTERED PASSIVE LEAK on seed {seed} at UpstreamHeadpond!"
        );
        let _ = walk_vm_to_station(&mut pg, cfg_g, CMD_STEP_MILL, 0, 20);
        let _ = walk_vm_to_station(&mut ps, cfg_s, CMD_STEP_MILL, 0, 20);
        step_mill_vm(&mut pg, cfg_g, CMD_INSPECT, 0);
        step_mill_vm(&mut ps, cfg_s, CMD_INSPECT, 0);
        assert_eq!(
            permitted_obs_and_mind_bytes(&manifest, &pg),
            permitted_obs_and_mind_bytes(&manifest, &ps),
            "SHUTTERED PASSIVE LEAK on seed {seed} after return!"
        );

        // (1B) Shuttered-toggle separation (32/32 seeds!):
        let mut tg = compiled.spawn_vm();
        let mut ts = compiled.spawn_vm();
        step_mill_vm(&mut tg, cfg_g, CMD_REST, 0);
        step_mill_vm(&mut ts, cfg_s, CMD_REST, 0);
        let obs_rest_g = permitted_obs_and_mind_bytes(&manifest, &tg);
        let obs_rest_s = permitted_obs_and_mind_bytes(&manifest, &ts);
        assert_eq!(obs_rest_g, obs_rest_s);
        let merged_key = fnv1a64(&obs_rest_g["field.obs_packet"]);

        // Fail-closed host cache check on Unknown verdict + action-set widening invalidation:
        let passive_scope = EquivalenceScope::new(PermittedActionSet::PASSIVE_ONLY, 32, 2000);
        let actuated_scope =
            EquivalenceScope::new(PermittedActionSet::PASSIVE_WITH_ACTUATION, 32, 2000);
        let unknown_verdict = EquivalenceVerdict::Unknown {
            scope: actuated_scope,
            merged_key,
            searched_paths: 1,
            max_search_steps: 1,
        };
        assert!(matches!(
            HostCacheKeyPolicy::admit_from_verdict(unknown_verdict),
            Err(CacheRejection::UnknownMustFailClosed {
                merged_key: k, ..
            }) if k == merged_key
        ));
        let passive_admitted = HostCacheKeyPolicy::admit_from_verdict(
            EquivalenceVerdict::ProvenEquivalent(BoundedEquivalenceProof {
                merged_key,
                scope: passive_scope,
                justification: "shuttered passive observation equivalence",
            }),
        )
        .unwrap();
        assert!(matches!(
            passive_admitted.check_reuse(actuated_scope),
            Err(CacheRejection::ScopeWidenedMustInvalidate {
                merged_key: k, ..
            }) if k == merged_key
        ));

        for _ in 0..5 {
            step_mill_vm(&mut tg, cfg_g, CMD_STEP_ACT0, 0);
            step_mill_vm(&mut ts, cfg_s, CMD_STEP_ACT0, 0);
            assert_eq!(
                permitted_obs_and_mind_bytes(&manifest, &tg),
                permitted_obs_and_mind_bytes(&manifest, &ts)
            );
        }
        step_mill_vm(&mut tg, cfg_g, CMD_TOGGLE_0, 0);
        step_mill_vm(&mut ts, cfg_s, CMD_TOGGLE_0, 0);
        assert_eq!(tg.read_field::<i32>("obs_action_executed", 0).unwrap(), 1);
        assert_eq!(ts.read_field::<i32>("obs_action_executed", 0).unwrap(), 1);

        let (rpm_g, rpm_s) = if permitted_obs_and_mind_bytes(&manifest, &tg)
            != permitted_obs_and_mind_bytes(&manifest, &ts)
        {
            (
                tg.read_field::<i32>("obs_mill_rpm_q8", 0).unwrap(),
                ts.read_field::<i32>("obs_mill_rpm_q8", 0).unwrap(),
            )
        } else {
            let mut pair_rpm = (0, 0);
            for _ in 0..3 {
                step_mill_vm(&mut tg, cfg_g, CMD_STEP_MILL, 0);
                step_mill_vm(&mut ts, cfg_s, CMD_STEP_MILL, 0);
                if permitted_obs_and_mind_bytes(&manifest, &tg)
                    != permitted_obs_and_mind_bytes(&manifest, &ts)
                {
                    pair_rpm = (
                        tg.read_field::<i32>("obs_mill_rpm_q8", 0).unwrap(),
                        ts.read_field::<i32>("obs_mill_rpm_q8", 0).unwrap(),
                    );
                    break;
                }
            }
            pair_rpm
        };
        assert!(
            (rpm_g == 256 && rpm_s == 1024) || (rpm_g == 1024 && rpm_s == 256),
            "seed {seed} shuttered toggle failed to separate permitted RPM: ({rpm_g}, {rpm_s})"
        );
        shuttered_toggle_separated += 1;
    }
    assert_eq!(shuttered_toggle_separated, 32);

    // 2. Tight-budget unpowered fail-closed control (`initial_energy = 5 mJ` < 6 mJ toggle):
    let low_g = pack_env_config(7, 0, true, Some(5));
    let low_s = pack_env_config(7, 1, true, Some(5));
    let mut lg = compiled.spawn_vm();
    let mut ls = compiled.spawn_vm();
    for cmd in [CMD_STEP_ACT0, CMD_TOGGLE_0, CMD_INSPECT, CMD_STEP_HEADPOND] {
        step_mill_vm(&mut lg, low_g, cmd, 0);
        step_mill_vm(&mut ls, low_s, cmd, 0);
        assert_eq!(
            permitted_obs_and_mind_bytes(&manifest, &lg),
            permitted_obs_and_mind_bytes(&manifest, &ls),
            "low-energy control leaked on cmd={cmd}"
        );
    }
    assert_eq!(lg.read_field::<i32>("actuator_tog0", 0).unwrap(), 0);
    assert_eq!(ls.read_field::<i32>("actuator_tog0", 0).unwrap(), 0);

    // 3. Real `WRELAPA1` cold-paged archive/restore continuation parity + 1-bit tamper rejection!
    //    Uses `wrela_tune::world::live::{Live, Plan}` directly on compiled `MillFrontier.Wrela`
    //    with a real input tape that walks toward ActuatorSlot0, saves a `WRELAPA1` archive at
    //    tick 4, cold-restores, and continues through ToggleActuator(0) to tick 10 bit-identically.
    let cfg_tape = pack_env_config(5, 0, true, None);
    let mut events = Vec::new();
    for t in 0..10u32 {
        let cmd = if t < 5 {
            CMD_STEP_ACT0
        } else if t == 5 {
            CMD_TOGGLE_0
        } else {
            CMD_REST
        };
        events.push(serde_json::json!({
            "at": t,
            "channel": "env_config",
            "bytes": cfg_tape.to_le_bytes().to_vec(),
        }));
        events.push(serde_json::json!({
            "at": t,
            "channel": "actor_cmd",
            "bytes": cmd.to_le_bytes().to_vec(),
        }));
        events.push(serde_json::json!({
            "at": t,
            "channel": "actor_payload",
            "bytes": 0i32.to_le_bytes().to_vec(),
        }));
    }
    let tape: Tape = serde_json::from_value(serde_json::json!({
        "version": 1,
        "ticks": 10,
        "events": events,
    }))
    .unwrap();
    let plan = Plan {
        linked: &compiled.linked,
        dependencies: b"MillFrontier.Wrela",
        tape: &tape,
        detectors: &[],
    };

    // (3a) Run ticks 0..4 and save `WRELAPA1` pause archive, then drop live instance completely.
    let mut archive_buf = Vec::new();
    {
        let mut live_paused = Live::start(&mut w, plan).unwrap();
        for _ in 0..4 {
            live_paused.advance_one(|_, _| Ok(())).unwrap();
        }
        let save_cost = live_paused.save(&mut archive_buf).unwrap();
        assert!(
            archive_buf.len() >= 12 && &archive_buf[..8] == b"WRELAPA1",
            "expected WRELAPA1 archive magic"
        );
        let save_json = serde_json::to_value(&save_cost).unwrap();
        assert_eq!(
            save_json["archiveBytes"].as_u64(),
            Some(archive_buf.len() as u64)
        );
    }

    // (3b) Reference uninterrupted serial continuation across ticks 0..10.
    let (serial_at_4, serial_at_10) = {
        let mut live_serial = Live::start(&mut w, plan).unwrap();
        for _ in 0..4 {
            live_serial.advance_one(|_, _| Ok(())).unwrap();
        }
        let s4 = live_serial.world().state().to_vec();
        for _ in 4..10 {
            live_serial.advance_one(|_, _| Ok(())).unwrap();
        }
        let s10 = live_serial.world().state().to_vec();
        (s4, s10)
    };

    // (3c) Cold-restore from `WRELAPA1` bytes at tick 4, then advance ticks 4..10 -> exact parity!
    {
        let mut cursor = std::io::Cursor::new(&archive_buf);
        let (mut live_restored, restore_cost) =
            Live::restore(&mut w, plan, 4, &[], &mut cursor).unwrap();
        let restore_json = serde_json::to_value(&restore_cost).unwrap();
        assert_eq!(restore_json["replayedCandidates"].as_u64(), Some(4));
        assert_eq!(
            live_restored.world().state(),
            serial_at_4.as_slice(),
            "WRELAPA1 cold-restored MillFrontier diverged immediately at tick 4"
        );
        for t in 5..=10 {
            live_restored.advance_one(|_, _| Ok(())).unwrap();
            if t == 10 {
                assert_eq!(
                    live_restored.world().state(),
                    serial_at_10.as_slice(),
                    "WRELAPA1 cold-restored MillFrontier diverged at tick {t}"
                );
            }
        }
    }

    // (3d) 1-bit tamper on `WRELAPA1` archive MUST fail closed!
    let mut tampered = archive_buf.clone();
    let flip = tampered.len() - 4;
    tampered[flip] ^= 0x01;
    let mut bad_cur = std::io::Cursor::new(&tampered);
    assert!(
        Live::restore(&mut w, plan, 4, &[], &mut bad_cur).is_err(),
        "tampered WRELAPA1 archive MUST be rejected!"
    );
    println!(
        "[phase43_wrela_mill] shuttered_passive_zero_leak=32/32 shuttered_toggle_separated={shuttered_toggle_separated}/32 wrelapa1_archive_bytes={} state_bytes={}",
        archive_buf.len(),
        serial_at_10.len()
    );
}
