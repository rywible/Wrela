//! Phase 41 §4.4.3 Hidden-Generator & Sealed 2D WaveCanvas Rule-Discovery Booth
//! Integration Suite: BlanketScope isolation, paid mJ conservation, counterexample
//! refinement, 256-grid held-out audit, blind-wall zero-telepathy twins, and E4 custody.
use std::path::{Path, PathBuf};
use wrela_cli::inspect::verify_tiled;
use wrela_flash::experiment_ledger::{
    BlindControlKind, BlindControlWitness, BlindedFixtureRegistry, CustodyPartition, LedgerError,
    audit_e4_contamination,
};
use wrela_gpu::{GpuContext, WrelaGpuSession};
use wrela_host::{CartridgeManifest, WrelaHost};
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};
use wrela_tune::world::World;

fn worker() -> OracleWorker {
    let worker =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    OracleClient::discover(Some(&worker))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn booth_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/bench_v2/phase41_arc_booth.Wrela")
}

fn link(worker: &mut OracleWorker, src: &str) -> Vec<u8> {
    let linked = worker.link_file(&booth_path(), src.as_bytes()).unwrap();
    assert!(linked.accepted, "oracle rejected cartridge: {}", linked.metadata);
    linked.artifact
}

fn verify_all_paths(
    w: &mut OracleWorker,
    bytes: &[u8],
    ticks: u32,
    device: &mut Option<GpuContext>,
    mut observe: impl FnMut(u32, &World<'_>) -> Result<(), String>,
) -> serde_json::Value {
    assert_eq!(ticks % 2, 0);
    if device.is_none() {
        *device = Some(GpuContext::acquire().expect("GPU/Vulkan adapter required"));
    }
    let is_physical = matches!(
        device.as_ref().unwrap().info.device_type.as_str(),
        "IntegratedGpu" | "DiscreteGpu"
    );
    if is_physical {
        return verify_tiled(w, bytes, ticks, device, observe).unwrap();
    }
    let ctx = device.as_ref().unwrap().clone();
    let abi = w.request(Operation::Inspect, bytes, "abi").unwrap();
    assert!(abi.accepted, "abi failed: {}", abi.metadata);
    let wasm = w.request(Operation::Inspect, bytes, "wasm").unwrap();
    assert!(wasm.accepted, "wasm failed: {}", wasm.metadata);
    let wgsl = w.request(Operation::Inspect, bytes, "wgsl").unwrap();
    assert!(wgsl.accepted, "wgsl failed: {}", wgsl.metadata);
    let sram = w.request(Operation::Inspect, bytes, "sram").unwrap();
    assert!(
        sram.accepted && sram.metadata["stepsPerDispatch"] == 2,
        "sram failed: {}",
        sram.metadata
    );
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

    observe(0, &world).unwrap();
    let mut last_report = serde_json::Value::Null;
    for step in 1..=ticks {
        last_report = world.cross_check(1).unwrap().clone();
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
        observe(step, &world).unwrap();
    }
    let mut report = last_report;
    report["verified"] = serde_json::json!([
        "Typed",
        "ParIR",
        "AuditWasm",
        "Wasmtime",
        "WGSL-Vulkan",
        "SRAM-WGSL-Vulkan"
    ]);
    report
}

fn read_i32(manifest: &CartridgeManifest, state: &[u8], field: &str, idx: usize) -> i32 {
    manifest
        .read_field::<i32>(state, field, idx)
        .unwrap_or_else(|e| panic!("failed reading {field}[{idx}]: {e}"))
}

#[test]
fn arc_booth_blanket_isolation_six_path_and_paid_energy_negative_control() {
    let mut w = worker();
    let mut device = None;
    let src = std::fs::read_to_string(booth_path()).unwrap();
    let bytes = link(&mut w, &src);

    // 1) Lean BlanketScope isolation proof check: ZERO physical dependencies inside policy!
    let iso = w.request(Operation::Inspect, &bytes, "isolation").unwrap();
    assert!(iso.accepted, "isolation rejected: {}", iso.metadata);
    assert_eq!(iso.metadata["privateHistory"], true, "{}", iso.metadata);
    assert_eq!(iso.metadata["physicalDependencies"], false, "{}", iso.metadata);

    // 2) 6-path execution parity + exact paid mJ conservation
    let report = verify_all_paths(&mut w, &bytes, 10, &mut device, |tick, world| {
        if tick > 0 {
            for a in 0..4 {
                let res = world.read_field::<i32>("energy_reserve", a).unwrap();
                let ht = world.read_field::<i32>("heat_mj", a).unwrap();
                assert_eq!(res + ht, 1024, "energy conserved for agent {a} at tick {tick}");
                assert_eq!(world.read_field::<i32>("paid_probes", a).unwrap(), tick as i32);
            }
        }
        Ok(())
    });
    assert_eq!(report["lawViolation"], false);
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);

    // 3) Negative control: dropping the energy debit trips booth_energy_closed at step 1!
    let free_search = src.replace("store energy_reserve[a] = res_in - cost;", "store energy_reserve[a] = res_in;");
    assert_ne!(free_search, src);
    let bad_bytes = link(&mut w, &free_search);
    let bad = verify_all_paths(&mut w, &bad_bytes, 2, &mut device, |_, _| Ok(()));
    assert_eq!(bad["lawViolation"], true);
    assert_eq!(bad["lawMonitor"]["booth_energy_closed"]["firstFailedStep"], 1);
}

#[test]
fn arc_booth_rule_discovery_counterexample_refinement_and_256_grid_audit() {
    // Run the full 410-tick discovery + challenge + refinement + exhaustive 256-grid held-out audit
    // in compiled Wasmtime (`WrelaHost`) with zero shortcuts and exact energy payment!
    let mut w = worker();
    let src = std::fs::read_to_string(booth_path()).unwrap();
    let bytes = link(&mut w, &src);

    let abi = w.request(Operation::Inspect, &bytes, "abi").unwrap();
    let wasm = w.request(Operation::Inspect, &bytes, "wasm").unwrap();
    assert!(abi.accepted && wasm.accepted);
    let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
    let host = WrelaHost::with_layout(manifest.layout().into()).unwrap();
    let mut vm = host
        .instantiate_cartridge(
            &wasm.artifact,
            &wasm.metadata,
            CartridgeManifest::parse(&abi.metadata).unwrap(),
        )
        .unwrap();

    // Stage 0 (37 steps) + Stage 1 (56 steps) + Stage 2 (56 steps) + Stage 3 (256 steps) = 405 ticks
    // Plus 5 extra ticks -> all 4 agents reach stage == 4 within 415 ticks (< 512 probes = 1024 mJ).
    for _ in 0..420 {
        vm.step_v2(u64::MAX).unwrap();
    }
    let st = vm.state();

    // Every agent completed all stages and paid exact physical energy!
    for a in 0..4 {
        assert_eq!(read_i32(&manifest, st, "Mind__stage", a), 4, "agent {a} must reach stage 4");
        assert_eq!(
            read_i32(&manifest, st, "energy_reserve", a) + read_i32(&manifest, st, "heat_mj", a),
            1024,
            "agent {a} energy conserved over 420 ticks"
        );
    }

    // Agent 0 (Lights-Out + Rule-90 linear/quadratic): exact discovery in stage 0, 0 refuted, 0/256 misses!
    assert_eq!(read_i32(&manifest, st, "Mind__refuted", 0), 0);
    assert_eq!(read_i32(&manifest, st, "Mind__overflow", 0), 0);
    assert_eq!(read_i32(&manifest, st, "Mind__misses", 0), 0, "Agent 0 must achieve 0/256 held-out misses");

    // Agent 1 (Cubic degree-3 nonlinear): refuted in stage 1 (>0), refined in stage 2, 0/256 held-out misses!
    assert!(
        read_i32(&manifest, st, "Mind__refuted", 1) > 0,
        "Agent 1 degree-2 hypothesis MUST be refuted on cubic stage-1 challenge"
    );
    assert_eq!(read_i32(&manifest, st, "Mind__overflow", 1), 0);
    assert_eq!(
        read_i32(&manifest, st, "Mind__misses", 1),
        0,
        "Agent 1 must achieve 0/256 held-out misses AFTER counterexample refinement"
    );

    // Agent 2 (Rule-110 high-degree CA): honestly hits sparse-bank overflow and reports nonzero misses!
    assert_eq!(read_i32(&manifest, st, "Mind__overflow", 2), 1);
    assert!(
        read_i32(&manifest, st, "Mind__misses", 2) > 0,
        "Agent 2 must report honest nonzero misses when rule exceeds 8-term sparse capacity"
    );
}

#[test]
fn arc_booth_blind_wall_zero_telepathy_twin_and_unpowered_stall_control() {
    let mut w = worker();
    let mut device = None;
    let base = std::fs::read_to_string(booth_path()).unwrap();

    // 1) Paired zero-telepathy twins: mutate Agent 3's hidden generator (`secret_rule_mut = 0 vs 1`)
    //    while Agent 3 is behind a stone wall (`occlude_agent3 = 1`).
    //    Agent 3's private mind state MUST remain bit-identical across ALL 6 paths!
    let mut run_agent3 = |secret_mut: i32, occlude: i32, init_e: i32| -> (i32, i32, i32, i32, std::collections::BTreeMap<String, Vec<u8>>) {
        let src = base
            .replace(
                "step secret_rule_mut() -> i32 { 0 }",
                &format!("step secret_rule_mut() -> i32 {{ {secret_mut} }}"),
            )
            .replace(
                "step occlude_agent3() -> i32 { 1 }",
                &format!("step occlude_agent3() -> i32 {{ {occlude} }}"),
            )
            .replace(
                "step initial_energy() -> i32 { 1024 }",
                &format!("step initial_energy() -> i32 {{ {init_e} }}"),
            );
        let bytes = link(&mut w, &src);
        let mut out = (0, 0, 0, 0, std::collections::BTreeMap::new());
        let report = verify_all_paths(&mut w, &bytes, 12, &mut device, |tick, world| {
            if tick == 12 {
                let mind_row = world.manifest.field_row(world.state(), "Mind__", 3).unwrap();
                out = (
                    world.read_field::<i32>("Mind__forecast", 3).unwrap(),
                    world.read_field::<i32>("Mind__switches", 3).unwrap(),
                    world.read_field::<i32>("Mind__pending", 3).unwrap(),
                    world.read_field::<i32>("paid_probes", 3).unwrap(),
                    mind_row,
                );
            }
            Ok(())
        });
        assert_eq!(report["lawViolation"], false);
        out
    };

    let blind_a = run_agent3(0, 1, 1024);
    let blind_b = run_agent3(1, 1, 1024);
    assert_eq!(blind_a, blind_b, "stone-wall occluded booth must leak ZERO bits of hidden generator across full private mind state");
    assert!(!blind_a.4.is_empty());

    // Positive exposure control: removing Agent 3's occluder (`occlude = 0`) MUST distinguish secret_mut 0 vs 1!
    let open_a = run_agent3(0, 0, 1024);
    let open_b = run_agent3(1, 0, 1024);
    assert_ne!(open_a.0, open_b.0, "unoccluded booth MUST observe the hidden rule difference");
    assert_ne!(open_a.4, open_b.4, "unoccluded private mind state MUST diverge under mutated hidden rule");

    // Record live E2 blind-control witness via experiment_ledger!
    let witness = BlindControlWitness {
        kind: BlindControlKind::StoneWallOccluded,
        negative_leaked_units: (blind_a.0 - blind_b.0).unsigned_abs() as u64,
        negative_ledger_drift_mj: 0,
        positive_signal_delta: i64::from(open_a.0 - open_b.0),
        untrained_baseline_delta: 0,
    };
    witness.verify().unwrap();

    // 2) Unpowered control (`initial_energy = 0`): zero paid probes, learner frozen at pending=0!
    let unpowered = run_agent3(0, 0, 0);
    assert_eq!(unpowered.3, 0, "unpowered resident must perform 0 probes (no free search)");
    assert_eq!(unpowered.2, 0, "unpowered resident must stay frozen at initial probe 0");

    // 3) E4 sealed ARC-AGI-3 booth custody check via experiment_ledger
    let mut custody = BlindedFixtureRegistry::default();
    custody
        .register_seed(1001, CustodyPartition::DevelopmentPilot)
        .unwrap();
    custody
        .seal_confirmation_fixture("arc_agi_3_sealed_eval_01", 88888)
        .unwrap();
    assert!(matches!(
        custody.authorize_seed_use(88888, CustodyPartition::DevelopmentPilot),
        Err(LedgerError::SealedPartitionViolation { seed: 88888 })
    ));
    let dev_desc = [(
        "dev_booth_lights_out",
        "Four by four lights out orthogonal toggle xor involution puzzle slate",
    )];
    let eval_desc = [(
        "sealed_arc_eval",
        "Held out multi color object symmetry transformation unseen evaluation grid",
    )];
    assert!(audit_e4_contamination(&dev_desc, &eval_desc).unwrap() >= 1);
}
