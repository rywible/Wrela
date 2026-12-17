//! Canonical Northlight runoff at the charged weir and on an unchanged
//! control. The old direct store is assembled only in this test. Replay a
//! fresh Wasmtime instance from a committed frame with pending input.
use std::path::Path;
use wrela_cli::dialogue_cmd::verify_northlight_conservation;
use wrela_host::{CartridgeManifest, ModuleCache, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

const LAUNCH: &str =
    "store reach_seam_flight_v1[b] = reach_seam_flight_v1[b] + fl23;";
const DIRECT: &str = "store reach_water_3[b] = reach_water_3[b] + fl23;";
const RELEASE: &str = concat!(
    "      let accepted = clamp(reach_seam_flight_v1[b], 0, reach_seam_flight_v1[b]);\n",
    "      store reach_seam_flight_v1[b] = reach_seam_flight_v1[b] - accepted;\n",
    "      store reach_water_3[b] = reach_water_3[b] + accepted;\n",
);

fn transfer_reference(src: &str) -> String {
    // If the audited source shape changes, don't accidentally compare the
    // same route to itself. Keep old operation order for the reference.
    assert_eq!(src.matches(LAUNCH).count(), 1);
    assert_eq!(src.matches(RELEASE).count(), 1);
    src.replace(LAUNCH, DIRECT).replace(RELEASE, "")
}

fn spawn(worker: &mut OracleWorker, path: &Path, src: &str) -> WrelaInstance {
    let linked = worker.link_file(path, src.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let abi = worker.request(Operation::Inspect, &linked.artifact, "abi").unwrap();
    assert!(abi.accepted, "{}", abi.metadata);
    let wasm = worker.request(Operation::Inspect, &linked.artifact, "wasm").unwrap();
    assert!(wasm.accepted, "{}", wasm.metadata);
    let checked = World::load_checked(worker, &linked.artifact).unwrap();
    let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
    let (mut vm, _) = ModuleCache::default()
        .instantiate(&wasm.artifact, &wasm.metadata, manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(checked.state());
    vm.input_mut().copy_from_slice(checked.input());
    vm.output_mut().copy_from_slice(checked.output());
    vm
}

fn queue(vm: &mut WrelaInstance, action: i32) {
    for (name, value) in [
        ("valley_cfg", 0),
        ("shared_payload", 0),
        ("agent_cmd0", action),
        ("agent_cmd1", 0),
        ("agent_cmd2", 0),
        ("chess_cmd", 0),
        ("library_cmd", 0),
    ] {
        assert!(vm.push_channel(name, &value.to_le_bytes()).unwrap(), "queue {name}");
    }
}

fn step(vm: &mut WrelaInstance) {
    vm.step_v2(200_000_000).unwrap();
}

fn assert_frame(a: &WrelaInstance, b: &WrelaInstance, tick: usize) {
    assert!(a.state() == b.state(), "state diverged at tick {tick}");
    assert!(a.input() == b.input(), "input diverged at tick {tick}");
    assert!(a.output() == b.output(), "output diverged at tick {tick}");
}

#[test]
fn northlight_runoff_seam_preserves_paid_weir_control_and_replay() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/showcase/NorthlightLiving.Wrela");
    let src = std::fs::read_to_string(&path).unwrap();
    let direct = transfer_reference(&src);
    let mut worker = OracleClient::discover(None).unwrap().spawn_worker().unwrap();
    let mut totals = Vec::new();

    for build in [false, true] {
        let mut vm = spawn(&mut worker, &path, &src);
        let mut reference = spawn(&mut worker, &path, &direct);
        let mut resumed = spawn(&mut worker, &path, &src);
        let mut moved = 0;
        const RESUME_TICK: usize = 12;
        for t in 0..24 {
            let action = match t {
                // Hearth (3,1) -> weir site (3,3), same movement in both arms.
                0 | 1 => 3,
                2 | 3 if build => 13,
                _ => 0,
            };
            queue(&mut vm, action);
            queue(&mut reference, action);
            if t == RESUME_TICK {
                // Move a genuine queued turn with the last committed
                // continuation into a new store. This is not the full
                // dialogue checkpoint manager or crash persistence test.
                resumed.state_mut().copy_from_slice(vm.state());
                resumed.input_mut().copy_from_slice(vm.input());
                resumed.output_mut().copy_from_slice(vm.output());
            } else if t > RESUME_TICK {
                queue(&mut resumed, action);
            }
            step(&mut vm);
            step(&mut reference);
            assert_frame(&vm, &reference, t);
            verify_northlight_conservation(&vm).unwrap();
            if t >= RESUME_TICK {
                step(&mut resumed);
                assert_frame(&vm, &resumed, t);
            }

            let field = |name| vm.read_field::<i32>(name, 0).unwrap();
            let basin_stocks = [
                "reach_water_0", "reach_water_1", "reach_water_2", "reach_water_3",
                "reach_water_4", "basin_vapour", "basin_pore",
            ].map(field);
            assert!(basin_stocks.iter().all(|&a| a >= 0));
            assert_eq!(basin_stocks.into_iter().sum::<i32>(), 320);
            let released = field("reach_seam_released_v1");
            assert!(released >= 0);
            assert_eq!(field("reach_seam_flight_v1"), 0);
            assert_eq!(released, vm.read_field::<i32>("cell_outflow", 28).unwrap());
            assert_eq!(released, vm.read_field::<i32>("cell_inflow", 29).unwrap());
            if t == 0 {
                assert_eq!(released, 24, "real initialized 48-unit donor releases half");
            }
            moved += released;
        }
        let stones = vm.read_field::<i32>("weir_stone", 1).unwrap();
        assert_eq!(stones, if build { 2 } else { 0 });
        assert!(moved > 0);
        totals.push((moved, vm.read_field::<i32>("reach_water_0", 0).unwrap()));
    }

    // A false proof over identical histories cannot pass: paid physical
    // restriction changes the flow across the monitored incident seam.
    assert!(totals[1].0 < totals[0].0, "{totals:?}");
    assert!(totals[1].1 > totals[0].1, "{totals:?}");
}

#[test]
fn northlight_rejects_a_mirrored_but_false_seam_receipt() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/showcase/NorthlightLiving.Wrela");
    let src = std::fs::read_to_string(&path).unwrap();
    let statement =
        "store reach_seam_released_v1[b] = reach_water_3[b] - reach_seam_released_v1[b];";
    assert_eq!(src.matches(statement).count(), 1);
    let broken = src.replace(statement, "store reach_seam_released_v1[b] = 0;");
    let mut worker = OracleClient::discover(None).unwrap().spawn_worker().unwrap();
    let mut vm = spawn(&mut worker, &path, &broken);
    queue(&mut vm, 0);
    step(&mut vm);
    // Not merely a water-total test: all projected cues agree with the
    // false readout, but the authoritative launch still moved 24 units.
    assert_eq!(vm.read_field::<i32>("pending_q23", 0).unwrap(), 24);
    assert_eq!(vm.read_field::<i32>("cell_inflow", 29).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("cell_outflow", 28).unwrap(), 0);
    let error = verify_northlight_conservation(&vm).unwrap_err();
    assert!(error.starts_with("river seam receipt disagrees"), "{error}");
}
