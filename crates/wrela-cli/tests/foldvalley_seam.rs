//! Exact differential in the real FoldValleyLiving cartridge. The only
//! test-only alternative is the previous direct reach-2-to-3 store under
//! the same ABI. Compare full frames, not just selected water counters.
use std::path::Path;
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

fn step(vm: &mut WrelaInstance, action: i32) {
    for (channel, value) in [
        ("valley_cfg", 0),
        ("shared_payload", 0),
        ("agent_cmd0", action),
        ("agent_cmd1", 0),
        ("agent_cmd2", 0),
    ] {
        assert!(vm.push_channel(channel, &value.to_le_bytes()).unwrap());
    }
    vm.step_v2(200_000_000).unwrap();
}

#[test]
fn watershed_seam_matches_direct_under_paid_breach_and_held_berm() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/showcase/FoldValleyLiving.Wrela");
    let src = std::fs::read_to_string(&path).unwrap();
    let direct = transfer_reference(&src);
    let mut worker = OracleClient::discover(None).unwrap().spawn_worker().unwrap();
    let mut seam = spawn(&mut worker, &path, &src);
    let mut reference = spawn(&mut worker, &path, &direct);
    let initial = (seam.state().to_vec(), seam.input().to_vec(), seam.output().to_vec());

    for breach in [false, true] {
        for vm in [&mut seam, &mut reference] {
            vm.state_mut().copy_from_slice(&initial.0);
            vm.input_mut().copy_from_slice(&initial.1);
            vm.output_mut().copy_from_slice(&initial.2);
        }
        let mut first = None;
        let mut moved = 0;
        for t in 0..24 {
            // Agent 0 starts (1,3), walks to (2,3), then may pay to
            // breach the actual berm. No direct patch to water or mind.
            let action = match t {
                0 => 2,
                1 if breach => 5,
                _ => 0,
            };
            step(&mut seam, action);
            step(&mut reference, action);
            assert_eq!(seam.state(), reference.state(), "state, breach={breach} tick={t}");
            assert_eq!(seam.input(), reference.input(), "input tick={t}");
            assert_eq!(seam.output(), reference.output(), "output tick={t}");
            let f = |name| seam.read_field::<i32>(name, 0).unwrap();
            assert_eq!(f("reach_seam_flight_v1"), 0, "nonempty committed escrow");
            let accepted = f("reach_seam_released_v1");
            assert_eq!(accepted, f("pending_q23"), "offer not exactly admitted");
            assert_eq!(accepted, seam.read_field::<i32>("cell_inflow", 29).unwrap());
            assert_eq!(accepted, seam.read_field::<i32>("cell_outflow", 28).unwrap());
            assert_eq!(
                f("reach_water_0") + f("reach_water_1") + f("reach_water_2")
                    + f("reach_water_3") + f("reach_water_4")
                    + f("basin_vapour") + f("basin_pore"), 320,
            );
            if accepted > 0 {
                first.get_or_insert(t);
                moved += accepted;
            }
        }
        assert_eq!(first, breach.then_some(3));
        assert_eq!(moved > 0, breach);
    }
}
