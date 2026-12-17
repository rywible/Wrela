//! A metered arithmetic-only fixture, not a production energy source.
use std::path::Path;
use wrela_host::{CartridgeManifest, WrelaHost};
use wrela_tune::{
    oracle::{Operation, OracleClient},
    world::World,
};

#[test]
fn solar_boundaries_and_budget_match_checked_and_real_wasmtime() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/bench_v2/solar_accounting.Wrela");
    let mut worker = OracleClient::discover(None).unwrap().spawn_worker().unwrap();
    let linked = worker.link_file(&path, &std::fs::read(&path).unwrap()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let abi = worker.request(Operation::Inspect, &linked.artifact, "abi").unwrap();
    let wasm = worker.request(Operation::Inspect, &linked.artifact, "wasm").unwrap();
    assert!(abi.accepted && wasm.accepted, "{} {}", abi.metadata, wasm.metadata);
    let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
    let host = WrelaHost::with_layout(manifest.layout().into()).unwrap();
    let mut vm = host.instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest).unwrap();
    let mut checked = World::load_checked(&mut worker, &linked.artifact).unwrap();
    vm.state_mut().copy_from_slice(checked.state());
    vm.input_mut().copy_from_slice(checked.input());
    vm.output_mut().copy_from_slice(checked.output());
    let evidence = checked.cross_check(1).unwrap();
    assert_eq!(evidence["scheduledParSteps"], 1);
    assert_eq!(evidence["lawViolation"], false);
    assert_eq!(checked.read_probe("phase_mismatches").unwrap(), 0);
    assert_eq!(checked.read_probe("budget_mismatches").unwrap(), 0);
    vm.step_v2(10_000_000).unwrap();
    assert!(vm.state() == checked.state() && vm.input() == checked.input()
        && vm.output() == checked.output(), "complete execution frame diverged");
}
