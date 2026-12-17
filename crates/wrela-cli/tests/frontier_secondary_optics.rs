//! Rebuild and run the real BrowserWalk cartridge; no stored snapshot,
//! image reference, alternate scene, or test-generated pixel program.
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};
use wrela_host::WrelaHost;
use wrela_tune::{
    oracle::{Operation, OracleClient},
    world::World,
};

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// Explicit run (prebuilt wrela-oracle and Lean imports, no hardware needed):
// cargo test -p wrela-cli --test frontier_secondary_optics -- --ignored --nocapture
#[test]
#[ignore = "regenerates a mature BrowserWalk commit then checks its whole linked Wrela in Lean"]
fn secondary_bed_and_woody_stock_share_the_actual_watershed() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("cartridges/bench_v2/browser_walk.Wrela");
    let mut worker = OracleClient::discover(None)
        .unwrap()
        .spawn_worker()
        .unwrap();
    let program = worker.link_file(&path, &fs::read(&path).unwrap()).unwrap();
    assert!(program.accepted, "{}", program.metadata);
    let artifact = worker
        .request(Operation::Inspect, &program.artifact, "wasm")
        .unwrap();
    assert!(artifact.accepted, "{}", artifact.metadata);
    let boot = World::load_checked(&mut worker, &program.artifact).unwrap();
    let state = boot.state().to_vec();
    let host = WrelaHost::with_layout(boot.manifest.layout().into()).unwrap();
    let mut vm = host
        .instantiate_cartridge(&artifact.artifact, &artifact.metadata, boot.manifest)
        .unwrap();
    drop(worker);
    vm.state_mut().copy_from_slice(&state);
    // No input injection at any time. The terrain/ecology activation
    // supplies the real saturated bare cell and the neighboring living tree.
    for _ in 0..5164 {
        vm.step_v2(1_000_000_000).unwrap();
    }
    assert_eq!(
        u32::from_le_bytes(vm.state()[..4].try_into().unwrap()),
        5164
    );

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let reserved =
        std::env::temp_dir().join(format!("wrela-secondary-{}-{nonce}", std::process::id()));
    fs::create_dir(&reserved).unwrap();
    let dir = Scratch(reserved);
    let source = dir.0.join("linked.Wrela");
    let state = dir.0.join("committed.state");
    fs::write(&source, &program.artifact).unwrap();
    fs::write(&state, vm.state()).unwrap();
    drop(vm);
    drop(host);
    let result = Command::new("lake")
        .current_dir(root.join("spec"))
        .args([
            "env",
            "lean",
            "-j1",
            "--run",
            "WrelaExteriorSecondarySmoke.lean",
        ])
        .arg(source)
        .arg(state)
        .output()
        .expect("run the focused checked Wrela ray assertions");
    assert!(
        result.status.success(),
        "Lean secondary ray regression {}: {}\n{}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    eprint!("{}", String::from_utf8_lossy(&result.stdout));
}
