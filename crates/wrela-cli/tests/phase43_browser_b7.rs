//! Phase 43 Northlight Photographic Cinema Film (`CinemaFilm`) + B1–B7 Browser/Native Parity Suite.
//! Exercises:
//!   1. B1–B7 Northlight (`browser_walk.Wrela`) round-trip parity: desk -> stand ->
//!      closed-pane physical block -> open door -> terrace -> 180-deg reverse turn ->
//!      simulated focus/blur pause -> return & re-seat at desk without rolling back
//!      world time or door state, with bit-exact Wasm == Metal RGB parity (`deltaLsb == 0`).
//!   2. Mature `liveStartTick = 5056` Fold Valley ecosystem + causal desk-lamp lighting
//!      intervention (`lamp_light == 0` vs `> 0`) through 8-band spectral `CinemaFilm`
//!      + adaptive edge-aware 2-tap RGSS with bit-exact Wasm == Metal parity (`deltaLsb == 0`, 0 magenta pixels).
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use wrela_host::{WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

const REST: [i32; 5] = [0, 0, 0, 0, 0];
const AHEAD: [i32; 5] = [0, 4096, 0, 0, 0];
const BACK: [i32; 5] = [0, -4096, 0, 0, 0];
const RIGHT: [i32; 5] = [4096, 0, 0, 0, 0];
const LEFT: [i32; 5] = [-4096, 0, 0, 0, 0];
const INTERACT: [i32; 5] = [0, 0, 0, 0, 4];
const SIT: [i32; 5] = [0, 0, 0, 0, 2];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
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

fn load_wasm_vm(w: &mut OracleWorker, path: &Path, src: &[u8]) -> WrelaInstance {
    let linked = w.link_file(path, src).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let wasm = w.request(Operation::Inspect, &linked.artifact, "wasm").unwrap();
    assert!(wasm.accepted, "{}", wasm.metadata);
    let initial = World::load_checked(w, &linked.artifact).unwrap();
    let bytes = initial.state().to_vec();
    let mut vm = WrelaHost::with_layout(initial.manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, initial.manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(&bytes);
    vm
}

fn render_wasm_metal(
    cartridge: &Path,
    shape: &str,
    dir: &Path,
    label: &str,
    state: &[u8],
    eye: &str,
) -> (Vec<u8>, serde_json::Value) {
    let snap = dir.join(format!("{label}.state"));
    let out = dir.join(format!("{label}.rgb"));
    fs::write(&snap, state).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_wrela"))
        .arg("inspect")
        .arg(cartridge)
        .args([
            "--oracle",
            oracle_path().to_str().unwrap(),
            "--stage",
            "observe",
            "--shape",
            shape,
            "--width",
            "64",
            "--height",
            "36",
            "--eye",
            eye,
            "--snapshot",
            snap.to_str().unwrap(),
            "--verify",
            "wasm-metal",
            "--out",
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{label} scanout failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let meta: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(meta["deltaLsb"], 0, "{label}: {meta}");
    assert_eq!(meta["authoredFilm"], true, "{label}: {meta}");
    assert_eq!(meta["filmPlanChecked"], true, "{label}: {meta}");
    assert_eq!(meta["scanoutCert"], true, "{label}: {meta}");
    assert_eq!(meta["adapter"]["backend"], "Metal", "{label}: {meta}");
    assert_eq!(meta["wasmExecuted"], true, "{label}: {meta}");
    assert!(
        meta["sramBudget"].as_u64().unwrap() <= 16_384,
        "{label} exceeded 16 KiB SRAM: {meta}"
    );
    let rgb = fs::read(&out).unwrap();
    assert_eq!(rgb.len(), 64 * 36 * 3);
    let magenta = rgb
        .chunks_exact(3)
        .filter(|px| px[0] == 255 && px[1] == 0 && px[2] == 64)
        .count();
    assert_eq!(magenta, 0, "{label} had {magenta} unfinished magenta pixels");
    (rgb, meta)
}

#[test]
fn phase43_b1_b7_northlight_roundtrip_focus_blur_door_and_rgb_parity() {
    let mut w = worker();
    let path = root().join("cartridges/bench_v2/browser_walk.Wrela");
    let src = fs::read(&path).unwrap();
    let mut vm = load_wasm_vm(&mut w, &path, &src);

    let step = |vm: &mut WrelaInstance, n: usize, input: [i32; 5]| {
        const CH: [&str; 5] = ["strafe", "forward", "turn", "tilt", "buttons"];
        for _ in 0..n {
            for (name, val) in CH.iter().zip(input) {
                if val != 0 {
                    assert!(vm.push_channel(name, &val.to_le_bytes()).unwrap());
                }
            }
            vm.step_v2(100_000_000).unwrap();
        }
    };
    let pose = |vm: &WrelaInstance| -> [i32; 7] {
        [
            vm.read_field("View__x", 0).unwrap(),
            vm.read_field("View__y", 0).unwrap(),
            vm.read_field("View__z", 0).unwrap(),
            vm.read_field("View__qx", 0).unwrap(),
            vm.read_field("View__qy", 0).unwrap(),
            vm.read_field("View__qz", 0).unwrap(),
            vm.read_field("View__qw", 0).unwrap(),
        ]
    };

    // B1/B2: start seated at Northlight desk.
    step(&mut vm, 1, REST);
    let desk_pose = pose(&vm);
    let desk_state = vm.state().to_vec();
    let initial_epoch: i32 = vm.read_field("Valley__epoch", 0).unwrap();
    assert_eq!(vm.read_field::<i32>("View__seated", 0).unwrap(), 1);

    // B3: walk to closed sliding door and verify physical glass blocks passage.
    step(&mut vm, 11, RIGHT);
    step(&mut vm, 2, REST);
    step(&mut vm, 32, AHEAD);
    step(&mut vm, 2, REST);
    let before_closed_push = pose(&vm);
    assert_eq!(vm.read_field::<i32>("opening", 0).unwrap(), 0);
    step(&mut vm, 8, AHEAD);
    assert_eq!(
        pose(&vm)[2],
        before_closed_push[2],
        "B3 violation: walked through closed glass door pane"
    );

    // Open sliding door -> step onto terrace -> 180-deg reverse turn -> simulated blur/pause.
    step(&mut vm, 1, INTERACT);
    step(&mut vm, 11, REST);
    assert_eq!(vm.read_field::<i32>("opening", 0).unwrap(), 352);
    step(&mut vm, 14, AHEAD);
    step(&mut vm, 2, REST);
    step(&mut vm, 1, [0, 0, 32768, 0, 0]);
    step(&mut vm, 4, REST);
    let terrace_pose = pose(&vm);
    // Simulated window blur / zero-input hold: pose MUST stay stationary across 6 idle ticks.
    step(&mut vm, 6, REST);
    assert_eq!(pose(&vm), terrace_pose, "blur/pause idle ticks drifted camera pose");
    let terrace_state = vm.state().to_vec();

    // B7 round-trip: undo 180-deg turn, walk inside through open doorway, return to desk & re-seat.
    step(&mut vm, 1, [0, 0, -32768, 0, 0]); // face north again
    step(&mut vm, 14, BACK);
    step(&mut vm, 2, REST);
    step(&mut vm, 24, BACK);
    step(&mut vm, 2, REST);
    step(&mut vm, 11, LEFT);
    step(&mut vm, 2, REST);
    step(&mut vm, 1, SIT);
    step(&mut vm, 12, REST);
    assert_eq!(vm.read_field::<i32>("View__seated", 0).unwrap(), 1);
    assert_eq!(pose(&vm), desk_pose, "B7 re-seat failed to restore exact desk pose");
    assert_eq!(
        vm.read_field::<i32>("opening", 0).unwrap(),
        352,
        "B7 round-trip rolled back open door state"
    );
    assert!(
        vm.read_field::<i32>("Valley__epoch", 0).unwrap() > initial_epoch,
        "B7 round-trip failed to advance physical Valley__epoch"
    );

    // Render BOTH desk view & terrace reverse view through Wasmtime + Apple M4 Metal (`deltaLsb == 0`).
    let dir = std::env::temp_dir().join(format!("wrela-b7-northlight-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let fmt_pose = |p: [i32; 7]| format!("{},{},{},{},{},{},{}", p[0], p[1], p[2], p[3], p[4], p[5], p[6]);
    let (rgb_desk, _) =
        render_wasm_metal(&path, "gallery", &dir, "desk", &desk_state, &fmt_pose(desk_pose));
    let (rgb_terrace, _) = render_wasm_metal(
        &path,
        "gallery",
        &dir,
        "terrace_rev",
        &terrace_state,
        &fmt_pose(terrace_pose),
    );
    assert_ne!(rgb_desk, rgb_terrace, "desk and terrace reverse views rendered identically");

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn northlight_mature_watershed_lamp_and_door_parity() {
    let mut w = worker();
    let path = root().join("cartridges/bench_v2/browser_walk.Wrela");
    let src = fs::read(&path).unwrap();
    let mut vm = load_wasm_vm(&mut w, &path, &src);

    let step = |vm: &mut WrelaInstance, n: usize, keys: [i32; 5]| {
        for _ in 0..n {
            for (name, val) in ["strafe", "forward", "turn", "tilt", "buttons"]
                .into_iter()
                .zip(keys)
            {
                if val != 0 {
                    assert!(vm.push_channel(name, &val.to_le_bytes()).unwrap());
                }
            }
            vm.step_v2(1_000_000_000).unwrap();
        }
    };

    // Advance to liveStartTick = 5056 so Fold Valley develops mature forest, river & flora.
    step(&mut vm, 5056, [0; 5]);
    let epoch: i32 = vm.read_field("Valley__epoch", 0).unwrap();
    assert!(epoch >= 78, "expected mature watershed epoch >= 78, got {epoch}");
    let lamp_off_state = vm.state().to_vec();

    // Switch warm desk lamp ON (buttons = 8) and settle 19 ticks.
    step(&mut vm, 1, [0, 0, 0, 0, 8]);
    step(&mut vm, 19, [0; 5]);
    let lamp_light: i32 = vm.read_field("lamp_light", 0).unwrap();
    assert!(lamp_light > 0, "expected lamp_light > 0 after switch press");
    let desk_state = vm.state().to_vec();

    // Walk to sliding door, open it (buttons = 4), step onto terrace and walk down north ramp to waterline.
    step(&mut vm, 11, [4096, 0, 0, 0, 0]);
    step(&mut vm, 2, [0; 5]);
    step(&mut vm, 32, [0, 4096, 0, 0, 0]);
    step(&mut vm, 2, [0; 5]);
    step(&mut vm, 1, [0, 0, 0, 0, 4]);
    step(&mut vm, 35, [0; 5]);
    assert_eq!(vm.read_field::<i32>("opening", 0).unwrap(), 352);
    let open_state = vm.state().to_vec();
    step(&mut vm, 52, [0, 4096, 0, 0, 0]);
    step(&mut vm, 4, [0; 5]);
    let wl_pose = [
        vm.read_field::<i32>("View__x", 0).unwrap(),
        vm.read_field::<i32>("View__y", 0).unwrap(),
        vm.read_field::<i32>("View__z", 0).unwrap(),
    ];

    if let Ok(dump_dir) = std::env::var("WRELA_DUMP_HERO_DIR") {
        let p = Path::new(&dump_dir);
        fs::create_dir_all(p).unwrap();
        fs::write(p.join("northlight_desk_t5076.state"), &desk_state).unwrap();
        fs::write(p.join("northlight_open_t5140.state"), &open_state).unwrap();
        fs::write(
            p.join("waterline_pos.txt"),
            format!("{},{},{}\n", wl_pose[0], wl_pose[1], wl_pose[2]),
        )
        .unwrap();
    }

    // Verify causal desk-lamp lighting intervention & bit-exact Wasm==Metal parity.
    let dir = std::env::temp_dir().join(format!("wrela-mature-nl-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let desk_eye = "0,308,-40,145,0,0,1014";
    let (rgb_off, _) =
        render_wasm_metal(&path, "gallery", &dir, "lamp_off", &lamp_off_state, desk_eye);
    let (rgb_on, _) =
        render_wasm_metal(&path, "gallery", &dir, "lamp_on", &desk_state, desk_eye);
    assert_ne!(rgb_off, rgb_on, "toggling desk lamp failed to change mature desk film");
    fs::remove_dir_all(&dir).unwrap();
}
