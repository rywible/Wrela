//! The test delivers raw inputs to the primary cartridge. All movement,
//! contact, focus and survey sampling run in compiled Wrela.
use std::{fs, path::Path};
use wrela_host::{WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient},
    world::World,
};

type Keys = [i32; 5];
const REST: Keys = [0; 5];
const RIGHT: Keys = [4096, 0, 0, 0, 0];
const LEFT: Keys = [-4096, 0, 0, 0, 0];
const AHEAD: Keys = [0, 4096, 0, 0, 0];
const BACK: Keys = [0, -4096, 0, 0, 0];
const INTERACT: Keys = [0, 0, 0, 0, 4];
const SIT: Keys = [0, 0, 0, 0, 2];
const SWITCH: Keys = [0, 0, 0, 0, 8];

struct Walk(WrelaInstance);
impl Walk {
    fn value(&self, k: &str) -> i32 {
        self.0.read_field(k, 0).unwrap()
    }
    fn grid(&self, name: &str) -> [i32; 64] {
        std::array::from_fn(|i| self.0.read_field(name, i).unwrap())
    }
    // Rebuild from all 64 senders independently, using coordinate
    // distances rather than the cartridge's XOR neighbor lookup.
    fn check_transport(&self) {
        let coords = |i: usize| [0, 1, 2].map(|d| ((i >> d) & 1) + (((i >> d) & 8) >> 2));
        for name in ["grove", "hall", "study"] {
            let packets = self.grid(&format!("{name}_packet"));
            let light = self.grid(&format!("{name}_light"));
            for (receiver, &received) in light.iter().enumerate() {
                let mut sum = [0; 3];
                for (sender, &packed) in packets.iter().enumerate() {
                    let distance: usize = coords(receiver)
                        .iter()
                        .zip(coords(sender))
                        .map(|(&a, b)| a.abs_diff(b))
                        .sum();
                    if distance == 1 {
                        for (band, value) in sum.iter_mut().enumerate() {
                            let power = (packed >> (band * 10)) & 1023;
                            assert!((0..=159).contains(&power));
                            *value += power;
                        }
                    }
                }
                assert_eq!(
                    received,
                    sum[0] + (sum[1] << 10) + (sum[2] << 20),
                    "accumulated flux at {name} {receiver}"
                );
            }
        }
    }
    fn pose(&self) -> [i32; 7] {
        ["x", "y", "z", "qx", "qy", "qz", "qw"].map(|n| self.value(&format!("View__{n}")))
    }
    fn go(&mut self, n: usize, keys: Keys) {
        for _ in 0..n {
            for (name, v) in ["strafe", "forward", "turn", "tilt", "buttons"]
                .into_iter()
                .zip(keys)
            {
                if v != 0 {
                    assert!(self.0.push_channel(name, &v.to_le_bytes()).unwrap());
                }
            }
            self.0.step_v2(1_000_000_000).unwrap();
        }
    }
}

#[test]
fn closed_open_obstructed_and_home_at_the_same_page() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("cartridges/bench_v2/browser_walk.Wrela");
    let mut worker = OracleClient::discover(Some(&root.join("spec/.lake/build/bin/wrela-oracle")))
        .unwrap()
        .spawn_worker()
        .unwrap();
    let program = worker.link_file(&path, &fs::read(&path).unwrap()).unwrap();
    assert!(program.accepted, "{}", program.metadata);
    let wasm = worker
        .request(Operation::Inspect, &program.artifact, "wasm")
        .unwrap();
    assert!(wasm.accepted, "{}", wasm.metadata);
    let initial = World::load_checked(&mut worker, &program.artifact).unwrap();
    let host = WrelaHost::with_layout(initial.manifest.layout().into()).unwrap();
    let visitor = || {
        let mut vm = host
            .instantiate_cartridge(
                &wasm.artifact,
                &wasm.metadata,
                wrela_host::CartridgeManifest::parse(
                    &serde_json::from_slice(initial.manifest.canonical()).unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
        vm.state_mut().copy_from_slice(initial.state());
        let mut world = Walk(vm);
        world.go(1, REST);
        world
    };
    // Same absolute time, three histories. In particular the energy
    // invariant alone must not accept a disconnected switch.
    let mut lamp = visitor();
    let mut unlit = visitor();
    lamp.go(1, SWITCH);
    lamp.go(11, REST);
    unlit.go(12, REST);
    assert_eq!(lamp.pose(), unlit.pose());
    assert_eq!(unlit.value("lamp_out"), 0);
    assert_eq!(unlit.value("lamp_charge"), 216_000_000);
    assert_eq!(lamp.value("lamp_charge"), 215_996_400);
    assert_eq!(lamp.value("lamp_light"), 90);
    assert_eq!(lamp.value("lamp_out"), 1080);
    assert_eq!(lamp.value("lamp_room"), 2);
    assert_eq!(lamp.value("lamp_core"), 2518);
    lamp.check_transport();
    unlit.check_transport();
    assert_eq!(lamp.grid("grove_light"), unlit.grid("grove_light"));
    assert_eq!(lamp.grid("hall_light"), unlit.grid("hall_light"));
    assert_ne!(lamp.grid("study_light"), unlit.grid("study_light"));
    lamp.go(1, SWITCH);
    lamp.go(16, REST);
    lamp.check_transport();
    assert_eq!(lamp.value("lamp_light"), 0);
    assert_eq!(lamp.value("lamp_charge"), 215_996_400);
    assert_eq!(lamp.value("lamp_out"), 1080);
    assert!(lamp.value("lamp_core") < 2518);
    assert_eq!(lamp.value("lamp_core") + lamp.value("lamp_room"), 2520);
    drop((lamp, unlit));

    let mut walk = visitor();
    let origin = walk.pose();
    let epoch = walk.value("Valley__epoch");
    walk.go(1, INTERACT);
    walk.go(11, REST);
    let reading = walk.pose();
    assert!(reading[1] < origin[1] && reading[2] > origin[2] && reading[3] > origin[3]);
    assert_eq!(walk.value("opening"), 0);
    walk.go(1, INTERACT);
    walk.go(11, REST);
    assert_eq!(walk.pose(), origin);

    walk.go(11, RIGHT);
    walk.go(2, REST);
    walk.go(32, AHEAD);
    walk.go(2, REST);
    let threshold = walk.pose();
    assert_eq!([threshold[0], threshold[2]], [449, 979]);
    walk.go(1, SIT);
    assert_eq!(walk.value("View__seated"), 0);
    walk.go(1, SWITCH);
    assert_eq!(walk.value("lamp_switch"), 0, "out-of-reach switch");
    assert_eq!(walk.value("lamp_charge"), 216_000_000);
    let mut shut = visitor();
    shut.0.state_mut().copy_from_slice(walk.0.state());
    shut.go(1, REST);
    shut.go(6, AHEAD);
    shut.go(5, REST);
    walk.go(1, INTERACT);
    walk.go(6, AHEAD);
    assert_eq!(walk.value("opening"), 224);
    assert_eq!(walk.pose(), threshold, "partially open sash still overlaps");
    walk.go(5, REST);
    assert_eq!(walk.value("opening"), 352);
    assert_eq!(walk.pose(), threshold);

    assert_eq!(walk.pose(), shut.pose());
    assert_eq!(shut.value("opening"), 0);
    walk.check_transport();
    shut.check_transport();
    assert_eq!(walk.grid("grove_light"), shut.grid("grove_light"));
    assert_ne!(walk.grid("hall_aperture"), shut.grid("hall_aperture"));
    assert_ne!(walk.grid("hall_light"), shut.grid("hall_light"));
    drop(shut);

    let mut obstructed = visitor();
    obstructed.0.state_mut().copy_from_slice(walk.0.state());
    obstructed.go(2, AHEAD);
    obstructed.go(2, REST);
    let between = obstructed.pose();
    assert_eq!(between[2], 1059);
    obstructed.go(1, INTERACT);
    obstructed.go(12, REST);
    assert_eq!(obstructed.value("latched_open"), 0);
    assert_eq!(
        obstructed.value("opening"),
        320,
        "door must stop on the next contact"
    );
    assert_eq!(obstructed.pose(), between);
    obstructed.go(3, AHEAD);
    obstructed.go(12, REST);
    assert_eq!(obstructed.value("opening"), 0);
    obstructed.go(10, BACK);
    obstructed.go(2, REST);
    assert_eq!(
        obstructed.pose()[2],
        1101,
        "closed door also blocks from outside"
    );

    walk.go(14, AHEAD);
    walk.go(2, REST);
    assert_eq!(walk.pose()[2], 1551);
    walk.go(14, BACK);
    walk.go(2, REST);
    walk.go(24, BACK);
    walk.go(2, REST);
    walk.go(11, LEFT);
    walk.go(2, REST);
    walk.go(1, [0, 0, 16384, -2445, 0]);
    assert_ne!(walk.pose(), origin);
    walk.go(1, SIT);
    walk.go(12, REST);
    assert_eq!(walk.value("View__seated"), 1);
    assert_eq!(walk.pose(), origin);
    assert_eq!(
        walk.value("opening"),
        352,
        "returning cannot roll the world back"
    );
    assert!(walk.value("Valley__epoch") > epoch);

    let mut wall = visitor();
    wall.go(12, LEFT);
    wall.go(2, REST);
    wall.go(30, AHEAD);
    wall.go(2, REST);
    let fixed = wall.pose();
    assert!(fixed[0] < -400 && fixed[2] >= 900 && fixed[2] < 1056);
    wall.go(10, [0, 4096, 0, 0, 1]);
    assert_eq!(fixed, wall.pose(), "sprinting against the fixed glass");
}

#[test]
fn reverse_walk_dynamic_occluder_and_rgb_parity_on_wasm_and_metal() {
    use std::process::Command;

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("cartridges/bench_v2/browser_walk.Wrela");
    let mut worker = OracleClient::discover(Some(&root.join("spec/.lake/build/bin/wrela-oracle")))
        .unwrap()
        .spawn_worker()
        .unwrap();
    let program = worker.link_file(&path, &fs::read(&path).unwrap()).unwrap();
    assert!(program.accepted, "{}", program.metadata);
    let wasm = worker
        .request(Operation::Inspect, &program.artifact, "wasm")
        .unwrap();
    assert!(wasm.accepted, "{}", wasm.metadata);
    let initial = World::load_checked(&mut worker, &program.artifact).unwrap();
    let host = WrelaHost::with_layout(initial.manifest.layout().into()).unwrap();
    let new_visitor = || {
        let mut vm = host
            .instantiate_cartridge(
                &wasm.artifact,
                &wasm.metadata,
                wrela_host::CartridgeManifest::parse(
                    &serde_json::from_slice(initial.manifest.canonical()).unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
        vm.state_mut().copy_from_slice(initial.state());
        let mut world = Walk(vm);
        world.go(1, REST);
        world
    };

    // Walk from the desk -> open sliding door -> terrace -> 180-degree reverse turn
    // looking back across the terrace and doorway toward the desk.
    let mut open_walk = new_visitor();
    open_walk.go(11, RIGHT);
    open_walk.go(2, REST);
    open_walk.go(32, AHEAD);
    open_walk.go(2, REST);
    open_walk.go(1, INTERACT); // open sliding door
    open_walk.go(11, REST);
    assert_eq!(open_walk.value("opening"), 352);
    open_walk.go(14, AHEAD); // step onto terrace
    open_walk.go(2, REST);
    open_walk.go(1, [0, 0, 32768, 0, 0]); // 180-degree reverse turn facing desk
    open_walk.go(4, REST); // let @med hall_light settle

    // Parallel branch at the EXACT same outdoor reverse pose, but close the sliding door
    // from outside (dynamic occluder intervention at identical pose & time).
    let mut closed_walk = new_visitor();
    closed_walk.0.state_mut().copy_from_slice(open_walk.0.state());
    // Step back closer to door handle to latch it shut, then return to exact same pose,
    // or close right from reach (z=1551 is within abs(z-1040)<=672 and abs(x-530)<=502!).
    closed_walk.go(1, INTERACT); // toggle door closed from terrace!
    closed_walk.go(16, REST);
    open_walk.go(17, REST); // match exact same world tick!

    assert_eq!(open_walk.pose(), closed_walk.pose(), "reverse pose must match");
    assert_eq!(open_walk.value("opening"), 352);
    assert_eq!(closed_walk.value("opening"), 0);
    open_walk.check_transport();
    closed_walk.check_transport();
    assert_ne!(
        open_walk.grid("hall_light"),
        closed_walk.grid("hall_light"),
        "closing sliding door must change DeltaFlux hall irradiance"
    );

    // Render BOTH reverse views (open vs closed door) and a north-ramp view through
    // compiled Wasm AND Apple M4 Metal via `wrela inspect --stage observe --verify wasm-metal`.
    let dir = std::env::temp_dir().join(format!("wrela-reverse-walk-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let cli = env!("CARGO_BIN_EXE_wrela");
    let oracle = root.join("spec/.lake/build/bin/wrela-oracle");

    let render = |label: &str, state: &[u8], pose: [i32; 7]| -> Vec<u8> {
        let snap = dir.join(format!("{label}.state"));
        let out = dir.join(format!("{label}.rgb"));
        fs::write(&snap, state).unwrap();
        let eye = format!(
            "{},{},{},{},{},{},{}",
            pose[0], pose[1], pose[2], pose[3], pose[4], pose[5], pose[6]
        );
        let run = Command::new(cli)
            .arg("inspect")
            .arg(&path)
            .args([
                "--oracle",
                oracle.to_str().unwrap(),
                "--stage",
                "observe",
                "--shape",
                "gallery",
                "--width",
                "64",
                "--height",
                "36",
                "--eye",
                &eye,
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
            "{label} failed: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        let meta: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
        assert_eq!(meta["deltaLsb"], 0, "{label}: {meta}");
        assert_eq!(meta["authoredFilm"], true, "{label}: {meta}");
        assert_eq!(meta["filmPlanChecked"], true, "{label}: {meta}");
        assert_eq!(meta["adapter"]["backend"], "Metal", "{label}: {meta}");
        assert_eq!(meta["wasmExecuted"], true, "{label}: {meta}");
        let rgb = fs::read(&out).unwrap();
        assert_eq!(rgb.len(), 64 * 36 * 3);
        // Zero unfinished magenta sentinel pixels rgb(255, 0, 64).
        let magenta = rgb
            .chunks_exact(3)
            .filter(|px| px[0] == 255 && px[1] == 0 && px[2] == 64)
            .count();
        assert_eq!(magenta, 0, "{label} had {magenta} unfinished traversal pixels");
        rgb
    };

    let open_rgb = render("reverse_open", open_walk.0.state(), open_walk.pose());
    let closed_rgb = render("reverse_closed", closed_walk.0.state(), closed_walk.pose());
    assert_ne!(
        open_rgb, closed_rgb,
        "dynamic sliding door occluder failed to change reverse-walk RGB pixels"
    );

    // Also render looking straight down the north ramp toward the waterline to verify
    // zero unfinished pixels and Wasm==Metal parity on the cleared ramp/decking view.
    let mut ramp_walk = new_visitor();
    ramp_walk.0.state_mut().copy_from_slice(open_walk.0.state());
    ramp_walk.go(1, [0, 0, 32768, 0, 0]); // turn back north toward ramp & river
    ramp_walk.go(6, AHEAD);
    ramp_walk.go(2, REST);
    let ramp_rgb = render("ramp_view", ramp_walk.0.state(), ramp_walk.pose());
    assert_ne!(ramp_rgb, open_rgb);

    fs::remove_dir_all(&dir).unwrap();
}
