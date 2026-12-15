//! Focused DeltaFlux controls. Only the two compiled Wrela trajectories
//! compute transport. The test reads each committed packet and subtotal.
use std::path::Path;
use wrela_host::{WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

const LAB: &str = include_str!("../../../cartridges/bench_v2/phase42_flux.Wrela");
const DRIVE: [(i32, i32); 20] = [
    (4, 4),
    (5, 4),
    (0, 4),
    (1023, 4),
    (1023, 4),
    (1023, 4),
    (1023, 0),
    (1023, 1),
    (1023, 2),
    (1023, 3),
    (0, 3),
    (0, 4),
    (0, 4),
    (0, 4),
    (0, 4),
    (0, 4),
    (0, 4),
    (0, 4),
    (0, 4),
    (0, 4),
];

fn lab(worker: &mut OracleWorker, code: &str) -> WrelaInstance {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cartridges/bench_v2/phase42_flux.Wrela");
    let program = worker.link_file(&path, code.as_bytes()).unwrap();
    assert!(program.accepted, "{}", program.metadata);
    let wasm = worker
        .request(Operation::Inspect, &program.artifact, "wasm")
        .unwrap();
    assert!(wasm.accepted, "{}", wasm.metadata);
    let initial = World::load_checked(worker, &program.artifact).unwrap();
    let bytes = initial.state().to_vec();
    let mut vm = WrelaHost::with_layout(initial.manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, initial.manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(&bytes);
    vm
}

fn replay(mut vm: WrelaInstance) -> Option<(usize, usize, i32, i32)> {
    let mut peak = 0;
    let mut losses = 0;
    let mut gates = Vec::new();
    for (i, (lamp, shutter)) in DRIVE.into_iter().enumerate() {
        assert!(vm
            .push_channel("drive", &(lamp | (shutter << 10)).to_le_bytes())
            .unwrap());
        vm.step_v2(100_000_000).unwrap();
        let word = |key, n| vm.read_field::<i32>(key, n).unwrap();
        let mut row = Vec::new();
        for j in 0..64 {
            let a = word("lab_light", j);
            let b = word("complete", j);
            if a != b {
                return Some((i + 1, j, a, b));
            }
            let p = word("lab_packet", j);
            assert_eq!(p, word("full_packet", j));
            assert_eq!(word("gate", j), shutter);
            let changed = word("lab_change", j);
            losses += usize::from(changed < 0);
            assert!(a >= 0 && p >= 0 && a >> 30 == 0 && p >> 30 == 0);
            for shift in [0, 10, 20] {
                let component = (p >> shift) & 1023;
                assert!(component <= 159 && ((a >> shift) & 1023) <= 954);
                peak = peak.max(component);
            }
            row.push(a);
        }
        if i == 0 {
            assert!(row.iter().all(|v| *v == 0));
        }
        if i == 1 {
            assert_eq!(word("lab_packet", 0) & 1023, 1);
        }
        if (6..10).contains(&i) {
            gates.push(row);
        }
    }
    assert_eq!(peak, 159, "saturation must be live");
    assert!(
        losses > 0,
        "disappearing emission must retract old deposits"
    );
    for (i, frame) in gates.iter().enumerate() {
        assert!(
            !gates[..i].contains(frame),
            "moving shutter changed nothing"
        );
    }
    None
}

#[test]
fn moving_occluder_rounding_clipping_and_darkness() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut w = OracleClient::discover(Some(&root.join("spec/.lake/build/bin/wrela-oracle")))
        .unwrap()
        .spawn_worker()
        .unwrap();
    assert_eq!(replay(lab(&mut w, LAB)), None);
    // Each mutation is confined to the incremental path. An error,
    // timeout or mismatch at a different step does not count.
    for (name, alternative, at) in [
        (
            "round first",
            "Flux__face(amount - prev level[cell],255)+(((emitted>>10)-(lab_packet[cell]>>10))<<10)",
            2,
        ),
        (
            "clip early",
            "(if (emitted&1023)==159 { emitted-1 } else { emitted })-lab_packet[cell]",
            5,
        ),
        (
            "ignore shutter",
            "if amount==0 && (prev gate[cell])!=shutter { 0 } else { emitted-lab_packet[cell] }",
            7,
        ),
    ] {
        let mutant = LAB.replace("emitted-lab_packet[cell]", alternative);
        assert_ne!(LAB, mutant);
        let (step, site, a, b) = replay(lab(&mut w, &mutant)).expect("undetected change");
        assert_eq!(step, at, "{name} at {site} reports {a} vs {b}");
        if step == 2 {
            assert_eq!((a & 1023, b & 1023), (0, 3));
        }
    }
}
