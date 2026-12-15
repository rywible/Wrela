//! Changing an address must not change the rate of a held column.
use std::path::Path;
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

const HELD: &str = include_str!("fixtures/regions/HeldAt.Wrela");

fn worker() -> OracleWorker {
    let bin = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    OracleClient::discover(Some(&bin))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

#[test]
fn selected_lane_uses_last_commit_including_an_untaken_branch() {
    let mut w = worker();
    let mut vm = World::load_checked(&mut w, HELD.as_bytes()).unwrap();
    for t in 0..12 {
        let cell = t % 5;
        let before = vm.read_field::<i32>("signal", cell).unwrap();
        assert_eq!(before, 7 + ((t as i32 + 3) / 4) * (8 + cell as i32));
        vm.cross_check(1).unwrap();
        assert_eq!(
            vm.read_field::<i32>("sampled", 0).unwrap(),
            before,
            "tick {t}"
        );
        let kept = if t < 5 { -1 } else { before };
        assert_eq!(vm.read_field::<i32>("kept", 0).unwrap(), kept, "tick {t}");
    }
}

#[test]
fn held_gather_preserves_clock_scope_and_index_errors() {
    let mut w = worker();
    for (from, to, code) in [
        (
            "held_at(for j: Cell => hold(signal[j]),cell)",
            "signal[cell]",
            "E3006",
        ),
        (
            "held_at(for j: Cell => hold(signal[j]),cell)",
            "held_at(for j: Cell => 1,cell)",
            "E3006",
        ),
        ("hold(signal[j]),cell)", "hold(signal[j]),r)", "E3001"),
        (
            "dynamics listen @reader",
            "field senses[Reader] : idx<Cell> = 0 @sensorium;
             dynamics spy @reader blanket(r) (locality: 0, rewind: none) {
               for r: Reader {
                 let leak = held_at(for j: Cell => hold(signal[j]),senses[r]);
               }
             }
             dynamics listen @reader",
            "E3005",
        ),
    ] {
        assert!(HELD.contains(from));
        let src = HELD.replace(from, to);
        let r = w.request(Operation::Check, src.as_bytes(), "").unwrap();
        assert!(!r.accepted, "{to} was accepted");
        assert_eq!(r.metadata["code"], code, "{to} {}", r.metadata);
    }
}

#[test]
fn a_changed_byte_invalidates_law_answers_even_between_samples() {
    let mut w = worker();
    let src = HELD.replace(
        "dynamics emit_signal",
        "step fits(x:i32)->bool { x>=0 && x<64 }
         law bounded @source {
           reduce(+,0,for i: Cell => if !fits(signal[i]) { 1 } else { 0 })==0;
         }
         dynamics emit_signal",
    );
    let mut vm = World::load(&mut w, src.as_bytes()).unwrap();
    vm.check_par(1).unwrap();
    assert_eq!(vm.observations()["laws"]["bounded"], true);
    let info: serde_json::Value = serde_json::from_slice(vm.manifest.canonical()).unwrap();
    let column = info["columns"]
        .as_array()
        .unwrap()
        .iter()
        .find(|col| col["name"] == "field.signal")
        .unwrap();
    // Mutate only the last byte of the last lane. The clock and
    // all sibling columns remain untouched.
    let off = column["off"].as_u64().unwrap() as usize + 5 * 4 - 1;
    let mut payload = 1u32.to_le_bytes().to_vec();
    payload.extend_from_slice(vm.state());
    payload.extend_from_slice(vm.input());
    payload.extend_from_slice(vm.output());
    drop(vm);
    for value in [0, 0x80, 0x80, 0, 1, 0] {
        payload[4 + off] = value;
        let check = w
            .request_bytes(Operation::CheckParV2, src.as_bytes(), &payload)
            .unwrap();
        assert!(check.accepted, "{}", check.metadata);
        assert_eq!(check.metadata["laws"]["bounded"], value == 0);
        assert_eq!(check.metadata["lawMonitor"]["bounded"]["samples"], 0);
    }
}
