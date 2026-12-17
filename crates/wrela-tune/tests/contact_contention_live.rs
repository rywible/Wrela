//! Runtime controls for the paid, site-local material allocator.
use std::path::Path;
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::{
        live::{Live, Plan},
        tape::Tape,
        World,
    },
};

const SOURCE: &str = include_str!("../../../cartridges/bench_v2/contact_contention.Wrela");
const PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../cartridges/bench_v2/contact_contention.Wrela"
);
const WIDTH: usize = 82;

fn hands(world: &World<'_>) -> [i32; 2] {
    std::array::from_fn(|i| world.read_field("hand", i).unwrap())
}

fn installed(world: &World<'_>) -> i64 {
    world.read_probe("installed_units").unwrap().as_i64().unwrap()
}

fn scanout(oracle: &mut OracleWorker, source: &[u8], committed: &[u8]) -> Vec<u8> {
    let mut payload = source.to_vec();
    payload.extend_from_slice(committed);
    let options = format!(
        "snapshot-v1\n{}\ncross_section\n{WIDTH}\n2\nreference",
        source.len()
    );
    let frame = oracle.request(Operation::Scanout, &payload, &options).unwrap();
    assert!(frame.accepted, "{}", frame.metadata);
    assert_eq!(frame.metadata["filmPlanChecked"], true);
    assert_eq!(frame.metadata["filmStateHash"], frame.metadata["stateHash"]);
    assert_eq!(frame.artifact.len(), WIDTH * 2 * 3);
    frame.artifact
}

fn sample(frame: &[u8], x: usize) -> &[u8] {
    &frame[3 * x..3 * x + 3]
}

#[test]
fn material_contest_preserves_physical_custody_through_restore_and_disassembly() {
    let mut oracle = OracleClient::discover(None).unwrap().spawn_worker().unwrap();
    let tape: Tape = serde_json::from_str(r#"{"version":1,"ticks":9,"events":[]}"#).unwrap();
    let mut bills = Vec::new();

    for gap in [0, 1] {
        let source = SOURCE.replace("step right_gap() -> i32 { 0 }",
            &format!("step right_gap() -> i32 {{ {gap} }}"));
        let linked = oracle.link_file(Path::new(PATH), source.as_bytes()).unwrap();
        assert!(linked.accepted, "{}", linked.metadata);
        let plan = Plan { linked: &linked.artifact, dependencies: source.as_bytes(), tape: &tape, detectors: &[] };
        let mut live = Live::start(&mut oracle, plan).unwrap();
        let empty = live.world().state().to_vec();
        for boundary in 1..=7 {
            let receipt = live.advance_receipted(|_, _| Ok(())).unwrap().unwrap();
            assert_eq!(receipt.boundary(), boundary);
            let world = live.world();
            match boundary {
                // Both are paid and local; only one wins the source.
                1 => {
                    assert_eq!(hands(world), [1, 0]);
                    assert_eq!(world.read_field::<i32>("stock", 0).unwrap(), 1);
                    assert_eq!(world.read_field::<i32>("paid", 0).unwrap(), 2);
                    assert_eq!(world.read_field::<i32>("paid", 1).unwrap(), 2);
                }
                2 => assert_eq!(hands(world), [1, 1]),
                // Two bodies compete for one mount. The losing paid release
                // retains custody and later places at a different mount.
                4 => {
                    assert_eq!(hands(world), [0, 1]);
                    assert_eq!(installed(world), 1);
                }
                6 => {
                    assert_eq!(hands(world), [0, 0]);
                    assert_eq!(installed(world), 2);
                    assert_eq!(world.read_probe("effect").unwrap(), 0);
                }
                _ => {}
            }
        }
        assert_eq!(live.world().read_probe("effect").unwrap(), 1 - gap);
        let full = live.world().state().to_vec();
        let mut archive = Vec::new();
        live.save(&mut archive).unwrap();
        drop(live);

        // Only the source-bound state at the accepted boundary is supplied
        // to the checked observer. Its result is RGB, not the state image.
        let initial_frame = scanout(&mut oracle, &linked.artifact, &empty);
        let installed_frame = scanout(&mut oracle, &linked.artifact, &full);
        assert_eq!(sample(&initial_frame, 32), &[0, 0, 0]);
        assert_eq!(sample(&installed_frame, 32), &[120, 80, 40]);
        assert_eq!(sample(&installed_frame, 49),
            if gap == 0 { &[120, 128, 40] } else { &[0, 0, 0] });

        let (mut restored, _) = Live::restore(&mut oracle, plan, 7, &[], &mut archive.as_slice()).unwrap();
        assert_eq!(restored.world().state(), full);
        for boundary in 8..=9 {
            let receipt = restored.advance_receipted(|_, _| Ok(())).unwrap().unwrap();
            assert_eq!(receipt.boundary(), boundary);
            // The first placement moved this site's priority to owner 1.
            // Idle ticks and archive replay must not restore index priority.
            assert_eq!(hands(restored.world()), [0, 1]);
            assert_eq!(installed(restored.world()), 1);
            // Another paid press after disassembly does not reach the load.
            assert_eq!(restored.world().read_probe("effect").unwrap(), 1 - gap);
        }
        let bill = (0..2).map(|a| 64 - restored.world().read_field::<i32>("available", a).unwrap()).sum::<i32>();
        bills.push(bill);
        let disassembled = restored.world().state().to_vec();
        drop(restored);
        let disassembled_frame = scanout(&mut oracle, &linked.artifact, &disassembled);
        assert_eq!(sample(&disassembled_frame, 32), &[0, 0, 0]);
        assert_ne!(sample(&disassembled_frame, 66), &[0, 0, 0]);
    }
    assert_eq!(bills[0], bills[1], "the disconnected arm did exactly the same paid work");
}

#[test]
fn last_unit_remote_and_unpaid_requests_cannot_duplicate_a_part() {
    let mut oracle = OracleClient::discover(None).unwrap().spawn_worker().unwrap();
    let tape: Tape = serde_json::from_str(r#"{"version":1,"ticks":2,"events":[]}"#).unwrap();
    let single = SOURCE.replace("at(0, 2) @world", "at(0, 1) @world")
        .replace("step supply() -> i32 { 2 }", "step supply() -> i32 { 1 }");
    let remote = single.replace("at(1, 0) @world", "at(1, 3) @world");
    let unpaid = single.replace("= 64 @world", "= 1 @world")
        .replace("step starting_energy() -> i32 { 128 }", "step starting_energy() -> i32 { 2 }");
    for (source, hold, payment) in [(&single, [1, 0], 2), (&remote, [1, 0], 2), (&unpaid, [0, 0], 0)] {
        let linked = oracle.link_file(Path::new(PATH), source.as_bytes()).unwrap();
        assert!(linked.accepted, "{}", linked.metadata);
        let plan = Plan { linked: &linked.artifact, dependencies: source.as_bytes(), tape: &tape, detectors: &[] };
        let mut live = Live::start(&mut oracle, plan).unwrap();
        for _ in 0..2 {
            assert!(live.advance_receipted(|_, _| Ok(())).unwrap().is_some());
            assert_eq!(hands(live.world()), hold);
            assert_eq!(live.world().read_field::<i32>("stock", 0).unwrap(), 1 - hold[0]);
            assert_eq!(live.world().read_field::<i32>("paid", 1).unwrap(), payment);
        }
    }

    // If a site forgets to debit stock, the real Live law gate must reject
    // the first move, keep the entering state, and issue no receipt.
    let invalid = SOURCE.replace("stock[p] + delta", "stock[p]");
    let linked = oracle.link_file(Path::new(PATH), invalid.as_bytes()).unwrap();
    let plan = Plan { linked: &linked.artifact, dependencies: invalid.as_bytes(), tape: &tape, detectors: &[] };
    let mut live = Live::start(&mut oracle, plan).unwrap();
    let entering = live.world().state().to_vec();
    assert!(live.advance_receipted(|_, _| Ok(())).unwrap().is_none());
    assert!(live.stop().unwrap().rejected);
    assert_eq!(live.tick(), 0);
    assert_eq!(live.world().state(), entering);
}

#[test]
fn higher_priority_remote_bid_cannot_shadow_a_paid_local_hand() {
    let mut oracle = OracleClient::discover(None).unwrap().spawn_worker().unwrap();
    let tape: Tape = serde_json::from_str(r#"{"version":1,"ticks":1,"events":[]}"#).unwrap();
    // Reverse the remote control: the default tie-break favors body 0.
    // Reject a remote first bidder before arbitration, not after selection.
    let initial = "field pose[Agent] : i32 = at(1, 0) @world;";
    for (pose, expected_pose, won, lead) in [
        ("at(0, 3)", [3, 0], [0, 1], 2),
        ("3", [3, 3], [0, 0], 0),
    ] {
        let source = SOURCE.replace(initial, &format!("field pose[Agent] : i32 = {pose} @world;"));
        assert_ne!(SOURCE, source);
        let linked = oracle.link_file(Path::new(PATH), source.as_bytes()).unwrap();
        assert!(linked.accepted, "{}", linked.metadata);
        let plan = Plan { linked: &linked.artifact, dependencies: source.as_bytes(), tape: &tape, detectors: &[] };
        let mut live = Live::start(&mut oracle, plan).unwrap();
        let receipt = live.advance_receipted(|_, _| Ok(())).unwrap().unwrap();
        assert_eq!(receipt.boundary(), 1);
        let world = live.world();
        for (a, x) in expected_pose.into_iter().enumerate() {
            assert_eq!(world.read_field::<i32>("pose", a).unwrap(), x);
            assert_eq!(world.read_field::<i32>("paid", a).unwrap(), 2);
        }
        assert_eq!(world.read_field::<i32>("lead", 0).unwrap(), lead);
        assert_eq!(hands(world), won);
        assert_eq!(world.read_field::<i32>("stock", 0).unwrap(), 2 - won[1]);
    }
}


#[test]
fn the_same_paid_material_can_release_and_reblock_a_shared_flow() {
    let mut oracle = OracleClient::discover(None).unwrap().spawn_worker().unwrap();
    let tape: Tape = serde_json::from_str(r#"{"version":1,"ticks":16,"events":[]}"#).unwrap();
    let mut measurements = Vec::new();

    for (gap, remount) in [(0, 5), (0, 1), (1, 5)] {
        let source = SOURCE
            .replace("step right_gap() -> i32 { 0 }", &format!("step right_gap() -> i32 {{ {gap} }}"))
            .replace("step remount_direction() -> i32 { 5 }", &format!("step remount_direction() -> i32 {{ {remount} }}"));
        let linked = oracle.link_file(Path::new(PATH), source.as_bytes()).unwrap();
        assert!(linked.accepted, "{}", linked.metadata);
        let isolation = oracle.request(Operation::Inspect, &linked.artifact, "isolation").unwrap();
        assert!(isolation.accepted, "{}", isolation.metadata);
        assert_eq!(isolation.metadata["privateHistory"], true);
        assert_eq!(isolation.metadata["actuatorEgress"]["fields"], serde_json::json!(["motor"]));
        let plan = Plan { linked: &linked.artifact, dependencies: source.as_bytes(), tape: &tape, detectors: &[] };
        let mut live = Live::start(&mut oracle, plan).unwrap();
        let mut arrivals = Vec::new();
        let mut tariffs = Vec::new();
        let mut previous_downstream = 0;
        for boundary in 1..=16 {
            assert_eq!(live.advance_receipted(|_, _| Ok(())).unwrap().unwrap().boundary(), boundary);
            let world = live.world();
            let read = |field, p| world.read_field::<i32>(field, p).unwrap();
            let bill = [read("paid", 0), read("paid", 1)];
            tariffs.push(bill);
            let total = (0..4).map(|p| read("water_supply", p) + read("water_at", p)).sum::<i32>();
            assert_eq!(total, 440);
            let downstream = read("water_at", 2);
            let arrival = downstream - previous_downstream;
            assert_eq!(arrival, read("staged_discharge", 1));
            arrivals.push(arrival);
            previous_downstream = downstream;
            match boundary {
                4 => {
                    // Both settled releases paid after their actual approach.
                    // One socket cannot take two inventory units.
                    assert_eq!(bill, [2, 2]);
                    assert_eq!(hands(world), [0, 1]);
                    assert_eq!(read("stock", 1), 1);
                    assert_eq!(read("lead", 1), 1);
                }
                6 | 7 => assert_eq!([read("stock", 1), read("stock", 2)], [1, 1]),
                8 => {
                    assert_eq!(hands(world), [0, 1]);
                    assert_eq!(read("stock", 1), 0, "paid removal did not release the seat");
                    assert_eq!(read("stock", 2), 1);
                    assert_eq!(bill, [2, 2]);
                }
                12 => {
                    assert_eq!(hands(world), [0, 0]);
                    assert_eq!(read("stock", 2), 1);
                    assert_eq!(read("stock", if remount == 5 { 1 } else { 3 }), 1);
                    assert_eq!(read("stock", if remount == 5 { 3 } else { 1 }), 0);
                    assert_eq!(bill, [1, 2]);
                }
                16 => assert_eq!(read("water_supply", 1), 0, "still drawing from a hidden supply"),
                _ => {}
            }
            if boundary == 7 {
                let before = world.state().to_vec();
                let mut archive = Vec::new();
                live.save(&mut archive).unwrap();
                drop(live);
                live = Live::restore(&mut oracle, plan, 7, &[], &mut archive.as_slice()).unwrap().0;
                assert_eq!(live.world().state(), before);
            }
        }
        measurements.push((arrivals, tariffs, previous_downstream));
    }

    let (match_seat, match_bill, match_total) = &measurements[0];
    let (sham_remount, sham_bill, sham_total) = &measurements[1];
    let (gapped, gapped_bill, gapped_total) = &measurements[2];
    assert_eq!(match_bill, sham_bill);
    assert_eq!(match_bill, gapped_bill);
    assert_eq!(&match_seat[..5], &gapped[..5], "water changed without stock contact");
    assert_eq!((match_seat[5], gapped[5]), (12, 24), "geometry must discriminate equal material");
    assert_eq!(&match_seat[..11], &sham_remount[..11], "B/C fork leaked before remount");
    assert_eq!(match_seat[7], 35, "removal did not restore flow at the live upstream head");
    assert_eq!((match_seat[11], sham_remount[11], gapped[11]), (12, 25, 24));
    assert!(match_seat[8..11].iter().all(|&accepted| accepted > 0));
    assert_eq!((*match_total, *sham_total, *gapped_total), (377, 415, 415));
}
