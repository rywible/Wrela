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
