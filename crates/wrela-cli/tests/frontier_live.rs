//! Faults injected at the commit and restore boundaries.
use std::path::Path;
use wrela_tune::oracle::{OracleClient, OracleWorker};
use wrela_tune::world::{
    live::{Detector, Live, Plan},
    tape::Tape,
    World,
};

const PACKET: &[u8] = include_bytes!("../../../cartridges/examples/Packet.Wrela");
const RELAY: &[u8] = include_bytes!("fixtures/regions/Relay.Wrela");

fn worker() -> OracleWorker {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    OracleClient::discover(Some(&path))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn frame(w: &World<'_>) -> Vec<u8> {
    [w.state(), w.input(), w.output()].concat()
}

fn tape(events: &str) -> Tape {
    serde_json::from_str(&format!(r#"{{"version":1,"ticks":6,"events":[{events}]}}"#)).unwrap()
}

#[test]
fn failed_batch_or_replica_commits_no_prefix() {
    let mut worker = worker();
    let valid = r#"{"channel":"incoming","at":0,"bytes":[1,2,3,4]}"#;
    let invalid = r#"{"channel":"incoming","at":0,"bytes":[1,2,3]}"#;
    for (events, device) in [
        (format!("{valid},{invalid}"), false),
        ([valid; 5].join(","), false),
        (valid.to_owned(), true),
    ] {
        let input = tape(&events);
        let p = Plan {
            linked: RELAY,
            dependencies: b"",
            tape: &input,
            detectors: &[],
        };
        let mut live = Live::start(&mut worker, p).unwrap();
        let before = frame(live.world());
        let initial = live.world().observations().clone();
        let mut called = false;
        let error = live
            .advance_one(|_, candidate| {
                assert_ne!(frame(candidate), before);
                called = true;
                Err("unverified replica".into())
            })
            .unwrap_err();
        assert_eq!(called, device, "{error}");
        assert_eq!(live.tick(), 0);
        assert_eq!(frame(live.world()), before);
        assert_eq!(live.world().observations(), &initial);
        assert!(live.stop().is_none());
    }
}

#[test]
fn stopped_attempt_restores_without_committing_or_resuming() {
    let mut worker = worker();
    let source = String::from_utf8(PACKET.to_vec())
        .unwrap()
        .replace("<= 10", "<= 6");
    let tape = tape("");
    let d = [Detector {
        probe: "sent".into(),
        min: 8,
        run: 1,
    }];
    let plan = Plan {
        linked: source.as_bytes(),
        dependencies: b"",
        tape: &tape,
        detectors: &d,
    };
    let mut live = Live::start(&mut worker, plan).unwrap();
    let initial = frame(live.world());
    live.advance_one(|_, w| {
        assert_eq!(w.read_probe("sent")?, 8);
        Ok(())
    })
    .unwrap();
    assert_eq!(live.attempts(), 1);
    assert_eq!(live.tick(), 0);
    assert_eq!(frame(live.world()), initial);
    let mut frozen = Vec::new();
    live.save(&mut frozen).unwrap();
    drop(live);
    assert!(Live::restore(&mut worker, plan, 0, &[], &mut &frozen[..]).is_err());
    let (mut resumed, _) = Live::restore(&mut worker, plan, 1, &[], &mut &frozen[..]).unwrap();
    let stop = resumed.stop().unwrap();
    assert_eq!(stop.reasons, ["law/bounded", "probe/sent"]);
    assert!(stop.rejected && resumed.acknowledge(1).is_err());
    assert!(resumed
        .advance_one(|_, _| panic!("resumed failed invariant"))
        .is_err());
    assert_eq!(frame(resumed.world()), initial);
}

#[test]
fn restored_crossing_requires_exact_control_and_history() {
    let mut worker = worker();
    let tape = tape("");
    let d = [Detector {
        probe: "sent".into(),
        min: 8,
        run: 1,
    }];
    let plan = Plan {
        linked: PACKET,
        dependencies: b"root",
        tape: &tape,
        detectors: &d,
    };
    let mut live = Live::start(&mut worker, plan).unwrap();
    let mut frozen = Vec::new();
    live.advance_one(|_, _| Ok(())).unwrap();
    assert_eq!(live.tick(), 1);
    assert!(live.advance_one(|_, _| unreachable!()).is_err());
    assert!(live.acknowledge(2).is_err());
    live.acknowledge(1).unwrap();
    assert!(live.acknowledge(1).is_err());
    live.advance_one(|_, _| Ok(())).unwrap();
    live.save(&mut frozen).unwrap();
    drop(live);
    for acks in [&[][..], &[0], &[2], &[1, 1], &[1, 9]] {
        assert!(Live::restore(&mut worker, plan, 2, acks, &mut &frozen[..]).is_err());
    }
    let mut altered = frozen.clone();
    *altered.last_mut().unwrap() ^= 1;
    let wrong = Plan {
        dependencies: b"Root",
        ..plan
    };
    assert!(Live::restore(&mut worker, wrong, 2, &[1], &mut &frozen[..]).is_err());
    for bytes in [&altered[..], &frozen[1..], &frozen[..frozen.len() - 1]] {
        assert!(Live::restore(&mut worker, plan, 2, &[1], &mut &bytes[..]).is_err());
    }
    let (mut restored, _) = Live::restore(&mut worker, plan, 2, &[1], &mut &frozen[..]).unwrap();
    assert!(restored.stop().is_none());
    restored.advance_one(|_, _| Ok(())).unwrap();
    assert_eq!(restored.stop().unwrap().event_id, 3);
    assert_eq!(restored.world().read_probe("sent").unwrap(), 8);
}

#[test]
fn stored_indices_cannot_cross_a_column_through_an_alias() {
    use wrela_tune::oracle::Operation;
    let direct = include_str!("fixtures/regions/Interval.Wrela");
    let local = direct.replace(
        "shear hits[i] += stock[target[i]];",
        "let address = target[i]; shear hits[i] += stock[address];",
    );
    assert_ne!(local, direct);
    let mut oracle = worker();
    for src in [local.as_bytes(), direct.as_bytes()] {
        let abi = oracle.request(Operation::Inspect, src, "abi").unwrap();
        assert!(abi.accepted, "{}", abi.metadata);
        let offset = |name: &str| {
            abi.metadata["columns"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["name"] == name)
                .unwrap()["off"]
                .as_u64()
                .unwrap() as usize
        };
        let (stock, target, hits) = (
            offset("field.stock"),
            offset("field.target"),
            offset("field.hits"),
        );
        let initial = oracle
            .request_bytes(Operation::RunV2, src, &0u32.to_le_bytes())
            .unwrap();
        assert!(initial.accepted);
        // The malicious imported address denotes the following column.
        // An unsigned word load there would double the accumulator.
        for idx in [((hits - stock) / 4) as u32, u32::MAX, 257, 256] {
            let mut memory = initial.artifact.clone();
            memory[target..target + 4].copy_from_slice(&idx.to_le_bytes());
            memory[hits..hits + 4].copy_from_slice(&11i32.to_le_bytes());
            let request = [&1u32.to_le_bytes()[..], &memory].concat();
            for operation in [Operation::RunV2, Operation::CrossCheckV2] {
                let r = oracle.request_bytes(operation, src, &request).unwrap();
                assert!(r.accepted, "{}", r.metadata);
                assert_eq!(
                    r.metadata["probes"]["seen"],
                    if idx == 256 { 12 } else { 11 },
                    "index {idx}"
                );
            }
        }
    }
}

#[test]
fn checked_initial_frame_matches_explicit_zero_step_replay() {
    let mut oracle = worker();
    let invalid = String::from_utf8(PACKET.to_vec())
        .unwrap()
        .replace("<= 10", "< 0");
    assert_ne!(invalid.as_bytes(), PACKET);
    let tape = tape("");
    let interval = include_bytes!("fixtures/regions/Interval.Wrela");
    for src in [PACKET, RELAY, &interval[..], invalid.as_bytes()] {
        let mut explicit = World::load(&mut oracle, src).unwrap();
        let before = frame(&explicit);
        let expected = explicit.cross_check(0).unwrap().clone();
        assert_eq!(before, frame(&explicit));
        drop(explicit);
        let direct = World::load_checked(&mut oracle, src).unwrap();
        assert_eq!(direct.observations(), &expected);
        assert_eq!(frame(&direct), before);
        drop(direct);
        let bad = src == invalid.as_bytes();
        assert_eq!(expected["ok"], !bad);
        let plan = Plan {
            linked: src,
            dependencies: b"",
            tape: &tape,
            detectors: &[],
        };
        let live = Live::start(&mut oracle, plan);
        if bad {
            assert_eq!(live.err().as_deref(), Some("invalid initial state"));
        } else {
            let live = live.unwrap();
            assert_eq!(live.world().observations(), &expected);
            assert_eq!(frame(live.world()), before);
        }
    }
}
