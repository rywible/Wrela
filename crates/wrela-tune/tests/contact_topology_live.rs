//! Calibrates the real checked Live path, not a learned-control benchmark.
//! Construction stimulus in the qualification cartridge is authored and
//! has no authority in Northlight or any other live resident world.
use std::path::Path;
use wrela_tune::{
    oracle::{Operation, OracleClient},
    world::{
        live::{Live, Plan},
        tape::Tape,
    },
};

const SOURCE: &str = include_str!(
    "../../../cartridges/bench_v2/contact_topology_qualification.Wrela"
);

fn source_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../cartridges/bench_v2/contact_topology_qualification.Wrela"
    ))
}

fn tape(events: &str) -> Tape {
    serde_json::from_str(&format!(
        r#"{{"version":1,"ticks":12,"events":{events}}}"#
    ))
    .unwrap()
}

#[test]
fn paid_material_contact_and_same_step_receipts_use_checked_live() {
    let mut oracle = OracleClient::discover(None).unwrap().spawn_worker().unwrap();
    let tape_empty = tape("[]");
    let mut outcomes = Vec::new();
    for gap in [0, 1] {
        let source = SOURCE.replace("step right_gap() -> i32 { 0 }",
            &format!("step right_gap() -> i32 {{ {gap} }}"));
        let linked = oracle.link_file(source_path(), source.as_bytes()).unwrap();
        assert!(linked.accepted, "{}", linked.metadata);
        let isolation = oracle.request(Operation::Inspect, &linked.artifact, "isolation").unwrap();
        assert!(isolation.accepted, "{}", isolation.metadata);
        let egress = &isolation.metadata["actuatorEgress"];
        assert_eq!(egress["fields"], serde_json::json!(["motor"]));
        assert_eq!(egress["executionAuthority"], false);
        let plan = Plan {
            linked: &linked.artifact,
            dependencies: source.as_bytes(),
            tape: &tape_empty,
            detectors: &[],
        };
        let mut live = Live::start(&mut oracle, plan).unwrap();
        let mut pause = Vec::new();
        for boundary in 1..=10 {
            let receipt = live.advance_receipted(|_, _| Ok(())).unwrap().unwrap();
            assert_eq!(receipt.boundary(), boundary);
            let w = live.world();
            assert_eq!(w.read_probe("installed_units").unwrap(), if boundary < 3 { 0 } else if boundary < 8 { 1 } else { 2 });
            assert_eq!(w.read_probe("load_work").unwrap(), if boundary >= 10 && gap == 0 { 1 } else { 0 });
            if boundary == 10 {
                live.save(&mut pause).unwrap();
            }
        }
        assert_eq!(live.world().read_field::<i32>("loose", 0).unwrap(), 0);
        assert_eq!(live.world().read_field::<i32>("loose", 1).unwrap(), 1);
        assert_eq!(live.world().read_field::<i32>("loose", 2).unwrap(), 1);
        let spent = 256 - live.world().read_field::<i32>("available", 0).unwrap();
        let heat = live.world().read_field::<i32>("body_heat", 0).unwrap();
        outcomes.push((spent, heat));
        drop(live);

        // Restore replays exact authorized history but offers no restored-action
        // receipt or extra placement. A wrong boundary cannot consume the pause.
        assert!(Live::restore(&mut oracle, plan, 9, &[], &mut pause.as_slice()).is_err());
        let (mut restored, _) = Live::restore(&mut oracle, plan, 10, &[], &mut pause.as_slice()).unwrap();
        assert_eq!(restored.world().read_probe("installed_units").unwrap(), 2);
        assert_eq!(restored.world().read_probe("load_work").unwrap(), 1 - gap);
        for boundary in 11..=12 {
            let receipt = restored.advance_receipted(|_, _| Ok(())).unwrap().unwrap();
            assert_eq!(receipt.boundary(), boundary);
            assert_eq!(restored.world().read_probe("load_work").unwrap(), 1 - gap);
            assert_eq!(restored.world().read_probe("installed_units").unwrap(), 2);
        }
        assert!(restored.advance_receipted(|_, _| Ok(())).is_err());
    }
    assert_eq!(outcomes[0].0, outcomes[1].0, "exact same paid contact work");
    assert_eq!(outcomes[0].1 + 1, outcomes[1].1, "disconnected work dissipates instead of transmitting");

    // No host injection of a motor word. Failed candidates cannot produce receipts.
    let wrong = tape(r#"[{"at":0,"channel":"motor","bytes":[11,0,0,0]}]"#);
    let linked = oracle.link_file(source_path(), SOURCE.as_bytes()).unwrap();
    let plan = Plan { linked: &linked.artifact, dependencies: SOURCE.as_bytes(), tape: &wrong, detectors: &[] };
    let mut refused = Live::start(&mut oracle, plan).unwrap();
    assert!(refused.advance_receipted(|_, _| Ok(())).is_err());
    assert_eq!(refused.tick(), 0);
    drop(refused);

    let mutant = SOURCE.replace("loose[p] + staged_recv[p] - staged_send[p]", "loose[p] + staged_recv[p]");
    let linked = oracle.link_file(source_path(), mutant.as_bytes()).unwrap();
    let plan = Plan { linked: &linked.artifact, dependencies: mutant.as_bytes(), tape: &tape_empty, detectors: &[] };
    let mut refused = Live::start(&mut oracle, plan).unwrap();
    assert!(refused.advance_receipted(|_, _| Ok(())).unwrap().is_none());
    assert_eq!(refused.tick(), 0);
    assert!(refused.stop().unwrap().rejected);
}
