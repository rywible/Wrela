//! Independent low-level custody and transfer controls for the online fixture.
//! No evaluator injects motor commands or gives the owner a target.
use std::path::Path;
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::{
        live::{Live, Plan},
        tape::Tape,
    },
};

const SOURCE: &str = include_str!("../../../cartridges/bench_v2/identify_contacts.Wrela");
const PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../cartridges/bench_v2/identify_contacts.Wrela"
);
const CHOICE: &str = concat!(
    "let choice = if left > 0 && right == 0 { 0 } else {\n",
    "        if right > 0 && left == 0 { 2 } else { -1 }\n",
    "      };"
);

fn replace(source: &str, from: &str, to: &str) -> String {
    assert_eq!(
        source.matches(from).count(),
        1,
        "expected exactly one fixture anchor"
    );
    source.replacen(from, to, 1)
}

fn world(start: i32, contact: &str, head: i32, supply: i32) -> String {
    let mut x = replace(
        SOURCE,
        "position[Agent] : i32 = 0 @world;",
        &format!("position[Agent] : i32 = {start} @world;"),
    );
    x = replace(
        &x,
        "clearance[Pad] : i32 = at(2, 1) @world;",
        &format!("clearance[Pad] : i32 = {contact} @world;"),
    );
    x = replace(
        &x,
        "upstream[Pad] : i32 = 56 @world;",
        &format!("upstream[Pad] : i32 = {head} @world;"),
    );
    x = replace(
        &x,
        "head_supply[Pad] : i32 = 512 @world;",
        &format!("head_supply[Pad] : i32 = {supply} @world;"),
    );
    x = replace(
        &x,
        "within_supply() -> i32 { 56 }",
        &format!("within_supply() -> i32 {{ {head} }}"),
    );
    replace(
        &x,
        "world_water() -> i32 { 1704 }",
        &format!("world_water() -> i32 {{ {} }}", 3 * (head + supply)),
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Row {
    pose: i32,
    grip: i32,
    action: i32,
    debit: i32,
    material: i32,
    incoming: [i32; 2],
}

fn replay(
    oracle: &mut OracleWorker,
    source: &str,
    water: i32,
    energy: i32,
    restore: bool,
) -> Vec<Row> {
    let tape: Tape = serde_json::from_str(r#"{"version":1,"ticks":20,"events":[]}"#).unwrap();
    let linked = oracle
        .link_file(Path::new(PATH), source.as_bytes())
        .unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let isolation = oracle
        .request(Operation::Inspect, &linked.artifact, "isolation")
        .unwrap();
    assert_eq!(isolation.metadata["privateHistory"], true);
    assert_eq!(
        isolation.metadata["actuatorEgress"]["fields"],
        serde_json::json!(["motor"])
    );
    let abi = oracle
        .request(Operation::Inspect, &linked.artifact, "abi")
        .unwrap();
    assert_eq!(abi.metadata["channels"], serde_json::json!([]));
    let plan = Plan {
        linked: &linked.artifact,
        dependencies: source.as_bytes(),
        tape: &tape,
        detectors: &[],
    };
    let mut live = Live::start(oracle, plan).unwrap();
    let mut rows = Vec::new();
    let mut prev = [0; 2];
    let mut balance = energy;
    for boundary in 1..=20 {
        assert_eq!(
            live.advance_receipted(|_, _| Ok(()))
                .unwrap()
                .unwrap()
                .boundary(),
            boundary
        );
        let state = live.world();
        let read = |field, i| state.read_field::<i32>(field, i).unwrap();
        let downstream = [read("downstream", 0), read("downstream", 2)];
        let incoming = [downstream[0] - prev[0], downstream[1] - prev[1]];
        prev = downstream;
        assert!(
            incoming.into_iter().all(|v| v >= 0),
            "undo cannot rewind water already received"
        );
        let body = read("available", 0);
        let debit = read("paid", 0);
        assert_eq!(body + read("body_heat", 0), energy);
        assert_eq!(balance - body, debit);
        balance = body;
        assert_eq!(
            (0..3)
                .map(|i| read("head_supply", i) + read("upstream", i) + read("downstream", i))
                .sum::<i32>(),
            water
        );
        let stock = [read("stock", 0), read("stock", 1), read("stock", 2)];
        let grip = read("hand", 0);
        assert_eq!(stock.iter().sum::<i32>() + grip, 1);
        assert!(
            stock
                .into_iter()
                .chain([grip])
                .all(|part| (0..=1).contains(&part))
        );
        rows.push(Row {
            pose: read("position", 0),
            grip,
            action: read("settled", 0),
            debit,
            material: read("granted", 0),
            incoming,
        });
        if restore && boundary == 5 {
            let before = state.state().to_vec();
            let mut archive = Vec::new();
            live.save(&mut archive).unwrap();
            drop(live);
            live = Live::restore(oracle, plan, 5, &[], &mut archive.as_slice())
                .unwrap()
                .0;
            assert_eq!(live.world().state(), before);
        }
    }
    rows
}

fn interventions(rows: &[Row]) -> Vec<&Row> {
    rows.iter().filter(|r| r.material != 0).collect()
}

fn assessment(rows: &[Row], desired: i32, head: i32) -> bool {
    let moves = interventions(rows);
    if moves.len() != 7 {
        return false;
    }
    assert_eq!((moves[5].material, moves[6].material), (1, -1));
    assert_eq!((moves[5].debit, moves[6].debit), (2, 2));
    if moves[5].pose != desired || moves[6].pose != desired {
        return false;
    }
    let i = (desired / 2) as usize;
    moves[5].incoming[i] == head / 4 && moves[6].incoming[i] == head / 2 && moves[6].grip == 1
}

#[test]
fn local_paid_reversals_identify_both_hidden_topologies_and_reverse_after_restore() {
    let mut oracle = OracleClient::discover(None)
        .unwrap()
        .spawn_worker()
        .unwrap();
    let mut blind_fixed = [0; 3];
    for start in [0, 2] {
        let worlds = [
            world(start, "at(2, 1)", 56, 512),
            world(start, "at(0, 1)", 56, 512),
        ];
        let mut initial_actions = Vec::new();
        for (arm, source) in worlds.iter().enumerate() {
            let desired = 2 * arm as i32;
            let trace = replay(&mut oracle, source, 1704, 96, false);
            assert!(assessment(&trace, desired, 56));
            let restored = replay(&mut oracle, source, 1704, 96, true);
            assert_eq!(
                trace, restored,
                "the half-complete bracket must restore exactly"
            );
            initial_actions.push(
                trace[..13]
                    .iter()
                    .map(|r| (r.pose, r.grip, r.action, r.debit))
                    .collect::<Vec<_>>(),
            );

            let blind = replace(
                source,
                "sensed_deflection(delta)\n      } else { 0 };",
                "8\n      } else { 0 };",
            );
            let empty = replay(&mut oracle, &blind, 1704, 96, false);
            assert_eq!(
                interventions(&empty).len(),
                5,
                "a neutral tactile route still attributed a site"
            );
            assert_eq!(
                trace[..13],
                empty[..13],
                "tactile credit changed the price or physical experiment prefix"
            );

            let simple = replace(
                source,
                "max(0, min(before - seated, after - seated) - 1)",
                "max(0, before - seated - 1)",
            );
            let simple_trace = replay(&mut oracle, &simple, 1704, 96, false);
            assert_eq!(
                trace, simple_trace,
                "report a tie with the two-sample baseline at constant head"
            );

            for (i, choice) in ["0", "2", "first"].into_iter().enumerate() {
                let scripted = replace(source, CHOICE, &format!("let choice = {choice};"));
                let other = replay(&mut oracle, &scripted, 1704, 96, false);
                assert_eq!(
                    trace[..13],
                    other[..13],
                    "blind script didn't pay a matched experiment prefix"
                );
                blind_fixed[i] += assessment(&other, desired, 56) as usize;
            }
        }
        assert_eq!(
            initial_actions[0], initial_actions[1],
            "geometry influenced actions before choosing from feedback"
        );
    }
    assert_eq!(
        blind_fixed,
        [2, 2, 2],
        "fixed and first-probed controls must stay at chance"
    );
    for (start, coupling, head, desired) in [(2, "at(2, 3)", 48, 0), (0, "at(0, 2)", 64, 2)] {
        let trace = replay(
            &mut oracle,
            &world(start, coupling, head, 512),
            3 * (head + 512),
            96,
            false,
        );
        assert!(assessment(&trace, desired, head));
    }
}

#[test]
fn paid_but_ineffective_touches_must_not_identify_a_socket() {
    let mut oracle = OracleClient::discover(None)
        .unwrap()
        .spawn_worker()
        .unwrap();
    let mut simple_false = 0;
    for start in [0, 2] {
        for supply in [72, 80, 88, 96, 104, 112, 120] {
            let source = world(start, "1", 56, supply);
            let trace = replay(&mut oracle, &source, 3 * (56 + supply), 96, false);
            let acted = interventions(&trace);
            assert_eq!(acted.len(), 5, "drawdown is not a vetoed socket response");
            let simple = replace(
                &source,
                "max(0, min(before - seated, after - seated) - 1)",
                "max(0, before - seated - 1)",
            );
            let s = replay(&mut oracle, &simple, 3 * (56 + supply), 96, false);
            let false_probes = interventions(&s);
            if false_probes.len() == 7 {
                simple_false += 1;
                assert_eq!(false_probes[5].incoming, [0, 0]);
                assert_eq!(false_probes[5].debit + false_probes[6].debit, 4);
            } else {
                assert_eq!(false_probes.len(), 5);
            }
        }
    }
    assert_eq!(
        simple_false, 8,
        "need a discriminating no-effect depletion control"
    );
    let both = replay(&mut oracle, &world(0, "0", 56, 512), 1704, 96, false);
    assert_eq!(
        interventions(&both).len(),
        5,
        "a unique identification must reject two coupled seats"
    );
    let blocked = replace(
        SOURCE,
        "external_centres(p: i32) -> i32 { p * 16 }",
        "external_centres(p: i32) -> i32 { p * 16 + if p == 0 { 9 } else { 0 } }",
    );
    let stopped = replay(&mut oracle, &blocked, 1704, 96, false);
    assert_eq!(
        interventions(&stopped).len(),
        1,
        "a paid remote touch cannot count as measurement"
    );
    assert!(
        stopped
            .iter()
            .any(|r| r.pose == 0 && r.action == 9 && r.debit == 2 && r.grip == 1)
    );
    let empty = replace(
        &replace(
            SOURCE,
            "available[Agent] : i32 = 96",
            "available[Agent] : i32 = 2",
        ),
        "world_energy() -> i32 { 96 }",
        "world_energy() -> i32 { 2 }",
    );
    let insolvent = replay(&mut oracle, &empty, 1704, 2, false);
    assert!(interventions(&insolvent).is_empty());
}
