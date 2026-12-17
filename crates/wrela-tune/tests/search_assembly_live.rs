//! Independent physical evaluator for finite, paid assembly search.
use std::path::Path;
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::{
        live::{Live, Plan},
        tape::Tape,
    },
};

const SOURCE: &str = include_str!("../../../cartridges/bench_v2/search_assembly.Wrela");
const PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../cartridges/bench_v2/search_assembly.Wrela"
);

fn once(src: &str, old: &str, new: &str) -> String {
    assert_eq!(src.matches(old).count(), 1, "stale assembly test anchor");
    src.replacen(old, new, 1)
}

fn fixture(face: &str, head: i32, start: i32) -> String {
    let src = once(SOURCE, "at(3, 40) @world;", &format!("{face} @world;"));
    let src = once(
        &src,
        "position[Agent] : i32 = 2",
        &format!("position[Agent] : i32 = {start}"),
    );
    let src = once(
        &src,
        "head[Pad] : i32 = at(2, 56)",
        &format!("head[Pad] : i32 = at(2, {head})"),
    );
    let src = once(
        &src,
        "head_limit() -> i32 { 56 }",
        &format!("head_limit() -> i32 {{ {head} }}"),
    );
    once(
        &src,
        "water_total() -> i32 { 8056 }",
        &format!("water_total() -> i32 {{ {} }}", 8000 + head),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Gauge {
    stock: [i32; 4],
    flow: i32,
    bill: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Replay {
    gauges: Vec<Gauge>,
    handling_actions: Vec<(u64, i32, i32)>,
    bill: i32,
}

fn run(oracle: &mut OracleWorker, source: &str, head: i32, restore: bool) -> Replay {
    let tape: Tape = serde_json::from_str(r#"{"version":1,"ticks":130,"events":[]}"#).unwrap();
    let linked = oracle
        .link_file(Path::new(PATH), source.as_bytes())
        .unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let abi = oracle
        .request(Operation::Inspect, &linked.artifact, "abi")
        .unwrap();
    assert_eq!(abi.metadata["channels"], serde_json::json!([]));
    let iso = oracle
        .request(Operation::Inspect, &linked.artifact, "isolation")
        .unwrap();
    assert_eq!(iso.metadata["privateHistory"], true);
    assert_eq!(
        iso.metadata["actuatorEgress"]["fields"],
        serde_json::json!(["motor"])
    );
    let plan = Plan {
        linked: &linked.artifact,
        dependencies: source.as_bytes(),
        tape: &tape,
        detectors: &[],
    };
    let mut live = Live::start(oracle, plan).unwrap();
    let mut last_receipt = 0;
    let mut remaining = 320;
    let mut gauges = Vec::new();
    let mut handling_actions = Vec::new();
    let mut final_stock = [0; 4];
    for boundary in 1..=130 {
        assert_eq!(
            live.advance_receipted(|_, _| Ok(()))
                .unwrap()
                .unwrap()
                .boundary(),
            boundary
        );
        let world = live.world();
        let read = |name, index| world.read_field::<i32>(name, index).unwrap();
        let water = read("receiver", 2);
        let delta = water - last_receipt;
        assert!(delta >= 0);
        last_receipt = water;
        assert_eq!(read("spring", 2) + read("head", 2) + water, 8000 + head);
        let now = read("available", 0);
        let debit = read("paid", 0);
        assert_eq!(remaining - now, debit);
        assert_eq!(now + read("heat", 0), 320);
        remaining = now;
        let stock = std::array::from_fn(|i| read("stock", i));
        final_stock = stock;
        let held = read("hand", 0);
        assert_eq!(stock.iter().sum::<i32>() + held, 2);
        assert!((0..=1).contains(&held));
        assert!(
            stock
                .into_iter()
                .enumerate()
                .all(|(i, n)| (0..=if i == 2 { 2 } else { 1 }).contains(&n))
        );
        if stock[0] + stock[1] + stock[3] < 2 {
            assert_eq!(
                delta,
                head / 2,
                "one part alone cannot do the assembly's job"
            );
        }
        let signed = read("grant", 0);
        let at = read("position", 0);
        let action = read("settled", 0);
        if signed != 0 {
            assert_eq!(debit, 2);
            assert_eq!(action, if signed < 0 { 9 } else { 10 });
            handling_actions.push((boundary, at, signed));
        }
        if action == 11 {
            assert_eq!(at, 2);
            assert_eq!(debit, 3);
            gauges.push(Gauge {
                stock,
                flow: delta,
                bill: 320 - now,
            });
        }
        if restore && boundary == 9 {
            let before = world.state().to_vec();
            let mut archive = Vec::new();
            live.save(&mut archive).unwrap();
            drop(live);
            live = Live::restore(oracle, plan, 9, &[], &mut archive.as_slice())
                .unwrap()
                .0;
            assert_eq!(live.world().state(), before);
        }
    }
    assert_eq!(
        final_stock,
        [0, 0, 2, 0],
        "every accepted assembly must eventually return both parts"
    );
    Replay {
        gauges,
        handling_actions,
        bill: 320 - remaining,
    }
}

fn score(trace: &Replay, expected: [i32; 4], head: i32) -> bool {
    if trace.gauges.len() % 3 != 1 {
        return false;
    }
    let last = trace.gauges.last().unwrap();
    last.stock == expected && last.flow == head / 4
}

fn no_feedback() -> (&'static str, &'static str) {
    ("(delta >> 2) + 1 } else { 0 };", "8 } else { 0 };")
}

#[test]
fn two_paid_parts_compose_at_unseen_contacts_without_a_preselected_pair() {
    let mut oracle = OracleClient::discover(None)
        .unwrap()
        .spawn_worker()
        .unwrap();
    let arranged = [[0, 1, 0, 1], [1, 0, 0, 1], [1, 1, 0, 0]];
    let mut first_only_success = 0;
    let mut exhaustive_saves = 0;
    let mut effort = Vec::new();
    for (i, face) in ["at(0, 40)", "at(1, 40)", "at(3, 40)"]
        .into_iter()
        .enumerate()
    {
        let src = fixture(face, 56, 2);
        let learned = run(&mut oracle, &src, 56, i == 1);
        assert!(score(&learned, arranged[i], 56));
        assert_eq!(learned.gauges.len(), 3 * (i + 1) + 1);
        if i == 1 {
            assert_eq!(learned, run(&mut oracle, &src, 56, false));
        }

        // Gives no reward, just prevents using the observed contrast for
        // the assignment, while keeping lawful motor/custody exploration.
        let (meter, flat) = no_feedback();
        let blind = run(&mut oracle, &once(&src, meter, flat), 56, false);
        assert_eq!(blind.gauges.len(), 9);
        assert!(blind.gauges.iter().skip(1).step_by(3).any(|v| v.flow == 14));
        assert_eq!(
            &learned.gauges[..(3 * (i + 1))],
            &blind.gauges[..(3 * (i + 1))]
        );
        // In this negative control, deliberately misbind a good measurement
        // to the next pair of actual spatial seats; don't copy a reward.
        let permuted = once(
            &src,
            "if qualify { design } else { most }",
            "if qualify { ((design << 1) & 7) | (design >> 2) } else { most }",
        );
        let trace = run(&mut oracle, &permuted, 56, false);
        assert_eq!(trace.gauges.len(), learned.gauges.len());
        assert_eq!(trace.gauges.last().unwrap().flow, 28);
        assert!(!score(&trace, arranged[i], 56));

        // A simple fixed-pair script confirms the first measured pair whether
        // or not it changed water. Its positive arm prevents a trivial test.
        let first = once(
            &src,
            "phase == 5 && sample > 0 &&\n        paired_change(before_gauge[a], seated_gauge[a], sample) > 0;",
            "phase == 5 && sample > 0;",
        );
        first_only_success += score(&run(&mut oracle, &first, 56, false), arranged[i], 56) as usize;

        // Stronger same-sensor baseline tests every pair and retains the
        // first true match. Nothing is held from it except early stopping.
        let full = once(
            &src,
            "let next = if phase == 0 && probe_now",
            "let next = if phase == 0 && design == 0 && most > 0 { 6 } else { if phase == 0 && probe_now",
        );
        let full = once(
            &full,
            "} } };\n      let action",
            "} } } };\n      let action",
        );
        let full = once(&full, "if qualify { 6 } else { 0 }", "0");
        let full = run(&mut oracle, &full, 56, false);
        assert!(score(&full, arranged[i], 56));
        assert_eq!(full.gauges.len(), 10);
        assert!(learned.bill <= full.bill);
        effort.push((learned.bill, full.bill));
        exhaustive_saves += (learned.bill < full.bill) as usize;
    }
    assert_eq!(
        first_only_success, 1,
        "blind assignment must not solve the counterbalanced topologies"
    );
    assert_eq!(
        exhaustive_saves, 2,
        "matched exhaustive choice should cost extra only when learning stops earlier"
    );

    // Counterbalanced seeded challenge parameters, after the production
    // source is fixed. The seed is used only by the evaluator for hidden
    // geometry and physical initial conditions; no channel delivers it.
    let mut order = [0, 1, 2, 0, 1, 2];
    let source_pads = [0, 1, 3];
    let mut state = 0x73de_e309u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for j in (1..order.len()).rev() {
        order.swap(j, next() as usize % (j + 1));
    }
    for i in order {
        let face = format!("at({}, {})", source_pads[i], 41 + next() % 24);
        let head = 48 + (next() % 17) as i32;
        let start = (next() % 4) as i32;
        assert!(score(
            &run(&mut oracle, &fixture(&face, head, start), head, false),
            arranged[i],
            head
        ));
    }
    println!(
        "paired total body mJ at common 130 boundaries (learned stop, exhaustive): {effort:?}"
    );

    let dry_link = run(&mut oracle, &fixture("40", 56, 2), 56, false);
    assert_eq!(dry_link.gauges.len(), 9);
    assert!(dry_link.gauges.iter().all(|g| g.flow == 28));
}
