use serde_json::json;
use std::path::Path;
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::{
        live::{Live, Plan},
        tape::Tape,
    },
};

const PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../cartridges/showcase/FrontierWorld.Wrela"
);
const SOURCE: &str = include_str!("../../../cartridges/showcase/FrontierWorld.Wrela");

fn unique(source: &str, before: &str, after: &str) -> String {
    assert_eq!(source.matches(before).count(), 1);
    source.replacen(before, after, 1)
}

fn actual_link(oracle: &mut OracleWorker, source: &str) -> Vec<u8> {
    let linked = oracle
        .link_file(Path::new(PATH), source.as_bytes())
        .unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let iso = oracle
        .request(Operation::Inspect, &linked.artifact, "isolation")
        .unwrap();
    assert_eq!(iso.metadata["privateHistory"], true);
    assert_eq!(
        iso.metadata["actuatorEgress"]["paidHandoff"]["proved"],
        true
    );
    let abi = oracle
        .request(Operation::Inspect, &linked.artifact, "abi")
        .unwrap();
    assert_eq!(abi.metadata["channels"].as_array().unwrap().len(), 1);
    assert_eq!(abi.metadata["channels"][0]["name"], "env_drive");
    linked.artifact
}

fn tape(n: usize, rain: u32, light: u32) -> Tape {
    let drive = rain | 43 << 8 | light << 16;
    let events = (0..n)
        .map(|i| json!({"at":i,"channel":"env_drive","bytes":drive.to_le_bytes()}))
        .collect::<Vec<_>>();
    serde_json::from_value(json!({"version":1,"ticks":n,"events":events})).unwrap()
}

fn check_laws(l: &Live<'_>) {
    let w = l.world();
    let r = |field, i| w.read_field::<i32>(field, i).unwrap();
    for a in 0..4 {
        assert_eq!(
            r("Body__charge", a)
                + r("Body__reserve", a)
                + r("Body__heat", a)
                + r("Body__acoustic", a),
            240
        );
    }
    assert_eq!(
        (0..4)
            .map(|p| r("kiln_clay", p) + r("kiln_ceramic", p))
            .sum::<i32>(),
        64
    );
    assert_eq!(
        (0..4)
            .map(|p| r("kiln_heat", p) + r("chem_energy", p))
            .sum::<i32>(),
        48_000
    );
}

#[test]
fn normal_frontier_fires_real_stock_locally_in_four_cold_worlds() {
    let mut oracle = OracleClient::discover(None)
        .unwrap()
        .spawn_worker()
        .unwrap();
    let prog = actual_link(&mut oracle, SOURCE);
    for (rain, light, expected) in [(4, 90, 16), (4, 180, 16), (4, 245, 16), (8, 245, 6)] {
        let tape = tape(70, rain, light);
        let mut l = Live::start(
            &mut oracle,
            Plan {
                linked: &prog,
                dependencies: SOURCE.as_bytes(),
                tape: &tape,
                detectors: &[],
            },
        )
        .unwrap();
        assert_eq!(l.world().read_field::<i32>("kiln_ceramic", 0).unwrap(), 0);
        for t in 1..=70 {
            assert_eq!(
                l.advance_receipted(|_, _| Ok(()))
                    .unwrap()
                    .unwrap()
                    .boundary(),
                t
            );
            check_laws(&l);
        }
        assert_eq!(
            l.world().read_field::<i32>("kiln_ceramic", 0).unwrap(),
            expected
        );
        println!(
            "autonomous native {rain}/{light}: zero to actual cured, {expected} ceramic, no motor tape"
        );
    }
}

fn audited_probe_fixture(origin: i32, actor: i32, patch: i32, blocked: bool) -> String {
    // Qualification only: set a physical starting pose and a constant one-owner
    // strike stimulus. A second owner turns only after receiving local cured
    // stock in its own powered packet: observable output, not a raw mind read.
    // This controls the act; no stock or energy changes,
    // no fixture changes to contact, floor, converter, material or ledgers.
    let init = r#"
  field qualified_boot[Agent] : i32 = 0 @world;
  dynamics initialize_qualification @fast (locality: 0, rewind: none) {
    for a: Agent {
      let fresh = qualified_boot[a] == 0;
      shear pos[a] += vec3(to_fix16(if fresh { ACTOR } else { 0 }), 0, 0);
      store qualified_boot[a] = 1;
    }
  }
"#
    .replace("ACTOR", &actor.to_string());
    let src = unique(
        SOURCE,
        "  dynamics env_input @fast",
        &(init + "  dynamics env_input @fast"),
    );
    let src = unique(
        &src,
        "step kiln_site_x() -> i32 { 0 }",
        &format!("step kiln_site_x() -> i32 {{ {origin} }}"),
    );
    let src = unique(
        &src,
        "field agent_patch[Agent] : idx<Patch> = 0",
        &format!("field agent_patch[Agent] : idx<Patch> = {patch}"),
    );
    let src = unique(
        &src,
        "      store Mind__command[a] = gated_cmd;",
        "      store Mind__command[a] = if to_i32(a) == 0 { 11 } else { if to_i32(a) == 1 && lane24(sample, 11) == 2 { 12 } else { 0 } };",
    );
    let src = unique(
        &src,
        "      store Mind__force[a] = if pause == 1 || next_rest > 0 { 1 } else { 1 + (best_b & 3) };",
        "      store Mind__force[a] = 1;",
    );
    if blocked {
        unique(
            &src,
            "let divider = box(8, 256, 256) @ move(128, 0, 0);",
            "let divider = box(8, 256, 256) @ move(0, 0, 0);",
        )
    } else {
        src
    }
}

#[test]
fn actual_firing_follows_physical_origin_not_paid_input_alone() {
    let mut oracle = OracleClient::discover(None)
        .unwrap()
        .spawn_worker()
        .unwrap();
    for (origin, actor, patch, wall, works) in [
        (0, 0, 0, false, true),
        (24, 24, 0, false, true),
        (24, 0, 0, false, false),
        (0, 0, 0, true, false),
        (0, 8, 0, false, true),
        (0, -8, 0, false, true),
        (0, 9, 0, false, false),
        (0, -9, 0, false, false),
        (0, 0, 1, false, false),
    ] {
        let source = audited_probe_fixture(origin, actor, patch, wall);
        let prog = actual_link(&mut oracle, &source);
        let tape = tape(22, 4, 180);
        let mut l = Live::start(
            &mut oracle,
            Plan {
                linked: &prog,
                dependencies: source.as_bytes(),
                tape: &tape,
                detectors: &[],
            },
        )
        .unwrap();
        let mut last_paid = false;
        let mut paid = 0;
        let mut refused = 0;
        let mut converted = 0;
        let mut saw_own_stock = false;
        for t in 1..=22 {
            let before = l.world().read_field::<i32>("Body__charge", 0).unwrap()
                + l.world().read_field::<i32>("Body__reserve", 0).unwrap();
            let active = l.world().read_field::<i32>("Body__charge", 0).unwrap();
            assert_eq!(
                l.advance_receipted(|_, _| Ok(()))
                    .unwrap()
                    .unwrap()
                    .boundary(),
                t
            );
            check_laws(&l);
            let w = l.world();
            let r = |f, i| w.read_field::<i32>(f, i).unwrap();
            let [physical_x, _, physical_z] =
                w.read_field::<wrela_host::Vec3Fix16>("pos", 0).unwrap().0;
            assert_eq!((physical_x, physical_z), (actor as i16, 0));
            let after = r("Body__charge", 0) + r("Body__reserve", 0);
            let was_paid = r("Body__action", 0) == 11;
            let outcome = r("workshop_converted", 0);
            if r("Body__action", 1) == 12 {
                assert!(r("kiln_ceramic", 0) > 0);
                saw_own_stock = true;
            }
            if was_paid {
                paid += 1;
                assert_eq!(before - after, 3);
                assert!(active >= 3);
                assert_eq!(r("workshop_paid_owners", 0), if works { 1 } else { 0 });
            } else {
                refused += 1;
                assert!(active < 3);
                assert_eq!(before - after, 1);
                assert_eq!(r("Body__action", 0), 0);
                assert_eq!(r("workshop_paid_owners", 0), 0);
            }
            if !last_paid || !works {
                assert_eq!(outcome, 0);
            }
            converted += outcome;
            last_paid = was_paid;
        }
        assert!(paid > 0 && refused > 0);
        assert_eq!(converted > 0, works);
        assert_eq!(saw_own_stock, works);
        println!(
            "physical origin {origin}, control pose {actor} in patch {patch}, solid obstruction {wall}: {paid} charged, {refused} refused, {converted} converted"
        );
    }
}
