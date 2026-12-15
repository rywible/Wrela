//! Physical controls for the unmodified linked showcases. Spatial predictions
//! are computed from unordered Cartesian pairs, outside the evaluator.
use std::path::{Path, PathBuf};
use wrela_cli::inspect::verify_tiled;
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn worker() -> OracleWorker {
    OracleClient::discover(Some(&root().join("spec/.lake/build/bin/wrela-oracle")))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn link(w: &mut OracleWorker, name: &str, edit: Option<(&str, &str)>) -> Vec<u8> {
    let path = root().join(format!("cartridges/showcase/{name}.Wrela"));
    let mut src = std::fs::read_to_string(&path).unwrap();
    if let Some((from, to)) = edit {
        assert_eq!(src.matches(from).count(), 1, "missing fault site {from}");
        src = src.replace(from, to);
    }
    let reply = w.link_file(&path, src.as_bytes()).unwrap();
    assert!(reply.accepted, "{}", reply.metadata);
    reply.artifact
}

fn laws(w: &mut OracleWorker, src: &[u8]) -> serde_json::Value {
    let r = w.request(Operation::Inspect, src, "laws").unwrap();
    assert!(r.accepted, "{}", r.metadata);
    r.metadata["laws"].clone()
}

#[test]
fn point_field_checks_address_before_allocation() {
    let mut w = worker();
    let source = |init: &str| {
        format!(
            "world Point {{
               index I = fin(5);
               field x[I] : i32 = {init} @world;
               field guard[I] : i32 = 3;
               law full {{ reduce(+, 0, for i: I => x[i]) == 23; }}
             }}"
        )
    };
    for i in [0, 2, 4] {
        let src = source(&format!("at({i}, 23)"));
        let mut world = World::load(&mut w, src.as_bytes()).unwrap();
        assert_eq!(world.run(0).unwrap()["laws"]["full"], true);
        for j in 0..5 {
            assert_eq!(
                world.read_field::<i32>("x", j).unwrap(),
                if i == j { 23 } else { 0 }
            );
            assert_eq!(world.read_field::<i32>("guard", j).unwrap(), 3);
        }
    }
    let bad = source("at(5, 23)");
    let r = w.request(Operation::Check, bad.as_bytes(), "").unwrap();
    assert!(!r.accepted);
    assert_eq!(r.metadata["code"], "E3004", "{}", r.metadata);
    let start = r.metadata["byteStart"].as_u64().unwrap() as usize;
    let end = r.metadata["byteEnd"].as_u64().unwrap() as usize;
    assert!(bad[start..end].contains("at(5, 23)"));
    for init in ["at(23)", "at(1, 23", "at(1, 23, 2)", "at(-1, 23)"] {
        let r = w
            .request(Operation::Check, source(init).as_bytes(), "")
            .unwrap();
        assert!(!r.accepted, "accepted malformed {init}");
    }
}

fn coordinates(i: usize) -> [usize; 3] {
    std::array::from_fn(|axis| ((i >> axis) & 1) | ((i >> (axis + 2)) & 2))
}

fn neighbors(i: usize, j: usize) -> bool {
    i != j
        && coordinates(i)
            .into_iter()
            .zip(coordinates(j))
            .all(|(a, b)| a.abs_diff(b) <= 1)
}

fn diffuse(before: &[i64; 64], divisor: i64) -> [i64; 64] {
    let mut next = *before;
    for i in 0..64 {
        for j in 0..i {
            if neighbors(i, j) {
                let q = (before[i] - before[j]) / divisor;
                next[i] -= q;
                next[j] += q;
            }
        }
    }
    next
}

#[test]
fn point_sources_move_conservatively_on_every_backend() {
    let mut w = worker();
    let mut gpu = None;
    let mut check = |name: &str, fields: &[(&str, usize, i64, i64)]| {
        let src = link(&mut w, name, None);
        let mut predicted: Vec<[i64; 64]> = fields
            .iter()
            .map(|&(_, site, total, _)| {
                assert_eq!((0..64).filter(|&j| neighbors(site, j)).count(), 26);
                std::array::from_fn(|i| if i == site { total } else { 0 })
            })
            .collect();
        let mut boundaries = Vec::new();
        let report = verify_tiled(&mut w, &src, 4, &mut gpu, |tick, world| {
            boundaries.push(tick);
            for (&(column, site, total, divisor), expected) in fields.iter().zip(&mut predicted) {
                if tick > 0 {
                    *expected = diffuse(expected, divisor);
                }
                let mut sum = 0_i64;
                for (i, &v) in expected.iter().enumerate() {
                    let observed = i64::from(world.read_field::<i32>(column, i).unwrap());
                    assert!(observed >= 0, "{name} {column} tick {tick} cell {i}");
                    assert_eq!(observed, v, "{name} {column} tick {tick} cell {i}");
                    sum += observed;
                }
                assert_eq!(sum, total, "{name} {column} tick {tick}");
                if tick == 1 {
                    assert_eq!(expected[site], total - 26 * (total / divisor));
                    assert_ne!(expected[site], total, "{name} {column} did not move");
                }
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(boundaries, [0, 1, 2, 3, 4]);
        assert_eq!(report["verified"].as_array().unwrap().len(), 6);
        assert_eq!(report["sram"]["boundariesCompared"], 4);
        assert_eq!(report["lawViolation"], false);
    };
    check(
        "EmbodiedWorld",
        &[
            ("heat", 7, 1024, 32),
            ("light", 14, 2048, 64),
            ("sound", 21, 512, 128),
            ("scent", 35, 256, 256),
        ],
    );
    check("SimWorld", &[("heat", 7, 6400, 32)]);
}

#[test]
fn ordered_sum_proofs_reject_wrong_initial_state_and_late_leak() {
    let mut w = worker();
    let original = link(&mut w, "EmbodiedWorld", None);
    let report = laws(&mut w, &original);
    assert_eq!(report.as_array().unwrap().len(), 5);
    for (i, name) in [
        "heat_closed",
        "light_closed",
        "sound_closed",
        "scent_closed",
        "body_energy_closed",
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(report[i]["name"], *name);
        assert_eq!(report[i]["proved"], true, "{report}");
        assert_eq!(report[i]["integerConservation"], true, "{report}");
    }
    let wrong = link(
        &mut w,
        "EmbodiedWorld",
        Some(("at(7, 1024)", "at(7, 1023)")),
    );
    assert_eq!(laws(&mut w, &wrong)[0]["proved"], false);
    assert_eq!(laws(&mut w, &wrong)[0]["integerConservation"], false);
    let leak = link(
        &mut w,
        "EmbodiedWorld",
        Some((
            "law heat_closed",
            "
      field age[Cell] : i32 = 0 @world;
      dynamics leak @fast (locality: 0, rewind: landauer) {
        for c: Cell {
          shear age[c] += 1;
          shear heat[c] += if age[c] == 5 { 1 } else { 0 };
        }
      }
      law heat_closed",
        )),
    );
    let report = laws(&mut w, &leak);
    assert_eq!(report[0]["proved"], false, "{report}");
    assert_eq!(report[0]["integerConservation"], false, "{report}");
    for i in 1..5 {
        assert_eq!(report[i]["proved"], true, "{report}");
    }
    let mut world = World::load(&mut w, &leak).unwrap();
    assert_eq!(world.run(4).unwrap()["lawViolation"], false);
    let next = world.run(1).unwrap();
    assert_eq!(next["lawViolation"], true);
    assert_eq!(next["lawHistory"]["heat_closed"]["firstFailedStep"], 5);
    assert_eq!(laws(&mut w, &original)[0]["proved"], true);
}

const LEDGER: &str = include_str!("../../../cartridges/examples/Ledger.Wrela");

#[test]
fn integer_ledger_requires_ownership_range_and_a_matched_credit() {
    let mut w = worker();
    for (old, new, expected) in [
        ("clamp(4", "clamp(2147483647", true),
        ("clamp(4", "clamp(-11", true),
        ("== 27;", "== 28;", false),
        ("heat[a] + paid", "heat[a] + paid + 1", false),
        ("heat[a] + paid", "heat[a] + draw", false),
        ("stock[a] - draw", "stock[a] + draw", false),
        ("clamp(4, 0, stock[a])", "4", false),
        ("clamp(4, 0, stock[a])", "clamp(4, 0, heat[a])", false),
        ("0, free_energy[a]", "0, prev free_energy[a]", false),
        ("+ heat[a])", "+ free_energy[a])", false),
        (
            "law closed",
            "dynamics unexpected @fast (locality: 0, rewind: none) {
            for b: Owner { store heat[b] = heat[b] - 1; }
          } law closed",
            false,
        ),
    ] {
        let source = LEDGER.replace(old, new);
        assert_ne!(source, LEDGER);
        let proof = laws(&mut w, source.as_bytes());
        assert_eq!(proof[0]["proved"], expected, "{new} {proof}");
    }
    // The sum still matches modulo 2^32 despite reaching -3 in stock.
    // Rejection must not depend on the ordinary equality monitor.
    let bad = LEDGER.replace("clamp(4, 0, stock[a])", "4");
    let mut world = World::load(&mut w, bad.as_bytes()).unwrap();
    assert_eq!(world.run(3).unwrap()["laws"]["closed"], true);
    assert_eq!(world.read_field::<i32>("stock", 0).unwrap(), -3);
    // Positive cells sum to 2^32 in addition to the expected total.
    let wrap = LEDGER
        .replace("= 9 @world;", "= 1431655774 @world;")
        .replace("heat[Owner] : i32 = 0", "heat[Owner] : i32 = at(0, 1)");
    assert_eq!(3_i64 * 1431655774 + 1, (1_i64 << 32) + 27);
    assert_eq!(laws(&mut w, wrap.as_bytes())[0]["proved"], false);
    let mut world = World::load(&mut w, wrap.as_bytes()).unwrap();
    assert_eq!(world.run(1).unwrap()["laws"]["closed"], true);
    let mut gpu = None;
    for fail in [true, false] {
        let source = if fail {
            LEDGER.replace("heat[a] + paid", "heat[a] + paid + 1")
        } else {
            LEDGER.to_owned()
        };
        let proof = laws(&mut w, source.as_bytes());
        assert_eq!(proof[0]["proved"], !fail);
        if !fail {
            assert!(proof[0]["status"]
                .as_str()
                .unwrap()
                .contains("nonnegative integer ledger"));
        }
        let result = verify_tiled(&mut w, source.as_bytes(), 4, &mut gpu, |tick, state| {
            let draw = (4 * tick as i32).min(9);
            for i in 0..3 {
                let spent = if i == 1 { draw } else { 0 };
                let energy = ["stock", "free_energy", "heat"]
                    .map(|k| state.read_field::<i32>(k, i).unwrap());
                assert_eq!(
                    energy,
                    [
                        9 - draw,
                        draw - spent,
                        spent + i32::from(fail) * tick as i32
                    ]
                );
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(result["ok"], !fail);
        assert_eq!(
            result["lawMonitor"]["closed"]["firstFailedStep"].as_u64(),
            fail.then_some(1)
        );
        assert_eq!(result["hardwareExecuted"], true);
        assert_eq!(result["verified"].as_array().unwrap().len(), 6);
        assert_eq!(result["scheduledParSteps"], 4);
        assert_eq!(result["sram"]["boundariesCompared"], 4);
    }
}

#[test]
fn body_energy_proof_disallows_an_unbilled_credit() {
    let mut w = worker();
    let correct = link(&mut w, "EmbodiedWorld", None);
    for (edit, first) in [
        (
            (
                "Body__acoustic[a] + acoustic;",
                "Body__acoustic[a] + acoustic + 1;",
            ),
            Some(1),
        ),
        (("0, Body__heat[a]);", "0, Body__charge[a]);"), None),
        (
            (
                "law body_energy_closed",
                "dynamics refund @fast (locality: 0, rewind: none) {
          for a: Agent { store Body__reserve[a] = Body__reserve[a] + 1; }
        } law body_energy_closed",
            ),
            Some(1),
        ),
    ] {
        let mutated = link(&mut w, "EmbodiedWorld", Some(edit));
        let report = laws(&mut w, &mutated);
        assert_eq!(report[4]["name"], "body_energy_closed");
        assert_eq!(report[4]["proved"], false, "{report}");
        let mut world = World::load(&mut w, &mutated).unwrap();
        assert_eq!(
            world.run(2).unwrap()["lawHistory"]["body_energy_closed"]["firstFailedStep"].as_u64(),
            first
        );
    }
    assert_eq!(laws(&mut w, &correct)[4]["proved"], true);
}

#[test]
fn conduction_distinguishes_overdraft_from_modular_balance() {
    let mut w = worker();
    let path = root().join("cartridges/examples/Conduction.Wrela");
    let linked = w.link_file(&path, &std::fs::read(&path).unwrap()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let physics = std::fs::read_to_string(root().join("cartridges/std/physics.Wrela")).unwrap();
    assert_eq!(physics.matches(">> 5").count(), 2);
    let modules = serde_json::json!({"std/physics.Wrela":physics.replace(">> 5", ">> 4")});
    let excessive = w
        .request(
            Operation::Link,
            &std::fs::read(&path).unwrap(),
            &modules.to_string(),
        )
        .unwrap();
    assert!(excessive.accepted, "{}", excessive.metadata);
    let mut gpu = None;
    for (src, step1) in [(&excessive.artifact, -640), (&linked.artifact, 192)] {
        let law = &laws(&mut w, src)[0];
        assert_eq!(law["proved"], true, "{law}");
        assert_eq!(law["modularTransferComponent"], true, "{law}");
        let report = verify_tiled(&mut w, src, 2, &mut gpu, |tick, world| {
            if tick == 1 {
                assert_eq!(world.read_field::<i32>("heat", 7).unwrap(), step1);
            }
            let total: i64 = (0..64)
                .map(|i| i64::from(world.read_field::<i32>("heat", i).unwrap()))
                .sum();
            assert_eq!(total, 1024);
            Ok(())
        })
        .unwrap();
        assert_eq!(report["ok"], true);
        assert_eq!(report["hardwareExecuted"], true);
        assert_eq!(report["verified"].as_array().unwrap().len(), 6);
        assert_eq!(report["sram"]["boundariesCompared"], 2);
        assert_eq!(law["integerConservation"], step1 == 192, "{law}");
    }
}

#[test]
fn conduction_checks_actual_neighbors_and_source_dependencies() {
    let mut w = worker();
    let path = root().join("cartridges/examples/Conduction.Wrela");
    let src = std::fs::read_to_string(&path).unwrap();
    for edited in [
        src.replace("radius: 1", "radius: 2")
            .replace("locality: 1", "locality: 2"),
        src.replace("prev heat[u], prev heat[v]", "prev heat[v], prev heat[u]"),
        src.replace("prev heat[u]", "heat[u]"),
        src.replace("prev heat[v]", "prev heat[u]"),
        src.replace("flux heat[u -> v]", "flux heat[v -> u]"),
        src.replace(
            "for (u, v): Edge {",
            "for (u, v): Edge {
                flux heat[u -> v] = Physics__diffuse_3d(prev heat[u], prev heat[v]);",
        ),
        src.replace("= at(7, 1024)", "= 67108880"),
    ] {
        assert_ne!(edited, src);
        let linked = w.link_file(&path, edited.as_bytes()).unwrap();
        assert!(linked.accepted, "{}\n{edited}", linked.metadata);
        let law = &laws(&mut w, &linked.artifact)[0];
        assert_eq!(law["integerConservation"], false, "{law}\n{edited}");
    }

    let changed = link(
        &mut w,
        "SimWorld",
        Some(("flux heat[u -> v] = q;", "flux heat[u -> v] = q + 1;")),
    );
    let report = laws(&mut w, &changed);
    assert_eq!(report[0]["integerConservation"], false, "{report}");
    assert_eq!(report[1]["proved"], true, "{report}");
    // A balanced extra pass can spend part of the inventory before
    // the code that still proposes flows against the old snapshot.
    let changed = link(
        &mut w,
        "SimWorld",
        Some((
            "pop incoming = threshold_in;",
            "for (u, v): Edge {
                flux heat[u -> v] = Physics__diffuse_3d(prev heat[u], prev heat[v]);
             }
             pop incoming = threshold_in;",
        )),
    );
    let report = laws(&mut w, &changed);
    assert_eq!(report[0]["proved"], true, "{report}");
    assert_eq!(report[0]["integerConservation"], false, "{report}");
}

#[test]
fn require_integer_rejects_a_modular_only_or_absent_law() {
    let cli = env!("CARGO_BIN_EXE_wrela");
    let check = |file: &str, names: &[&str]| {
        let mut cmd = std::process::Command::new(cli);
        cmd.current_dir(root()).arg("prove").arg(file);
        for name in names {
            cmd.args(["--require-integer", name]);
        }
        cmd.output().unwrap()
    };
    let field = "cartridges/examples/Conduction.Wrela";
    let strong = check(field, &["closed"]);
    assert!(strong.status.success(), "{strong:?}");
    for (path, names) in [
        (field, &["closed", "missing"][..]),
        ("cartridges/examples/Transfer.Wrela", &["closed"][..]),
    ] {
        let weak = check(path, names);
        assert_eq!(weak.status.code(), Some(1), "{weak:?}");
        assert!(
            String::from_utf8_lossy(&weak.stderr).contains("needs a nonnegative integer"),
            "{weak:?}"
        );
    }
}
