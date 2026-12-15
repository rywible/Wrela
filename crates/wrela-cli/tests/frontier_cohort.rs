//! Reachability and held observations over a real active-pool transition.
use std::path::Path;
use std::process::Command;
use wrela_cli::inspect::verify_tiled;
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};

const SMALL: &str = include_str!("../../../cartridges/examples/Cohort.Wrela");
const LATE: &str = r#"dynamics late @fast (locality: 0, rewind: landauer) {
  for a: Member {
    shear role[a] ^= if to_i32(a) == 0 { body[a].belief } else { permute(body[a].belief, 1) };
  }
}
law shared"#;

fn worker() -> OracleWorker {
    let oracle =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    OracleClient::discover(Some(&oracle))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn change(old: &str, new: &str) -> String {
    assert_eq!(SMALL.matches(old).count(), 1, "unreachable edit {old}");
    SMALL.replace(old, new)
}

fn proved(w: &mut OracleWorker, src: &str) -> bool {
    let reply = w
        .request(Operation::Inspect, src.as_bytes(), "laws")
        .unwrap();
    assert!(reply.accepted, "{}", reply.metadata);
    let laws = reply.metadata["laws"].as_array().unwrap();
    assert_eq!(laws.len(), 1);
    assert_eq!(laws[0]["name"], "shared");
    laws[0]["proved"].as_bool().unwrap()
}

type Hv = [u32; 128];

fn bit(x: &Hv, k: usize) -> u32 {
    (x[(k % 4096) / 32] >> (k % 32)) & 1
}

// Independent bit-by-bit vote. Include the wrap from bit 4095 to bit 0.
fn update(dst: &mut Hv, x: &Hv) {
    for k in 0..4096 {
        let yes = bit(x, k) + bit(x, k + 4095) + bit(x, k + 4094) >= 2;
        if yes {
            dst[k / 32] ^= 1 << (k % 32);
        }
    }
}

#[test]
fn held_agreement_checks_enrollment_recurrence_and_every_word() {
    let mut w = worker();
    let mut gpu = None;
    let unequal = change("= 47;", "= at(0, 47);");
    let partial = change(
        "index Slot = fin(2);",
        "index Slot = fin(2); index One = fin(1);",
    )
    .replace("for slot: Slot", "for slot: One");
    let inactive = change("for slot: Slot { spawn Member(1); }", "");
    let late = change("law shared", LATE);
    for src in [
        &unequal,
        &partial,
        &inactive,
        &late,
        &change("== 0;", "== 1;"),
        &change("== 0;", "!= 0;"),
    ] {
        assert!(!proved(&mut w, src), "accepted {src}");
    }
    assert!(proved(&mut w, SMALL));
    for (src, admitted, count) in [
        (SMALL, true, 18),
        (unequal.as_str(), false, 2),
        (late.as_str(), false, 2),
    ] {
        let mut beliefs = [[0u32; 128]; 2];
        let mut roles = [[0u32; 128]; 2];
        let mut calls = 0;
        let report = verify_tiled(&mut w, src.as_bytes(), count, &mut gpu, |tick, world| {
            assert_eq!(calls, tick);
            calls += 1;
            for a in 0..2 {
                if tick > 0 {
                    update(&mut beliefs[a], &roles[a]);
                    if src == late {
                        for k in 0..4096 {
                            let flip = bit(&beliefs[a], k + 4096 - a);
                            roles[a][k / 32] ^= flip << (k % 32);
                        }
                    }
                } else {
                    roles[a] = world.read_field("role", a)?;
                }
                let got = world.read_field::<Hv>("body.belief", a)?;
                assert_eq!(got, beliefs[a], "tick {tick}, lane {a}");
                assert_eq!(
                    world.read_field::<Hv>("role", a)?,
                    roles[a],
                    "tick {tick}, lane {a}"
                );
            }
            if tick == 1 {
                assert_ne!(beliefs[0], [0; 128]);
                assert_eq!(beliefs[0] == beliefs[1], src != unequal);
            }
            if tick == 2 {
                assert_eq!(beliefs[0] == beliefs[1], src != late);
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(calls, count + 1);
        assert_eq!(report["ok"], admitted, "{report}");
        assert_eq!(report["lawViolation"], src == unequal);
        assert_eq!(report["endpointViolation"], src == late);
        assert_eq!(report["laws"]["shared"], src != late);
        assert_eq!(
            report["lawMonitor"]["shared"]["samples"],
            if count > 16 { 2 } else { 1 }
        );
        assert_eq!(report["hardwareExecuted"], true);
        assert_eq!(report["sram"]["boundariesCompared"], count);
        assert_eq!(report["scheduledParSteps"], count);
        assert_eq!(report["verified"].as_array().unwrap().len(), 6);
    }
}

#[test]
fn between_sample_failure_rejects_endpoint_on_every_cli_route() {
    let source = std::env::temp_dir().join(format!("held-{}.Wrela", std::process::id()));
    let state = source.with_extension("state");
    std::fs::write(&source, change("law shared", LATE)).unwrap();
    std::fs::write(&state, b"prior").unwrap();
    for mode in ["par", "wasm", "hardware", "tiled"] {
        let r = Command::new(env!("CARGO_BIN_EXE_wrela"))
            .arg("run")
            .arg(&source)
            .args(["--ticks", "2", "--verify", mode, "--out"])
            .arg(&state)
            .output()
            .unwrap();
        assert_eq!(r.status.code(), Some(1), "{mode} {r:?}");
        let result: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
        assert_eq!(result["ok"], false);
        assert_eq!(result["endpointViolation"], true);
        assert_eq!(result["laws"]["shared"], false);
        assert_eq!(result["lawViolation"], false);
        assert_eq!(
            result["lawMonitor"]["shared"],
            serde_json::json!({"samples":1,"firstFailedStep":null})
        );
        assert_eq!(std::fs::read(&state).unwrap(), b"prior");
    }
    std::fs::remove_file(source).unwrap();
    std::fs::remove_file(state).unwrap();
}
