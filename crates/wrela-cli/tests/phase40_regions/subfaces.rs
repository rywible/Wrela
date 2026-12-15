//! W3. Exercise the actual compact and expanded representations and
//! the single source debit on both sides of the 256-lane dispatch seam.
use super::*;

const PROGRAM: &str = include_str!("../../../../cartridges/bench_v2/phase40_subfaces.Wrela");

#[test]
fn invalid_subface_and_duplicate_release_fail_at_the_first_bad_boundary() {
    let mut w = worker();
    let mut device = None;
    let file = entry("phase40_subfaces.Wrela");
    let alias = PROGRAM.replace("-> i32 { i }", "-> i32 { if i == 257 { 256 } else { i } }");
    // A second defect takes the double payment back one step later. End
    // totals alone cannot distinguish it from a legal delivery.
    let duplicate = PROGRAM
        .replace("i32 { 13 }", "i32 { 5 }")
        .replace("== 1339;", "== 515;")
        .replace("else { ceiling(j) };", "else { 2 * ceiling(j) };")
        .replace(
            "let replay =",
            "let previous = replayed[slot]; let replay =",
        )
        .replace("ticket[slot], closed,", "ticket[slot], paid[slot],")
        .replace("+ released + replay;", "+ released + replay - previous;");
    for (name, bad, first) in [("addresses", alias, 1), ("once", duplicate, 6)] {
        assert_ne!(bad, PROGRAM);
        let bytes = link(&mut w, &file, &bad);
        let mut failed = false;
        let result = verify_tiled(&mut w, &bytes, 8, &mut device, |tick, state| {
            if name == "once" && tick >= 6 {
                let mut total = 0;
                for i in 0..517 {
                    total += state.read_field::<i32>("stock", i)?
                        + state.read_field::<i32>("flight", i)?;
                }
                assert_eq!(total, if tick == 6 { 1030 } else { 515 });
            }
            if tick == first {
                failed = true;
                let read = |f: &str, i| state.read_field::<i32>(f, i);
                if name == "addresses" {
                    for i in 255..260 {
                        assert_eq!(read("fault", i)?, 1);
                        for column in ["flight", "ticket", "accepted", "bank", "initialized"] {
                            assert_eq!(read(column, i)?, 0, "{column}[{i}]");
                        }
                    }
                    assert_eq!(read("flight", 251)?, 2);
                } else {
                    assert_eq!(read("replayed", 256)?, 1);
                    assert_eq!(read("stock", 258)?, 8);
                }
            }
            Ok(())
        })
        .unwrap();
        assert!(failed);
        if name == "once" {
            assert_eq!(result["lawMonitor"]["inventory"]["firstFailedStep"], 6);
            assert_eq!(result["endpointViolation"], false);
        }
        assert_eq!(result["lawViolation"], true, "{name}");
        assert_eq!(result["lawMonitor"][name]["firstFailedStep"], first);
        assert_eq!(result["hardwareExecuted"], true);
    }
}

#[test]
fn counted_subfaces_change_cover_at_delivery_without_exposing_future_stock() {
    let mut w = worker();
    let mut device = None;
    let file = entry("phase40_subfaces.Wrela");
    let split = PROGRAM.replace("settled > 0", "in_transit > 0");
    let small = PROGRAM
        .replace("i32 { 13 }", "i32 { 5 }")
        .replace("== 1339;", "== 515;");
    let full = PROGRAM
        .replace(
            "source() } else { f }",
            "source() } else { if initialized[slot] == 0 && live_face { ceiling(j) } else { f } }",
        )
        .replace("== 1339;", "== 2369;");
    for (program, supply, offered, before, merge) in [
        (PROGRAM.to_string(), 13, [2, 0, 7, 1], [0; 4], true),
        (split, 13, [2, 0, 7, 1], [0; 4], false),
        (small, 5, [1, 0, 4, 0], [0; 4], true),
        (full, 13, [0; 4], [2, 0, 7, 1], true),
    ] {
        let bytes = link(&mut w, &file, &program);
        let moved: i32 = offered.iter().sum();
        let mut checked = 0;
        let result = verify_tiled(&mut w, &bytes, 10, &mut device, |tick, world| {
            if tick == 0 {
                return Ok(());
            }
            let read = |field: &str, i| world.read_field::<i32>(field, i);
            let arrived = tick >= 6;
            let coarse = if merge {
                arrived || before[0] > 0
            } else {
                !arrived
            };
            let restricted = before.iter().sum::<i32>() + if arrived { moved } else { 0 };
            for root in (0..515).step_by(5) {
                assert_eq!(read("bank", root)?, supply - moved);
                let mut balance = read("stock", root)?;
                for j in 0..4 {
                    let i = root + j + 1;
                    let paid = if arrived { offered[j] } else { 0 };
                    let units = before[j] + paid;
                    let bank = if j == 0 && coarse { restricted } else { units };
                    assert_eq!(read("restricted", i)?, i32::from(coarse));
                    assert_eq!(read("bank", i)?, bank, "packed {tick} {i}");
                    assert_eq!(read("stock", i)?, units, "available {tick} {i}");
                    assert_eq!(read("flight", i)?, offered[j] - paid);
                    assert_eq!(read("accepted", i)?, if tick == 1 { offered[j] } else { 0 });
                    assert_eq!(
                        read("delivered", i)?,
                        if tick == 6 { offered[j] } else { 0 }
                    );
                    assert_eq!(read("paid", i)?, i32::from(paid > 0));
                    assert_eq!(read("ticket", i)?, i32::from(offered[j] > 0));
                    assert_eq!(read("replayed", i)?, 0);
                    balance += read("stock", i)? + read("flight", i)?;
                    checked += 1;
                }
                assert_eq!(balance, supply + before.iter().sum::<i32>());
            }
            for i in 515..517 {
                for f in ["stock", "bank", "flight", "paid", "ticket"] {
                    assert_eq!(read(f, i)?, 0);
                }
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(result["verified"].as_array().unwrap().len(), 6);
        assert_eq!(result["lawViolation"], false);
        assert_eq!(result["checkedSteps"], 10);
        assert_eq!(result["hardwareExecuted"], true);
        assert_eq!(checked, 10 * 103 * 4);
    }
}
