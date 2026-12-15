use super::*;

const FILE: &str = "phase40_calorimeter.Wrela";

// H, C, O and Fe atoms. Carbon dissolved in iron is a separate stock.
fn elements([b, k, a, g, w, o, f, l]: [i64; 8]) -> [i64; 4] {
    [
        2 * (b + w),
        b + k + g + l,
        b + 2 * a + 2 * g + w + 3 * o,
        2 * o + f,
    ]
}

fn formation([b, k, _, _, _, _, f, l]: [i64; 8]) -> i64 {
    80 * b + 60 * (k + l) + 12000 * f
}

fn charge(i: usize) -> ([i64; 8], i64, i64) {
    let mut masses = [0; 8];
    match i {
        0 | 1 | 9 | 23 => {
            masses[0] = 2;
            masses[2] = 3;
        }
        2 | 3 => masses[0] = 2,
        4..=8 => {
            masses[1] = 3;
            masses[5] = 2;
        }
        10 | 14 | 15 => masses[4] = 4,
        11 => masses[6] = 4,
        13 => {
            masses[1] = 1;
            masses[6] = 8;
        }
        _ => (),
    }
    match i {
        7 => masses[1] = 2,
        8 => masses[3] = 30,
        9 => masses[3] = 32,
        23 => masses[1] = 1,
        _ => (),
    }
    let degrees = [
        572, 573, 622, 623, 1450, 1450, 1449, 1450, 1450, 800, 273, 1811, 0, 1700, 274, 270, 300,
        200, 220, 240, 260, 300, 301, 1600,
    ][i];
    let wall = match i {
        12 => 0,
        5..=8 => 64,
        _ => 8,
    };
    let c = elements(masses).iter().sum::<i64>() + wall;
    let extra = match i {
        10 => 120,
        11 => 260,
        14 => 240,
        21 => 7,
        _ => 0,
    };
    (masses, degrees * c + extra, c)
}

fn temperature40(h: i64, c: i64, w: i64, f: i64) -> i64 {
    (h - (h - 273 * c).clamp(0, 60 * w) - (h - 1811 * c - 60 * w).clamp(0, 130 * f)) * 40 / c
}

// Twice the integral of T(H), multiplied by 40. Only contact cells
// (capacity 8 or 20) need evaluation. No rounding in the potential.
fn potential(h: i64, c: i64, w: i64, f: i64) -> i64 {
    assert_eq!(40 % c, 0);
    let above = |threshold: i64| (h - threshold).max(0).pow(2);
    let a = 273 * c;
    let b = 1811 * c + 60 * w;
    (h * h - above(a) + above(a + 60 * w) - above(b) + above(b + 130 * f)) * (40 / c)
}

#[test]
fn calorimeter_obeys_elements_work_limits_and_thermal_descent() {
    let mut worker = worker();
    let path = entry(FILE);
    let src = link(&mut worker, &path, &std::fs::read_to_string(&path).unwrap());
    let mut cell: [_; 24] = std::array::from_fn(charge);
    let mut last = Vec::new();
    let mut samples = 0;
    let result = verify_tiled(&mut worker, &src, 34, &mut None, |tick, w| {
        if tick == 0 {
            return Ok(());
        }
        if (tick - 1) % 4 != 0 {
            assert_eq!(last, w.state()[8..], "off-clock change at {tick}");
            return Ok(());
        }
        last = w.state()[8..].to_vec();
        samples += 1;
        let mut flux = [0; 24];
        let mut exchange = 0;
        let mut delta = 0;
        let mut limits = [(0, 0); 24];
        for i in 14..=22 {
            let (m, h, c) = cell[i];
            let t = temperature40(h, c, m[4], m[6]);
            limits[i] = (t, t);
        }
        let contacts = [(14, 15), (16, 17), (16, 18), (16, 19), (16, 20), (21, 22)];
        for (i, j) in contacts {
            let temp = |a: usize| {
                let (m, h, c) = cell[a];
                temperature40(h, c, m[4], m[6])
            };
            let gap = temp(i) - temp(j);
            let moved = (gap / 40).clamp(-(cell[j].1 / 4), cell[i].1 / 4);
            exchange += moved * gap;
            flux[i] -= moved;
            flux[j] += moved;
            for (u, v) in [(i, j), (j, i)] {
                limits[u].0 = limits[u].0.min(temp(v));
                limits[u].1 = limits[u].1.max(temp(v));
            }
        }
        for (i, (mass, h, c)) in cell.iter_mut().enumerate() {
            let read = |k: &str| i64::from(w.read_field::<i32>(k, i).unwrap());
            assert_eq!(read("elapsed"), samples);
            assert_eq!(read("capacity"), *c);
            assert_eq!(read("net"), flux[i]);
            if (14..=22).contains(&i) {
                let [_, _, _, _, water, _, fe, _] = *mass;
                let t = temperature40(*h + flux[i], *c, water, fe);
                assert!((limits[i].0..=limits[i].1).contains(&t));
                delta += potential(*h + flux[i], *c, water, fe) - potential(*h, *c, water, fe);
            }
            let now = [
                "wood", "coke", "air", "gas", "water", "oxide", "iron", "alloy",
            ]
            .map(read);
            let energy = read("H_mJ");
            assert!(now.iter().all(|n| (0..=32).contains(n)) && energy >= 0);
            assert_eq!(elements(now), elements(*mass), "elements at {tick}:{i}");
            assert_eq!(
                energy + formation(now),
                *h + formation(*mass) + flux[i],
                "energy at {tick}:{i}"
            );
            assert_eq!(read("wet"), (energy - 273 * (*c)).clamp(0, 60 * now[4]));
            assert_eq!(
                read("molten"),
                (energy - 1811 * (*c) - 60 * now[4]).clamp(0, 130 * now[6])
            );
            if tick == 1 {
                assert_eq!(read("ignited"), i64::from(i == 1 || i == 23));
                assert_eq!(read("charred"), i64::from(i == 3));
                assert_eq!(read("reduced"), i64::from(i == 5));
                assert_eq!(read("oxidized"), i64::from(i == 23));
                assert_eq!(read("carburized"), i64::from(i == 13));
                match i {
                    5 => assert_eq!(now, [0, 0, 0, 3, 0, 0, 4, 0]),
                    10 => assert_eq!((read("temperature"), read("wet")), (273, 120)),
                    11 => assert_eq!((read("temperature"), read("molten")), (1811, 260)),
                    12 => assert_eq!((energy, read("temperature"), *c), (0, 0, 0)),
                    13 => assert_eq!((now[1], now[7]), (0, 1)),
                    16 => assert_eq!(flux[i], -280),
                    21 | 22 => assert_eq!(flux[i], 0),
                    _ => (),
                }
            }
            *mass = now;
            *h = energy;
        }
        assert!(2 * delta <= 0 && delta <= -exchange);
        assert_eq!(flux.iter().sum::<i64>(), 0);
        Ok(())
    })
    .unwrap();
    assert_eq!(samples, 9);
    assert_eq!(result["verified"].as_array().unwrap().len(), 6);
    assert_eq!(result["hardwareExecuted"], true);
    assert_eq!(result["lawViolation"], false);
}

#[test]
fn calorimeter_rejects_lost_gas_free_work_and_unstable_contact() {
    let mut w = worker();
    let file = entry(FILE);
    let original = std::fs::read_to_string(&file).unwrap();
    let mut gpu = None;
    for (site, replacement, laws) in [
        (
            "store gas[c] = gas[c] + burn + carbon + 3*smelt;",
            "store gas[c] = gas[c] + burn + carbon;",
            vec!["carbon_closed", "oxygen"],
        ),
        ("- 47820*smelt;", "- 0*smelt;", vec!["energy"]),
        (
            "store alloy[c] = alloy[c] + combine;",
            "store alloy[c] = alloy[c];",
            vec!["carbon_closed", "energy"],
        ),
        (
            "else { 8 } };",
            "else { if i >= 16 && i <= 20 { 1 } else { 8 } } };",
            vec![],
        ),
    ] {
        let changed = original.replace(site, replacement);
        assert_ne!(changed, original);
        let bytes = link(&mut w, &file, &changed);
        let mut overshot = false;
        let report = verify_tiled(&mut w, &bytes, 2, &mut gpu, |t, world| {
            if t == 1 {
                let h = world.read_field::<i32>("H_mJ", 16)?;
                let c = world.read_field::<i32>("capacity", 16)?;
                overshot = h < 200 * c;
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(report["hardwareExecuted"], true);
        assert_eq!(report["verified"].as_array().unwrap().len(), 6);
        assert_eq!(report["lawViolation"], !laws.is_empty());
        assert_eq!(overshot, laws.is_empty(), "contact {site}");
        let observations = report["lawMonitor"].as_object().unwrap();
        assert_eq!(observations.len(), 6);
        for (name, samples) in observations {
            assert_eq!(samples["samples"], 1);
            assert_eq!(
                samples["firstFailedStep"].as_u64(),
                laws.contains(&name.as_str()).then_some(1),
                "{site} on {name}"
            );
        }
    }
}
