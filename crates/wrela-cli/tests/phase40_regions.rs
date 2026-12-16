//! W4 and S3 intervention fixtures. The hydraulic passes come from the
//! production chart. Only initial conditions and boundary forcings change.
use std::path::{Path, PathBuf};
use wrela_cli::inspect::verify_tiled;
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};

fn worker() -> OracleWorker {
    let worker =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    OracleClient::discover(Some(&worker))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn entry(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/bench_v2")
        .join(name)
}

fn link(worker: &mut OracleWorker, file: &Path, src: &str) -> Vec<u8> {
    let linked = worker.link_file(file, src.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    linked.artifact
}

fn hydraulic_fixture() -> String {
    let source = std::fs::read_to_string(entry("phase40_watershed.Wrela")).unwrap();
    let (header, rest) = source.split_once("  dynamics weather ").unwrap();
    let passes = rest
        .split_once("  dynamics propose ")
        .unwrap()
        .1
        .split_once("  dynamics thermal_state ")
        .unwrap()
        .0;
    let mut src = format!("{header}{}  dynamics propose {passes}{}", SETUP, FINISH);
    for (from, to) in [
        ("grid2d(64,64)", "grid2d(16,16)"),
        ("& 63", "& 15"),
        ("!= 63", "!= 15"),
        ("i - 64", "i - 16"),
        ("i + 64", "i + 16"),
        ("i >= 64", "i >= 16"),
        ("i < 4032", "i < 240"),
        ("deep = @64x", "deep = @1x"),
    ] {
        assert!(src.contains(from), "stale test crop {from}");
        src = src.replace(from, to);
    }
    src
}

// Sixteen separated cross sections. Rows rotate tie order. Columns are dry,
// one-unit drainage, a one-unit vacancy, and no destination capacity.
// The plateau has no lateral pressure gradient outside the four-face star.
const SETUP: &str = r#"
  field started[Cell] : i32 = 0 @world;
  field acceleration[Cell] : i32 = 0 @world;
  dynamics setup @deep (locality: 0, rewind: none) {
    for c: Cell {
      let i = to_i32(c);
      let x = i & 15;
      let z = i >> 4;
      let kind = x >> 2;
      let d = abs((x & 3) - 1) + abs((z & 3) - 1);
      let source = kind < 2;
      let center = if source { kind } else { 4093 + kind };
      let rim = if source { 0 } else { 8 };
      let supply = if d == 0 { center } else { if d == 1 { rim } else { 0 } };
      let raised = (source && d == 0) || (!source && d != 0) || x == 7;
      let surface = if raised { 8192 } else { 4096 };
      let init = started[c] == 0;
      let inventory = if init { supply } else { water[c] };
      let bed = if init { surface - supply } else { rock[c] };
      store epoch[c] = if init { z >> 2 } else { epoch[c] };
      store water[c] = inventory;
      store rock[c] = bed;
      store level[c] = bed + inventory;
      store acceleration[c] = Hydro__acceleration(i - 128);
    }
  }
"#;

const FINISH: &str = r#"
  dynamics advance @deep (locality: 0, rewind: none) {
    for c: Cell {
      store epoch[c] = epoch[c] + 1;
      store started[c] = 1;
      // Absent biological and rain forcings still belong to the deep clock.
      store biomass[c] = 0;
      store litter[c] = 0;
      store grass[c] = 0;
      store sedge[c] = 0;
      store absorbed[c] = 0;
      store suction[c] = 0;
    }
  }
  law reserved @deep {
    reduce(+, 0, for c: Cell => water[c]) == 33024;
  }
}
"#;

#[test]
fn hydraulic_progress_requires_a_positive_rotating_grant() {
    let mut w = worker();
    let mut device = None;
    let good = hydraulic_fixture();
    // Floors alone conserve water even when every one-unit transfer stalls.
    let stuck = good.replace(" + Hydro__grant(", " + 0 * Hydro__grant(");
    assert_ne!(stuck, good);
    for (src, expect) in [(stuck, false), (good, true)] {
        let bytes = link(&mut w, &entry("phase40_watershed.Wrela"), &src);
        let mut crossings = 0;
        let mut observed = 0;
        let report = verify_tiled(&mut w, &bytes, 2, &mut device, |tick, world| {
            if tick == 0 {
                return Ok(());
            }
            let read = |f: &str, i| world.read_field::<i32>(f, i);
            let mut sum = 0;
            for i in 0..256 {
                let water = read("water", i)?;
                assert!((0..=4096).contains(&water));
                sum += water;
                let h = i as i32 - 128;
                // Rust truncates signed division toward zero.
                assert_eq!(read("acceleration", i)?, h * 16 / 256);
                if tick != 1 {
                    continue;
                }
                let (x, z) = (i % 16, i / 16);
                let kind = x / 4;
                let turn = z / 4;
                let dx = (x % 4) as i32 - 1;
                let dz = (z % 4) as i32 - 1;
                let center = dx == 0 && dz == 0;
                let rim = dx.abs() + dz.abs() == 1;
                let selected = [(0, -1), (1, 0), (0, 1), (-1, 0)][turn] == (dx, dz);
                let hit = expect && selected;
                let want = match kind {
                    0 => 0,
                    1 => i32::from((center && !expect) || hit),
                    2 | 3 if center => 4093 + kind as i32 + i32::from(kind == 2 && expect),
                    2 | 3 if rim => 8 - i32::from(kind == 2 && hit),
                    _ => 0,
                };
                assert_eq!(water, want, "lane {i}, enabled {expect}");
                if center {
                    for (j, d) in ["N", "E", "S", "W"].iter().enumerate() {
                        let sent = read(&format!("pipe{d}"), i)?;
                        let got = read(&format!("accept{d}"), i)?;
                        assert_eq!(sent, i32::from(expect && j == turn && kind == 1));
                        assert_eq!(got, i32::from(expect && j == turn && kind == 2));
                        crossings += sent + got;
                        if kind >= 2 {
                            let neighbor = [i - 16, i + 1, i + 16, i - 1][j];
                            let face = ["S", "W", "N", "E"][j];
                            assert_eq!(read(&format!("offer{face}"), neighbor)?, 8);
                            assert_eq!(read(&format!("pipe{face}"), neighbor)?, got);
                        }
                    }
                }
                observed += 1;
            }
            assert_eq!(sum, 33024);
            Ok(())
        })
        .unwrap();
        assert_eq!(observed, 256);
        assert_eq!(crossings, if expect { 8 } else { 0 });
        assert_eq!(report["lawViolation"], false);
        assert_eq!(report["lawMonitor"]["reserved"]["samples"], 2);
        assert_eq!(report["hardwareExecuted"], true);
        assert_eq!(report["verified"].as_array().unwrap().len(), 6);
    }
}

// Four adjacent, horizontally mirrored pairs per half-row. Levels of
// neighbouring pairs coincide until the first grant. A bed displacement at
// activation five reverses the supplied head while leaving stocks untouched.
const SLOPE: &str = r#"
  field started[Cell] : i32 = 0 @world;
  dynamics setup @deep (locality: 0, rewind: none) {
    for c: Cell {
      let x = to_i32(c)&15;
      let k = x>>2;
      let high = (x&3)==0 || (x&3)==3;
      let extra = if high { 2 } else { 0 };
      let supported = if k==0 { 2+extra } else { 999+extra };
      let supply = if k<2 { supported } else { if k==2 { 0 } else { 4096 } };
      let flip = epoch[c]>=4;
      let bed = 8192-supply + (if flip { 2-extra } else { extra });
      let available = if started[c]==0 { supply } else { water[c] };
      store water[c] = available;
      store rock[c] = bed;
      store level[c] = bed+available;
    }
  }
"#;

#[test]
fn supported_pressure_survives_quantization_and_reverses_without_ghost_flow() {
    let mut w = worker();
    let mut device = None;
    let slope = hydraulic_fixture()
        .replace(SETUP, SLOPE)
        .replace("33024", "326336");
    assert!(slope.contains("let flip = epoch[c]>=4;"));
    let ordinary = slope.replace("epoch[c]>=4", "epoch[c]<0");
    // Mutate only the pressure carry, then only the observed displacement.
    // Both mutants must still conserve liquid and pass backend agreement.
    let stuck = ordinary.replace(",pressure[c],", ",0,");
    let biased = ordinary.replace(
        "Hydro__displacement(pipeE[c],pipeW[c],acceptW[c],acceptE[c],water[c],liquid)",
        "((pipeE[c]-pipeW[c]+acceptW[c]-acceptE[c])*1024)/max(1,water[c]+liquid)",
    );
    assert_ne!(stuck, ordinary);
    assert_ne!(biased, ordinary);
    for (src, reverse, unused, floor) in [
        (&ordinary, false, false, false),
        (&slope, true, false, false),
        (&stuck, false, true, false),
        (&biased, false, false, true),
    ] {
        let bytes = link(&mut w, &entry("phase40_watershed.Wrela"), src);
        let when = if reverse { 12 } else { 8 };
        let mut moves = 0;
        let mut asymmetries = 0;
        let mut visited = 0;
        let report = verify_tiled(&mut w, &bytes, when + 2, &mut device, |tick, world| {
            if tick == 0 {
                return Ok(());
            }
            visited += 1;
            let read = |f: &str, i| world.read_field::<i32>(f, i);
            let mut total = 0;
            for i in 0..256 {
                let k = (i % 16) / 4;
                let left = (i & 1) == 0;
                let high = matches!(i & 3, 0 | 3);
                let flipped = reverse && tick > 4;
                let donor = high != flipped;
                let start = match k {
                    0 | 1 => {
                        if k == 0 {
                            2
                        } else {
                            999
                        }
                    }
                    2 => 0,
                    _ => 4096,
                } + i32::from(k < 2 && high) * 2;
                let actual = read("water", i)?;
                total += actual;
                let supplied = k < 2 && !unused;
                let active = supplied && tick >= when;
                let want = start
                    + if active {
                        if donor {
                            -1
                        } else {
                            1
                        }
                    } else {
                        0
                    };
                assert_eq!(actual, want, "stock tick {tick}, cell {i}");
                let pressure = read("pressure", i)?;
                let span = if flipped { tick - 4 } else { tick };
                let residual = if k >= 2 || active {
                    0
                } else if unused {
                    2
                } else {
                    2 * span as i32
                };
                let lane = if donor { residual } else { -residual };
                let shift = if left { 5 } else { 15 };
                assert_eq!(
                    pressure,
                    (lane & 31) << shift,
                    "pressure tick {tick}, cell {i}"
                );
                let oriented = if donor == left { 1 } else { -1 };
                let q: i32 = if active { oriented * 1024 } else { 0 };
                let divisor = (start + actual).max(1);
                let offset = if floor {
                    q.div_euclid(divisor)
                } else {
                    q / divisor
                };
                let now = if tick == when { offset } else { 0 };
                let word = read("current", i)?;
                assert_eq!(
                    word,
                    ((now + 1024) | (1024 << 12)),
                    "flow tick {tick}, cell {i}"
                );
                assert_eq!(
                    read("parcel", i)?,
                    if tick > when { offset & 4095 } else { 0 }
                );
                if active && tick == when {
                    moves += 1;
                    if now != q / divisor {
                        asymmetries += 1
                    }
                }
            }
            assert_eq!(total, 326336);
            Ok(())
        })
        .unwrap();
        assert_eq!(report["lawViolation"], false);
        assert_eq!(report["lawMonitor"]["reserved"]["samples"], when + 2);
        assert_eq!(report["hardwareExecuted"], true);
        assert_eq!(report["verified"].as_array().unwrap().len(), 6);
        assert_eq!(visited, when + 2);
        assert_eq!(moves, if unused { 0 } else { 128 });
        assert_eq!(asymmetries, if floor { 64 } else { 0 });
    }
}

const AIR: &str = include_str!("../../../cartridges/bench_v2/phase40_advection.Wrela");

fn binomial(j: u32, r: u32) -> i32 {
    let mut n = 1;
    for i in 0..r {
        n = n * (j - i) / (i + 1);
    }
    n as i32
}

#[test]
fn pulse_matches_pascal_at_every_prefix_across_a_workgroup() {
    let mut w = worker();
    let mut device = None;
    let file = entry("phase40_advection.Wrela");
    let leaked = AIR.replace("retained + reserved[c]", "available[c] + reserved[c]");
    assert_ne!(AIR, leaked);
    let src = link(&mut w, &file, &leaked);
    let bad = verify_tiled(&mut w, &src, 2, &mut device, |_, _| Ok(())).unwrap();
    assert_eq!(bad["hardwareExecuted"], true);
    assert_eq!(bad["lawMonitor"]["closed"]["firstFailedStep"], 1);
    for (k, at) in [(4, 127), (4, 254), (12, 254)] {
        let initial = 1 << k;
        let program = AIR
            .replace("== 254 { 16 }", &format!("== {at} {{ {initial} }}"))
            .replace("== 16;", &format!("== {initial};"));
        let src = link(&mut w, &file, &program);
        let mut seen = 0;
        let result = verify_tiled(&mut w, &src, k, &mut device, |j, world| {
            if j == 0 {
                return Ok(());
            }
            let mut total = 0;
            let mut boundary = Vec::new();
            for i in 0..517u32 {
                let read = |key: &str| world.read_field::<i32>(key, i as usize);
                let value = read("mass")?;
                total += value;
                let expected = if (at..=at + j).contains(&i) {
                    boundary.push(value);
                    (1 << (k - j)) * binomial(j, i - at)
                } else {
                    0
                };
                assert_eq!(value, expected, "k {k}, prefix {j}, cell {i}");
                assert_eq!(read("credit")?, 0);
                assert_eq!(read("outward")? * 2, read("available")?);
            }
            if k == 4 && j == 4 {
                assert_eq!(boundary, [1, 4, 6, 4, 1]);
            }
            assert_eq!(total, initial);
            seen += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, k);
        assert_eq!(result["checkedSteps"], k);
        assert_eq!(result["verified"].as_array().unwrap().len(), 6);
        assert_eq!(result["hardwareExecuted"], true);
        assert_eq!(result["lawViolation"], false);
    }
}

#[test]
fn subquantum_advection_never_debits_a_rejected_or_empty_source() {
    let mut w = worker();
    let mut device = None;
    let file = entry("phase40_advection.Wrela");
    // Same Wrela passes. Shorten the line for the 258-step trickle.
    let original = AIR
        .replace("fin(517)", "fin(19)")
        .replace("i < 516", "i < 18")
        .replace("== 254 { 16 }", "== 7 { 1 }")
        .replace("== 16;", "== 1;")
        .replace("denominator() -> i32 { 2 }", "denominator() -> i32 { 257 }");
    for (open, program) in [
        (
            false,
            original.replace("{ 4096 }", "{ if i == 8 { 0 } else { 1 } }"),
        ),
        (true, original),
    ] {
        let src = link(&mut w, &file, &program);
        let mut seen = 0;
        let result = verify_tiled(&mut w, &src, 258, &mut device, |j, world| {
            if j == 0 {
                return Ok(());
            }
            for i in 0..19 {
                let read = |k: &str| world.read_field::<i32>(k, i);
                let moved = open && j >= 257;
                assert_eq!(
                    read("mass")?,
                    i32::from(i == if moved { 8 } else { 7 }),
                    "tick {j} cell {i}"
                );
                assert_eq!(read("outward")?, i32::from(i == 7 && j == 257 && open));
                assert_eq!(read("due")?, i32::from(i == 7 && j == 257));
                let expected = if (i == 7 && !moved) || (i == 8 && moved) {
                    j % 257
                } else {
                    0
                };
                assert_eq!(read("credit")?, expected as i32);
            }
            seen += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, 258);
        assert_eq!(result["verified"].as_array().unwrap().len(), 6);
        assert_eq!(result["hardwareExecuted"], true);
        assert_eq!(result["lawViolation"], false);
    }
}

#[test]
fn compiled_readout_checks_visibility_width_and_addressing() {
    const INPUT: &str = r#"world ReadoutTest {
  index I = fin(16);
  clock fast = @1x;
  field v[I] : i32 = 0 @world;
  dynamics run @fast (locality: 0, rewind: none) {
    for i: I { store v[i] = v[i] + 1; }
  }
  probe mass @fast { reduce(+, 0, for i: I => v[i]); }
}"#;
    let mut w = worker();
    let term = |e: &str| INPUT.replace("=> v[i]", &format!("=> {e}"));
    for accepted in [
        INPUT.to_string(),
        term("268435455 * v[i]"),
        term("if v[i] < 0 { 1 } else { 0 }"),
    ] {
        let r = w
            .request(Operation::Inspect, accepted.as_bytes(), "readout")
            .unwrap();
        assert!(r.accepted, "{}", r.metadata);
        assert!(!r.artifact.is_empty());
        assert_eq!(r.metadata["audit"], true);
        assert_eq!(r.metadata["executionProof"], false);
        assert_eq!(r.metadata["rows"][0]["name"], "mass");
        assert_eq!(r.metadata["rows"][0]["card"], 16);
        assert_eq!(
            r.metadata["artifactHash"],
            wrela_host::fnv1a_64(&r.artifact)
        );
    }
    for rejected in [
        INPUT.replace("@world", "@mind"),
        INPUT.replace("@world", "@sensorium"),
        INPUT.replace("@world", "@actuator"),
        term("if v[i] < 0 { 1 } else { 0 }").replace("@world", "@mind"),
        term("if v[index_at(i,0)] < 0 { 1 } else { 0 }"),
        term("268435457 * v[i]"),
        term("v[i] * v[i]"),
    ] {
        let r = w
            .request(Operation::Inspect, rejected.as_bytes(), "readout")
            .unwrap();
        assert!(!r.accepted && r.artifact.is_empty(), "{rejected}");
        assert_eq!(r.metadata["code"], "E9116", "{rejected}: {}", r.metadata);
    }
}

#[path = "phase40_regions/basin.rs"]
mod basin;

#[path = "phase40_regions/botany.rs"]
mod botany;

#[path = "phase40_regions/crust.rs"]
mod crust;

#[path = "phase40_regions/globe.rs"]
mod globe;

#[path = "phase40_regions/matter.rs"]
mod matter;

#[path = "phase40_regions/subfaces.rs"]
mod subfaces;

#[path = "phase40_regions/ecology_hydro.rs"]
mod ecology_hydro;
