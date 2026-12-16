//! Phase 40 sec 3.8 & P1-P10: Connected 6-face cubed-sphere planetary globe
//! (`phase40_globe.Wrela` + `std/{planet,sky,ocean,atmosphere,geodynamics}.Wrela`).
//! Verifies across all 6 execution paths (Typed/ParIR/AuditWasm/Wasmtime/Metal/Tiled SRAM):
//! - P1 Earth gravity & horizon + exact 384-edge cubed-sphere adjacency & 96-cell wind bijections
//! - P2 simultaneous day/night, opposite-hemisphere obliquity, and 3-regime physical eclipse
//!      (totality, partial eclipse, grazing near-miss, and Moon-removed control)
//! - P3 level-ocean exact rest, lunar+solar tides, moving coastal shelf wetting/ebbing,
//!      and tidal ablation controls
//! - P4 orographic mountain condensation, leeward rain shadow intervention, and exact
//!      latent-heat thermal conservation
//! - P6 1,000-unit tagged volcanic ejecta conservation, sealed reservoir control, and
//!      equatorial (Face 1) vs polar-crossing (Face 4) wind-direction intervention
//! - Negative seam-leak & latent-energy-leak mutants caught by compiled laws on all 6 paths.
use super::*;

const GLOBE_FILE: &str = "phase40_globe.Wrela";

fn replace_step(src: &str, name: &str, from: i32, to: i32) -> String {
    let old = format!("step {name}() -> i32 {{ {from} }}");
    let new = format!("step {name}() -> i32 {{ {to} }}");
    assert!(src.contains(&old), "missing step signature: {old}");
    src.replace(&old, &new)
}

fn cube_xyz(cid: i32) -> (i32, i32, i32) {
    let f = cid >> 4;
    let u = cid & 3;
    let v = (cid >> 2) & 3;
    let a = u * 64 - 96;
    let b = v * 64 - 96;
    let x = match f {
        0 => 128,
        1 => -a,
        2 => -128,
        _ => a,
    };
    let y = match f {
        4 => 128,
        5 => -128,
        _ => b,
    };
    let z = match f {
        0 => a,
        1 => 128,
        2 => -a,
        3 => -128,
        4 => b,
        _ => -b,
    };
    (x, y, z)
}

fn cell_id(f: i32, u: i32, v: i32) -> i32 {
    (f << 4) | (v << 2) | u
}

fn neighbor_e(cid: i32) -> i32 {
    let (f, u, v) = (cid >> 4, cid & 3, (cid >> 2) & 3);
    if u < 3 {
        cell_id(f, u + 1, v)
    } else if f < 4 {
        cell_id((f + 1) & 3, 0, v)
    } else if f == 4 {
        cell_id(0, v, 3)
    } else {
        cell_id(0, 3 - v, 0)
    }
}

fn neighbor_w(cid: i32) -> i32 {
    let (f, u, v) = (cid >> 4, cid & 3, (cid >> 2) & 3);
    if u > 0 {
        cell_id(f, u - 1, v)
    } else if f < 4 {
        cell_id((f + 3) & 3, 3, v)
    } else if f == 4 {
        cell_id(2, 3 - v, 3)
    } else {
        cell_id(2, v, 0)
    }
}

fn neighbor_n(cid: i32) -> i32 {
    let (f, u, v) = (cid >> 4, cid & 3, (cid >> 2) & 3);
    if v < 3 {
        cell_id(f, u, v + 1)
    } else {
        match f {
            0 => cell_id(4, 3, u),
            1 => cell_id(4, 3 - u, 3),
            2 => cell_id(4, 0, 3 - u),
            3 => cell_id(4, u, 0),
            4 => cell_id(1, 3 - u, 3),
            _ => cell_id(3, u, 0),
        }
    }
}

fn neighbor_s(cid: i32) -> i32 {
    let (f, u, v) = (cid >> 4, cid & 3, (cid >> 2) & 3);
    if v > 0 {
        cell_id(f, u, v - 1)
    } else {
        match f {
            0 => cell_id(5, 3, 3 - u),
            1 => cell_id(5, 3 - u, 0),
            2 => cell_id(5, 0, u),
            3 => cell_id(5, u, 3),
            4 => cell_id(3, u, 3),
            _ => cell_id(1, 3 - u, 0),
        }
    }
}

fn wind_upwind(cid: i32, mode: i32) -> i32 {
    let (f, u, v) = (cid >> 4, cid & 3, (cid >> 2) & 3);
    if mode == 0 {
        if f < 4 {
            neighbor_w(cid)
        } else {
            let low = u.min(v);
            let high = u.max(v);
            let edge = if low + high < 4 { low } else { 3 - high };
            let last = 3 - edge;
            if v == edge && u > edge {
                cell_id(f, u - 1, v)
            } else if u == last && v > edge {
                cell_id(f, u, v - 1)
            } else if v == last && u < last {
                cell_id(f, u + 1, v)
            } else {
                cell_id(f, u, v + 1)
            }
        }
    } else {
        match f {
            0 => {
                if v > 0 {
                    cell_id(0, u, v - 1)
                } else {
                    cell_id(5, 3, 3 - u)
                }
            }
            4 => {
                if u < 3 {
                    cell_id(4, u + 1, v)
                } else {
                    cell_id(0, v, 3)
                }
            }
            2 => {
                if v < 3 {
                    cell_id(2, u, v + 1)
                } else {
                    cell_id(4, 0, 3 - u)
                }
            }
            5 => {
                if u > 0 {
                    cell_id(5, u - 1, v)
                } else {
                    cell_id(2, v, 0)
                }
            }
            _ => {
                if u > 0 {
                    cell_id(f, u - 1, v)
                } else {
                    cell_id(f, 3, v)
                }
            }
        }
    }
}

#[test]
fn globe_p1_geometry_cubed_sphere_bijection_and_level_ocean_rest() {
    // 1. Verify all 384 directed cubed-sphere adjacency edges are symmetric, distinct,
    //    self-loop-free, and geometrically continuous across all 12 face seams.
    for i in 0..96i32 {
        let ns = [neighbor_e(i), neighbor_w(i), neighbor_n(i), neighbor_s(i)];
        let p = cube_xyz(i);
        for (a, &j) in ns.iter().enumerate() {
            assert!((0..96).contains(&j) && j != i, "bad neighbor {i} -> {j}");
            for (b, &k) in ns.iter().enumerate() {
                if a != b {
                    assert_ne!(j, k, "duplicate neighbor at cell {i}");
                }
            }
            let rev = [neighbor_e(j), neighbor_w(j), neighbor_n(j), neighbor_s(j)];
            assert!(rev.contains(&i), "asymmetric face seam {i} -> {j}");
            let q = cube_xyz(j);
            let d2 = (p.0 - q.0).pow(2) + (p.1 - q.1).pow(2) + (p.2 - q.2).pow(2);
            assert!(d2 <= 64 * 64, "non-adjacent seam {i} -> {j}: d2={d2}");
        }
    }
    for mode in [0, 1] {
        let mut seen = [false; 96];
        for i in 0..96i32 {
            let up = wind_upwind(i, mode);
            assert!((0..96).contains(&up) && up != i);
            assert!(!seen[up as usize], "wind mode {mode} collision at {up}");
            seen[up as usize] = true;
        }
    }

    // 2. Verify P3 level-ocean exact rest (zero tides -> zero flux across all 6 faces & 16 ticks)
    //    and P1 Earth gravity / 1.65 m geometric horizon inside compiled 6-path PlanetaryGlobe.
    let mut w = worker();
    let mut device = None;
    let path = entry(GLOBE_FILE);
    let base = std::fs::read_to_string(&path).unwrap();
    let level = replace_step(&base, "ocean_level_only", 0, 1);
    let level = replace_step(&level, "lunar_amp", 48, 0);
    let level = replace_step(&level, "solar_amp", 22, 0);
    let level = replace_step(&level, "erupt_on", 1, 0);

    let bytes = link(&mut w, &path, &level);
    let rep = verify_tiled(&mut w, &bytes, 16, &mut device, |tick, world| {
        if tick == 0 {
            return Ok(());
        }
        assert_eq!(world.read_field::<i32>("grav_mm", 0)?, 9820);
        assert_eq!(world.read_field::<i32>("horizon_m", 0)?, 4585);
        for i in 0..96 {
            assert_eq!(
                world.read_field::<i32>("water", i)?,
                128,
                "level ocean moved at tick {tick} cell {i}"
            );
            assert_eq!(world.read_field::<i32>("ocean_net", i)?, 0);
            assert_eq!(world.read_field::<i32>("rain", i)?, 0);
            assert_eq!(world.read_field::<i32>("thermal", i)?, 4096);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep["lawViolation"], false);
    assert_eq!(rep["hardwareExecuted"], true);
    assert_eq!(rep["verified"].as_array().unwrap().len(), 6);
}

#[test]
fn globe_six_path_p2_eclipse_obliquity_p3_coastline_p4_rain_shadow_and_p6_volcanic() {
    let mut w = worker();
    let mut device = None;
    let path = entry(GLOBE_FILE);
    let base = std::fs::read_to_string(&path).unwrap();

    // Baseline 64-tick full planetary orbit on all 6 execution paths.
    let base_bytes = link(&mut w, &path, &base);
    let mut t1_totality_cells = Vec::new();
    let mut t1_day_cells = 0usize;
    let mut t1_night_cells = 0usize;
    let mut base_north_insol = 0i64;
    let mut base_south_insol = 0i64;
    let mut base_shelf_trace = Vec::with_capacity(64);
    let mut base_ocean0_max = 0i32;
    let mut base_ocean0_min = i32::MAX;
    let mut base_windward_rain = 0i32;
    let mut base_leeward_rain = 0i32;
    let mut base_ridge_thermal = 0i32;
    let mut base_ocean_min_thermal = i32::MAX;
    let mut base_face1_tephra = 0i32;
    let mut base_face1_buried = 0i32;
    let mut base_face4_tephra = 0i32;

    let base_rep = verify_tiled(&mut w, &base_bytes, 64, &mut device, |tick, world| {
        if tick == 0 {
            return Ok(());
        }
        let mut tag_total = 0i32;
        for i in 0..96 {
            tag_total += world.read_field::<i32>("magma_tag", i)?
                + world.read_field::<i32>("airborne_tag", i)?
                + world.read_field::<i32>("landed_tag", i)?
                + world.read_field::<i32>("buried_tag", i)?;
        }
        assert_eq!(tag_total, 1000, "volcanic tag total drifted at tick {tick}");

        if tick == 1 {
            // P1 altitude gravity & horizon comparison: sea level (cell 0) vs 5000 m ridge (cell 17).
            assert_eq!(world.read_field::<i32>("grav_mm", 0)?, 9820);
            assert_eq!(world.read_field::<i32>("grav_mm", 17)?, 9805);
            assert_eq!(world.read_field::<i32>("horizon_m", 0)?, 4585);
            assert!(world.read_field::<i32>("horizon_m", 17)? > 15000);

            for i in 0..96 {
                let ins = world.read_field::<i32>("insolation", i)?;
                let eq8 = world.read_field::<i32>("eclipse_q8", i)?;
                if ins > 0 {
                    t1_day_cells += 1;
                } else {
                    t1_night_cells += 1;
                }
                if eq8 == 0 {
                    assert_eq!(ins, 0, "totality cell {i} must have zero insolation");
                    t1_totality_cells.push(i);
                }
            }
        }
        for i in 64..80 {
            base_north_insol += i64::from(world.read_field::<i32>("insolation", i)?);
        }
        for i in 80..96 {
            base_south_insol += i64::from(world.read_field::<i32>("insolation", i)?);
        }

        let shelf_w = world.read_field::<i32>("water", 6)?;
        base_shelf_trace.push(shelf_w);
        assert_eq!(
            world.read_field::<i32>("rain_cum", 6)?,
            0,
            "coastal shelf cell 6 must be purely tidal (zero rain)"
        );
        let oc0 = world.read_field::<i32>("water", 5)?;
        base_ocean0_max = base_ocean0_max.max(oc0);
        base_ocean0_min = base_ocean0_min.min(oc0);

        if tick == 64 {
            for v in 0..4 {
                base_windward_rain += world.read_field::<i32>("rain_cum", (16 + v * 4 + 1) as usize)?;
                base_leeward_rain += world.read_field::<i32>("rain_cum", (16 + v * 4 + 2) as usize)?;
            }
            base_ridge_thermal = world.read_field::<i32>("thermal", 25)?;
            for i in 0..16 {
                if i != 6 {
                    base_ocean_min_thermal =
                        base_ocean_min_thermal.min(world.read_field::<i32>("thermal", i)?);
                }
            }
            for i in 16..32 {
                base_face1_tephra += world.read_field::<i32>("landed_tag", i)?
                    + world.read_field::<i32>("buried_tag", i)?;
                base_face1_buried += world.read_field::<i32>("buried_tag", i)?;
            }
            for i in 64..80 {
                base_face4_tephra += world.read_field::<i32>("landed_tag", i)?
                    + world.read_field::<i32>("buried_tag", i)?;
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(base_rep["lawViolation"], false);
    assert_eq!(base_rep["hardwareExecuted"], true);
    assert_eq!(base_rep["verified"].as_array().unwrap().len(), 6);

    // P2 baseline assertions.
    assert!(t1_day_cells >= 20 && t1_night_cells >= 20);
    assert!(!t1_totality_cells.is_empty(), "expected physical eclipse totality at tick 1");
    assert!(
        base_north_insol > base_south_insol,
        "decl=+64 must heat North Pole ({base_north_insol}) > South Pole ({base_south_insol})"
    );
    // P3 moving coastline: starts dry (0), floods on first spring high tide (ticks 1..24),
    // ebbs sharply during low tide (ticks 24..54), then floods again on the antipodal spring tide!
    let flood1 = *base_shelf_trace[0..24].iter().max().unwrap();
    let ebb_min = *base_shelf_trace[24..54].iter().min().unwrap();
    let flood2 = *base_shelf_trace[54..64].iter().max().unwrap();
    assert!(
        flood1 >= 10,
        "coastal shelf did not flood on first high tide: flood1={flood1}, trace={base_shelf_trace:?}"
    );
    assert!(
        ebb_min < flood1 / 2,
        "coastal shelf did not ebb at low tide: flood1={flood1}, ebb_min={ebb_min}, trace={base_shelf_trace:?}"
    );
    assert!(
        flood2 > ebb_min + 10,
        "coastal shelf did not re-flood on second spring tide: ebb_min={ebb_min}, flood2={flood2}"
    );
    let base_ocean0_amp = base_ocean0_max - base_ocean0_min;
    assert!(base_ocean0_amp >= 4);
    // P4 latent heat warming on windward mountain ridge vs evaporative cooling over sunlit ocean.
    assert!(base_windward_rain > 0);
    assert!(
        base_ridge_thermal > 4096,
        "windward condensation must release latent heat: {base_ridge_thermal}"
    );
    assert!(
        base_ocean_min_thermal < 4096,
        "sunlit ocean evaporation must cool surface thermal store: {base_ocean_min_thermal}"
    );
    // P6 equatorial wind delivers volcanic tephra & rain-buried stratigraphy to Face 1, 0 to Face 4.
    assert!(base_face1_tephra > 0, "expected tephra on Face 1 under wind_mode=0");
    assert!(base_face1_buried > 0, "expected rain-buried tephra on Face 1 ridge");
    assert_eq!(base_face4_tephra, 0, "Face 4 must receive 0 tephra under zonal wind_mode=0");

    // Intervention A: Eclipse controls (no Moon, partial phase=1, grazing miss phase=2) +
    // opposite-hemisphere obliquity (sun_decl_y = -64).
    let probe_cell = t1_totality_cells[0];
    let no_moon = replace_step(&base, "lunar_eclipse_on", 1, 0);
    let no_moon_bytes = link(&mut w, &path, &no_moon);
    let mut no_moon_insol = 0i32;
    let rep_nm = verify_tiled(&mut w, &no_moon_bytes, 2, &mut device, |tick, world| {
        if tick == 1 {
            assert_eq!(world.read_field::<i32>("eclipse_q8", probe_cell)?, 256);
            no_moon_insol = world.read_field::<i32>("insolation", probe_cell)?;
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_nm["lawViolation"], false);
    assert!(no_moon_insol >= 150, "un-eclipsed cell should be brightly lit: {no_moon_insol}");

    let partial = replace_step(&base, "moon_phase_off", 0, 1);
    let partial_bytes = link(&mut w, &path, &partial);
    let rep_p = verify_tiled(&mut w, &partial_bytes, 2, &mut device, |tick, world| {
        if tick == 1 {
            let eq8 = world.read_field::<i32>("eclipse_q8", probe_cell)?;
            let ins = world.read_field::<i32>("insolation", probe_cell)?;
            assert!((1..256).contains(&eq8), "expected partial eclipse q8, got {eq8}");
            assert!(ins > 0 && ins < no_moon_insol, "partial insol={ins} vs full={no_moon_insol}");
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_p["lawViolation"], false);

    let grazing = replace_step(&base, "moon_phase_off", 0, 2);
    let grazing_bytes = link(&mut w, &path, &grazing);
    let rep_g = verify_tiled(&mut w, &grazing_bytes, 2, &mut device, |tick, world| {
        if tick == 1 {
            assert_eq!(
                world.read_field::<i32>("eclipse_q8", probe_cell)?,
                256,
                "grazing near-miss must not trigger false eclipse"
            );
            assert_eq!(
                world.read_field::<i32>("insolation", probe_cell)?,
                no_moon_insol
            );
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_g["lawViolation"], false);

    let south_summer = replace_step(&base, "sun_decl_y", 64, -64);
    let ss_bytes = link(&mut w, &path, &south_summer);
    let mut ss_north_insol = 0i64;
    let mut ss_south_insol = 0i64;
    let rep_ss = verify_tiled(&mut w, &ss_bytes, 16, &mut device, |tick, world| {
        if tick > 0 {
            for i in 64..80 {
                ss_north_insol += i64::from(world.read_field::<i32>("insolation", i)?);
            }
            for i in 80..96 {
                ss_south_insol += i64::from(world.read_field::<i32>("insolation", i)?);
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_ss["lawViolation"], false);
    assert!(
        ss_south_insol > ss_north_insol,
        "decl=-64 must invert polar heating: south={ss_south_insol}, north={ss_north_insol}"
    );

    // Intervention B: Tidal ablation (zero tides keeps shelf dry; solar-only weakens tide).
    let no_tide = replace_step(&replace_step(&base, "lunar_amp", 48, 0), "solar_amp", 22, 0);
    let nt_bytes = link(&mut w, &path, &no_tide);
    let rep_nt = verify_tiled(&mut w, &nt_bytes, 64, &mut device, |tick, world| {
        if tick == 64 {
            assert_eq!(world.read_field::<i32>("max_water", 6)?, 0);
            assert_eq!(world.read_field::<i32>("wet_events", 6)?, 0);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_nt["lawViolation"], false);

    let solar_only = replace_step(&base, "lunar_amp", 48, 0);
    let so_bytes = link(&mut w, &path, &solar_only);
    let mut so_ocean0_max = 0i32;
    let mut so_ocean0_min = i32::MAX;
    let rep_so = verify_tiled(&mut w, &so_bytes, 64, &mut device, |tick, world| {
        if tick > 0 {
            let oc0 = world.read_field::<i32>("water", 5)?;
            so_ocean0_max = so_ocean0_max.max(oc0);
            so_ocean0_min = so_ocean0_min.min(oc0);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_so["lawViolation"], false);
    assert!(
        (so_ocean0_max - so_ocean0_min) < base_ocean0_amp,
        "removing lunar tide must reduce ocean tidal amplitude: solar={} vs spring={}",
        so_ocean0_max - so_ocean0_min,
        base_ocean0_amp
    );

    // Intervention C: Orographic rain shadow (removing Face 1 u=1 mountain ridge reduces
    // windward u=1 rain AND strictly increases leeward u=2 rain!).
    let flat_mtn = replace_step(&base, "mountain_on", 1, 0);
    let fm_bytes = link(&mut w, &path, &flat_mtn);
    let mut flat_windward_rain = 0i32;
    let mut flat_leeward_rain = 0i32;
    let rep_fm = verify_tiled(&mut w, &fm_bytes, 64, &mut device, |tick, world| {
        if tick == 64 {
            for v in 0..4 {
                flat_windward_rain +=
                    world.read_field::<i32>("rain_cum", (16 + v * 4 + 1) as usize)?;
                flat_leeward_rain +=
                    world.read_field::<i32>("rain_cum", (16 + v * 4 + 2) as usize)?;
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_fm["lawViolation"], false);
    assert!(
        flat_windward_rain < base_windward_rain,
        "flattening mountain must cut windward rain: flat={flat_windward_rain} vs mtn={base_windward_rain}"
    );
    assert!(
        flat_leeward_rain > base_leeward_rain,
        "flattening mountain must lift leeward rain shadow: flat={flat_leeward_rain} vs mtn={base_leeward_rain}"
    );

    // Intervention D: Volcanic eruption sealed (erupt_on=0) + polar-crossing wind (wind_mode=1).
    let sealed = replace_step(&base, "erupt_on", 1, 0);
    let sealed_bytes = link(&mut w, &path, &sealed);
    let rep_s = verify_tiled(&mut w, &sealed_bytes, 24, &mut device, |tick, world| {
        if tick == 24 {
            assert_eq!(world.read_field::<i32>("magma_tag", 9)?, 1000);
            for i in 0..96 {
                assert_eq!(world.read_field::<i32>("airborne_tag", i)?, 0);
                assert_eq!(world.read_field::<i32>("landed_tag", i)?, 0);
                assert_eq!(world.read_field::<i32>("buried_tag", i)?, 0);
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_s["lawViolation"], false);

    let polar_wind = replace_step(&base, "wind_mode", 0, 1);
    let pw_bytes = link(&mut w, &path, &polar_wind);
    let mut pw_face1_tephra = 0i32;
    let mut pw_face4_tephra = 0i32;
    let rep_pw = verify_tiled(&mut w, &pw_bytes, 64, &mut device, |tick, world| {
        if tick == 64 {
            for i in 16..32 {
                pw_face1_tephra += world.read_field::<i32>("landed_tag", i)?
                    + world.read_field::<i32>("buried_tag", i)?;
            }
            for i in 64..80 {
                pw_face4_tephra += world.read_field::<i32>("landed_tag", i)?
                    + world.read_field::<i32>("buried_tag", i)?;
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_pw["lawViolation"], false);
    assert_eq!(rep_pw["hardwareExecuted"], true);
    assert_eq!(rep_pw["verified"].as_array().unwrap().len(), 6);
    assert!(
        pw_face4_tephra > 0,
        "meridional wind_mode=1 must transport tephra across North Pole seam onto Face 4"
    );
    assert_eq!(
        pw_face1_tephra, 0,
        "meridional wind_mode=1 must not deposit Face 0 plume onto Face 1"
    );
}

#[test]
fn globe_rejects_seam_water_latent_and_volcanic_tag_leaks() {
    let mut w = worker();
    let mut device = None;
    let path = entry(GLOBE_FILE);
    let base = std::fs::read_to_string(&path).unwrap();

    // 1. Vapour seam leak must break both globe_water_closed and latent_energy_closed.
    let vap_leak = base.replace(
        "store vapour[c] = vap_keep[c] + vap_send[up];",
        "store vapour[c] = vap_keep[c] + 0 * vap_send[up];",
    );
    assert_ne!(vap_leak, base);
    let bytes = link(&mut w, &path, &vap_leak);
    let rep = verify_tiled(&mut w, &bytes, 4, &mut device, |_, _| Ok(())).unwrap();
    assert_eq!(rep["hardwareExecuted"], true);
    assert_eq!(rep["lawViolation"], true);
    assert_eq!(rep["lawMonitor"]["globe_water_closed"]["firstFailedStep"], 1);
    assert_eq!(rep["lawMonitor"]["latent_energy_closed"]["firstFailedStep"], 1);

    // 2. Volcanic ash seam leak must break volcanic_tag_closed.
    let ash_leak = base.replace(
        "store airborne_tag[c] = ash_keep[c] + ash_send[up];",
        "store airborne_tag[c] = ash_keep[c] + 0 * ash_send[up];",
    );
    assert_ne!(ash_leak, base);
    let bytes = link(&mut w, &path, &ash_leak);
    let rep = verify_tiled(&mut w, &bytes, 4, &mut device, |_, _| Ok(())).unwrap();
    assert_eq!(rep["hardwareExecuted"], true);
    assert_eq!(rep["lawViolation"], true);
    assert_eq!(rep["lawMonitor"]["volcanic_tag_closed"]["firstFailedStep"], 1);

    // 3. Latent-heat accounting error must break latent_energy_closed while globe_water_closed holds.
    let heat_leak = base.replace(
        "let th_after = thermal[c] + 16 * r_out - 16 * evap;",
        "let th_after = thermal[c] + 15 * r_out - 16 * evap;",
    );
    assert_ne!(heat_leak, base);
    let bytes = link(&mut w, &path, &heat_leak);
    let rep = verify_tiled(&mut w, &bytes, 4, &mut device, |_, _| Ok(())).unwrap();
    assert_eq!(rep["hardwareExecuted"], true);
    assert_eq!(rep["lawViolation"], true);
    assert_eq!(
        rep["lawMonitor"]["globe_water_closed"]["firstFailedStep"],
        serde_json::Value::Null
    );
    assert_eq!(rep["lawMonitor"]["latent_energy_closed"]["firstFailedStep"], 1);

    // 4. Breaking antisymmetric ocean face exchange across a cubed-sphere seam must fail globe_water_closed.
    let ocean_seam_leak = base.replace(
        "store ocean_net[c] = fe + fw + fn + fs;",
        "store ocean_net[c] = fe + fw + fn + (if i == 0 { 0 } else { fs });",
    );
    assert_ne!(ocean_seam_leak, base);
    let bytes = link(&mut w, &path, &ocean_seam_leak);
    let rep = verify_tiled(&mut w, &bytes, 4, &mut device, |_, _| Ok(())).unwrap();
    assert_eq!(rep["hardwareExecuted"], true);
    assert_eq!(rep["lawViolation"], true);
    assert_eq!(rep["lawMonitor"]["globe_water_closed"]["firstFailedStep"], 1);
}
