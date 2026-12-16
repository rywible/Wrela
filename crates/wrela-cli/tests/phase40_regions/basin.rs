//! Phase 40 sec 3.3.1 & 3.3.3 (W1-W6):
//! 1. Connected 8-worksite development basin (`phase40_basin.Wrela`) across all
//!    6 execution paths: upstream diversion perturbation -> causal transit delay
//!    -> predicted downstream sink deficit, strict isolation of disconnected
//!    Worksite 7, S9 incremental dependency-cone vs eager oracle bit-exact parity,
//!    and negative seam-loss / sediment-leak / energy-leak / ticket-replay mutants.
//! 2. Real 64x64 development watershed (`phase40_watershed.Wrela`): long-drought
//!    pressure-carry intervention and upstream rock-dike drainage intervention
//!    preserving exact global water, soil+load sediment, and energy conservation.
use super::*;
use std::collections::BTreeMap;
use wrela_host::WrelaHost;
use wrela_tune::world::World;

const BASIN_FILE: &str = "phase40_basin.Wrela";
const WATERSHED_FILE: &str = "phase40_watershed.Wrela";

#[test]
fn connected_basin_eight_worksites_upstream_perturbation_and_s9_parity() {
    let mut w = worker();
    let mut device = None;
    let path = entry(BASIN_FILE);
    let base = std::fs::read_to_string(&path).unwrap();
    let diverted = base.replace(
        "step divert_site0() -> i32 { 0 }",
        "step divert_site0() -> i32 { 1 }",
    );
    assert_ne!(diverted, base);

    // 1. Run baseline vs upstream Worksite 0 diversion across all 6 execution paths for 60 ticks.
    let mut base_sink_w = vec![0i32; 61];
    let mut base_sink_s = vec![0i32; 61];
    let mut base_sink_h = vec![0i32; 61];
    let mut base_site7 = Vec::new();
    let mut sent_from_31_early = 0i32;
    let mut sent_from_47_early = 0i32;
    let base_bytes = link(&mut w, &path, &base);
    let base_rep = verify_tiled(&mut w, &base_bytes, 60, &mut device, |tick, world| {
        if tick == 0 {
            return Ok(());
        }
        let t = tick as usize;
        if tick < 20 {
            sent_from_31_early += world.read_field::<i32>("send_w", 31)?;
            sent_from_47_early += world.read_field::<i32>("send_w", 47)?;
        }
        base_sink_w[t] = world.read_field::<i32>("water", 55)?;
        base_sink_s[t] = world.read_field::<i32>("susp_sed", 55)?;
        base_sink_h[t] = world.read_field::<i32>("heat_dissip", 55)?;
        let mut s7 = Vec::with_capacity(8);
        for i in 56..64 {
            s7.push((
                world.read_field::<i32>("water", i)?,
                world.read_field::<i32>("pore", i)?,
                world.read_field::<i32>("susp_sed", i)?,
                world.read_field::<i32>("heat_dissip", i)?,
            ));
        }
        base_site7.push(s7);
        Ok(())
    })
    .unwrap();
    assert_eq!(base_rep["lawViolation"], false);
    assert_eq!(base_rep["hardwareExecuted"], true);
    assert_eq!(base_rep["verified"].as_array().unwrap().len(), 6);

    let mut div_sink_w = vec![0i32; 61];
    let mut div_sink_s = vec![0i32; 61];
    let mut div_sink_h = vec![0i32; 61];
    let mut div_reservoir3 = 0i32;
    let div_bytes = link(&mut w, &path, &diverted);
    let div_rep = verify_tiled(&mut w, &div_bytes, 60, &mut device, |tick, world| {
        if tick == 0 {
            return Ok(());
        }
        let t = tick as usize;
        div_sink_w[t] = world.read_field::<i32>("water", 55)?;
        div_sink_s[t] = world.read_field::<i32>("susp_sed", 55)?;
        div_sink_h[t] = world.read_field::<i32>("heat_dissip", 55)?;
        if tick == 60 {
            div_reservoir3 = world.read_field::<i32>("reservoir", 3)?;
        }
        // Strict locality control: disconnected Worksite 7 (reaches 56..63) MUST remain
        // 100% bit-identical at every single tick under upstream Worksite 0 diversion!
        for (k, i) in (56..64).enumerate() {
            let cur = (
                world.read_field::<i32>("water", i)?,
                world.read_field::<i32>("pore", i)?,
                world.read_field::<i32>("susp_sed", i)?,
                world.read_field::<i32>("heat_dissip", i)?,
            );
            assert_eq!(
                cur, base_site7[t - 1][k],
                "disconnected Worksite 7 changed at tick {t} reach {i}"
            );
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(div_rep["lawViolation"], false);
    assert_eq!(div_rep["hardwareExecuted"], true);
    assert_eq!(div_rep["verified"].as_array().unwrap().len(), 6);

    // Both confluence feeders (Chain A reach 31 and Chain B reach 47) MUST actively deliver
    // water into reach 48 before tick 20 (zero phase-lock starvation!).
    assert!(
        sent_from_31_early > 0 && sent_from_47_early > 0,
        "both confluence feeders must deliver before t=20 (31={sent_from_31_early}, 47={sent_from_47_early})"
    );

    // Causal light-cone & downstream consequence assertions:
    // Reach 3 -> 55 spans 36 reaches + 4 regional seams (delay 2 each) = >= 44 ticks transit!
    assert!(div_reservoir3 > 0, "diversion weir at reach 3 must retain water");
    let first_diff = (1..=60)
        .find(|&t| {
            div_sink_w[t] != base_sink_w[t]
                || div_sink_s[t] != base_sink_s[t]
                || div_sink_h[t] != base_sink_h[t]
        })
        .expect("upstream diversion must reach sink 55 by tick 60");
    assert!(
        first_diff >= 36,
        "sink 55 diverged too early at tick {first_diff} (expected >= 36 across 4 seams)"
    );
    assert!(
        div_sink_w[60] < base_sink_w[60],
        "upstream diversion must reduce downstream coastal sink water by tick 60 ({} < {})",
        div_sink_w[60],
        base_sink_w[60]
    );

    // 2. S9 incremental dependency-cone vs eager oracle parity (Worksite 7 dry/quiescent):
    let eager_dry7 = base.replace(
        "step site7_wet() -> i32 { 1 }",
        "step site7_wet() -> i32 { 0 }",
    );
    let s9_dry7 = eager_dry7.replace(
        "step s9_incremental() -> i32 { 0 }",
        "step s9_incremental() -> i32 { 1 }",
    );
    assert_ne!(eager_dry7, base);
    assert_ne!(s9_dry7, eager_dry7);

    let physical_fields = [
        "water",
        "reservoir",
        "pore",
        "flight_w",
        "flight_s",
        "bed_sed",
        "susp_sed",
        "kinetic_work",
        "heat_dissip",
        "ticket",
        "paid",
        "due",
    ];
    let mut eager_trace = Vec::new();
    let eager_bytes = link(&mut w, &path, &eager_dry7);
    let eager_rep = verify_tiled(&mut w, &eager_bytes, 16, &mut device, |tick, world| {
        if tick == 0 {
            return Ok(());
        }
        let mut snap = Vec::new();
        for f in physical_fields {
            for i in 0..64 {
                snap.push(world.read_field::<i32>(f, i)?);
            }
        }
        for i in 0..64 {
            assert_eq!(world.read_field::<i32>("skipped_evals", i)?, 0);
        }
        eager_trace.push(snap);
        Ok(())
    })
    .unwrap();
    assert_eq!(eager_rep["lawViolation"], false);

    let mut s9_skipped_total = 0i32;
    let s9_bytes = link(&mut w, &path, &s9_dry7);
    let s9_rep = verify_tiled(&mut w, &s9_bytes, 16, &mut device, |tick, world| {
        if tick == 0 {
            return Ok(());
        }
        let mut snap = Vec::new();
        for f in physical_fields {
            for i in 0..64 {
                snap.push(world.read_field::<i32>(f, i)?);
            }
        }
        assert_eq!(
            snap,
            eager_trace[(tick - 1) as usize],
            "S9 incremental diverged from eager oracle at tick {tick}"
        );
        if tick == 16 {
            for i in 56..64 {
                let sk = world.read_field::<i32>("skipped_evals", i)?;
                assert_eq!(sk, 16, "dry Worksite 7 reach {i} must skip all 16 ticks");
                s9_skipped_total += sk;
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(s9_rep["lawViolation"], false);
    assert_eq!(s9_rep["hardwareExecuted"], true);
    assert_eq!(s9_skipped_total, 8 * 16);

    // 3. Dynamic dry->wet S9 wake-up parity + stale-cone negative control:
    // Start all non-headwater reaches completely dry (water=0, pore=0) and verify
    // WORKING s9_incremental()==1 matches eager bit-for-bit across 16 ticks (crossing
    // regional seams 7->8, 15->16, etc.) while skipping quiescent dry reaches!
    let dry_chan = eager_dry7
        .replace(
            "if !is_s7 || site7_wet() == 1 { if is_head { 128 } else { 16 } } else { 0 }",
            "if is_head && (!is_s7 || site7_wet() == 1) { 64 } else { 0 }",
        )
        .replace("let init_p = if !is_s7 || site7_wet() == 1 { 16 } else { 0 };", "let init_p = 0;");
    let working_s9_dry = dry_chan.replace(
        "step s9_incremental() -> i32 { 0 }",
        "step s9_incremental() -> i32 { 1 }",
    );
    let mut dry_eager_trace = Vec::new();
    let dry_eager_bytes = link(&mut w, &path, &dry_chan);
    verify_tiled(&mut w, &dry_eager_bytes, 16, &mut device, |tick, world| {
        if tick == 0 {
            return Ok(());
        }
        let mut snap = Vec::new();
        for f in physical_fields {
            for i in 0..64 {
                snap.push(world.read_field::<i32>(f, i)?);
            }
        }
        dry_eager_trace.push(snap);
        Ok(())
    })
    .unwrap();
    let mut dynamic_wakes_skipped = 0i32;
    let working_s9_bytes = link(&mut w, &path, &working_s9_dry);
    let dyn_rep = verify_tiled(&mut w, &working_s9_bytes, 16, &mut device, |tick, world| {
        if tick == 0 {
            return Ok(());
        }
        let mut snap = Vec::new();
        for f in physical_fields {
            for i in 0..64 {
                snap.push(world.read_field::<i32>(f, i)?);
            }
        }
        assert_eq!(
            snap,
            dry_eager_trace[(tick - 1) as usize],
            "working S9 dynamic dry->wet diverged from eager at tick {tick}"
        );
        if tick == 16 {
            // Reach 3 starts dry (skips early ticks) then wakes dynamically as water arrives!
            dynamic_wakes_skipped = world.read_field::<i32>("skipped_evals", 3)?;
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(dyn_rep["lawViolation"], false);
    assert!(
        dynamic_wakes_skipped > 0 && dynamic_wakes_skipped < 16,
        "reach 3 must skip while dry then wake dynamically (skipped={dynamic_wakes_skipped})"
    );

    let broken_s9 = working_s9_dry
        .replace(
            "let own_live = water[r] > 0 || flight_w[r] > 0 || pore[r] > 0;",
            "let own_live = (i != 1 && water[r] > 0) || flight_w[r] > 0 || pore[r] > 0;",
        )
        .replace(
            "let up_live = has_u && (water[index_at(r, u)] > 0 || pore[index_at(r, u)] > 0);",
            "let up_live = false;",
        );
    let mut ref_w4 = 0i32;
    let mut ref_w1 = 0i32;
    verify_tiled(&mut w, &dry_eager_bytes, 4, &mut device, |tick, world| {
        if tick == 4 {
            ref_w1 = world.read_field::<i32>("water", 1)?;
            ref_w4 = world.read_field::<i32>("water", 4)?;
        }
        Ok(())
    })
    .unwrap();
    let mut broken_w4 = 0i32;
    let mut broken_w1 = 0i32;
    let broken_bytes = link(&mut w, &path, &broken_s9);
    verify_tiled(&mut w, &broken_bytes, 4, &mut device, |tick, world| {
        if tick == 4 {
            broken_w1 = world.read_field::<i32>("water", 1)?;
            broken_w4 = world.read_field::<i32>("water", 4)?;
        }
        Ok(())
    })
    .unwrap();
    assert!(
        ref_w4 > 0 && ref_w1 == 0 && broken_w4 == 0 && broken_w1 > 0,
        "stale S9 cone must stall pulse at reach 1 instead of reaching reach 4 (eager=({ref_w1},{ref_w4}), broken=({broken_w1},{broken_w4}))"
    );
}

#[test]
fn connected_basin_rejects_seam_loss_sediment_leak_energy_leak_and_replay() {
    let mut w = worker();
    let mut device = None;
    let path = entry(BASIN_FILE);
    let base = std::fs::read_to_string(&path).unwrap();

    let seam_water_loss = base.replace(
        "let next_flight_w = flight_w[r] - rel_w + seam_in_w;",
        "let next_flight_w = flight_w[r] - rel_w;",
    );
    let seam_sed_loss = base.replace(
        "let next_flight_s = flight_s[r] - rel_s + seam_in_s;",
        "let next_flight_s = flight_s[r] - rel_s;",
    );
    let free_work = base.replace(
        "store kinetic_work[r] = kinetic_work[r] + Region__kinetic_share(w_step);",
        "store kinetic_work[r] = kinetic_work[r] + Region__kinetic_share(w_step) + 1;",
    );
    // Non-tautology negative control: dropping gravitational drop work (w_step = 0)
    // MUST trip true gravitational PE+KE+Heat conservation at tick 1!
    let dropped_pe_work = base.replace(
        "let w_step = direct_work + seam_work;",
        "let w_step = 0;",
    );
    let replay_ticket = base.replace(
        "let dup = Region__receipt(rel_w, ticket[r], next_paid, due[r], 1);",
        "let dup = Region__receipt(rel_w, ticket[r], paid[r], due[r], 1);",
    );

    for (label, mutated, steps, expected_laws) in [
        ("seam_water_loss", seam_water_loss, 12, vec!["basin_water_closed"]),
        ("seam_sed_loss", seam_sed_loss, 12, vec!["basin_sediment_closed"]),
        ("free_work", free_work, 2, vec!["basin_energy_closed"]),
        ("dropped_pe_work", dropped_pe_work, 2, vec!["basin_energy_closed"]),
        (
            "replay_ticket",
            replay_ticket,
            16,
            vec!["once_only", "basin_water_closed"],
        ),
    ] {
        assert_ne!(mutated, base, "mutant {label} must change source");
        let bytes = link(&mut w, &path, &mutated);
        let rep = verify_tiled(&mut w, &bytes, steps, &mut device, |_, _| Ok(())).unwrap();
        assert_eq!(rep["lawViolation"], true, "mutant {label} must trip law");
        assert_eq!(rep["hardwareExecuted"], true);
        for law in expected_laws {
            assert!(
                rep["lawMonitor"][law]["firstFailedStep"].is_number(),
                "mutant {label} must trip {law}: {}",
                rep["lawMonitor"]
            );
        }
    }
}

fn run_watershed_wasm(
    w: &mut OracleWorker,
    src: &str,
    ticks: usize,
) -> (Vec<u8>, BTreeMap<String, usize>) {
    let path = entry(WATERSHED_FILE);
    let linked = w.link_file(&path, src.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let wasm = w
        .request(Operation::Inspect, &linked.artifact, "wasm")
        .unwrap();
    assert!(wasm.accepted, "{}", wasm.metadata);
    let initial = World::load_checked(w, &linked.artifact).unwrap();
    let bytes = initial.state().to_vec();
    let mut vm = WrelaHost::with_layout(initial.manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, initial.manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(&bytes);
    let schema: serde_json::Value =
        serde_json::from_slice(vm.manifest().unwrap().canonical()).unwrap();
    let cols: BTreeMap<String, usize> = schema["columns"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|col| {
            let name = col["name"].as_str()?.strip_prefix("field.")?;
            Some((name.to_owned(), col["off"].as_u64().unwrap() as usize))
        })
        .collect();
    for _ in 0..ticks {
        vm.step_v2(1_000_000_000).unwrap();
    }
    (vm.state().to_vec(), cols)
}

fn check_watershed_totals(state: &[u8], cols: &BTreeMap<String, usize>) -> (i64, i64, usize) {
    let read = |name: &str, i: usize| -> i64 {
        let addr = cols[name] + i * 4;
        i64::from(i32::from_le_bytes(state[addr..addr + 4].try_into().unwrap()))
    };
    let mut total_water = 0i64;
    let mut total_energy = 0i64;
    let mut total_soil = 0i64;
    let mut wet_cells = 0usize;
    let mut downstream_water = 0i64;
    for i in 0..4096usize {
        let w = read("water", i);
        let p = read("pore", i);
        let v = read("vapour", i);
        let ice = read("ice", i);
        let bio = read("biomass", i);
        let h = read("heat", i);
        let soil = read("soil", i);
        let load = read("load", i);
        assert!(
            w >= 0 && p >= 0 && v >= 0 && ice >= 0 && bio >= 0 && h >= 0 && soil >= 0 && load >= 0,
            "negative watershed inventory at cell {i}"
        );
        total_water += w + p + v + ice + bio;
        total_energy += h + 16 * v - 4 * ice + 8 * bio;
        total_soil += soil + load;
        if w > 0 {
            wet_cells += 1;
        }
        if (i >> 6) > 25 {
            downstream_water += w;
        }
    }
    assert_eq!(total_water, 320 * 4096, "watershed water conservation broken");
    assert_eq!(total_energy, 7520 * 4096, "watershed energy conservation broken");
    assert_eq!(total_soil, 192 * 4096, "watershed soil+load sediment conservation broken");
    (downstream_water, total_soil, wet_cells)
}

#[test]
fn watershed_long_drought_pressure_carry_and_drainage_intervention() {
    let mut w = worker();
    let base = std::fs::read_to_string(entry(WATERSHED_FILE)).unwrap();

    // 1. Long-drought intervention (stop precipitation after epoch 12) comparing
    // active signed pressure carry vs zeroed pressure carry across 50 @deep epochs (3,200 ticks).
    let rain_line = "let falling = clamp(clamp(drops, 0, vapour[c]), 0, safe_room);";
    assert_eq!(base.matches(rain_line).count(), 1);
    let drought_carry = base.replace(
        rain_line,
        "let falling = if t >= 12 { 0 } else { clamp(clamp(drops, 0, vapour[c]), 0, safe_room) };",
    );
    let drought_no_carry = drought_carry.replace(",pressure[c],", ",0,");
    assert_ne!(drought_no_carry, drought_carry);

    let (st_carry, cols) = run_watershed_wasm(&mut w, &drought_carry, 3201);
    let (st_no_carry, _) = run_watershed_wasm(&mut w, &drought_no_carry, 3201);
    let (dw_carry, _, wet_carry) = check_watershed_totals(&st_carry, &cols);
    let (dw_no_carry, _, wet_no_carry) = check_watershed_totals(&st_no_carry, &cols);
    assert!(wet_carry > 0 && wet_no_carry > 0);
    assert_ne!(
        st_carry, st_no_carry,
        "signed pressure carry must causally change drought drainage state"
    );
    assert!(
        dw_carry != dw_no_carry || wet_carry != wet_no_carry,
        "pressure carry must alter drought surface water distribution (dw {dw_carry} vs {dw_no_carry}, wet {wet_carry} vs {wet_no_carry})"
    );

    // 2. Changed-drainage intervention: raising a 1 m (256-unit) rock dike across the
    // channel at z==20, x in 26..=38 alters downstream surface water while conserving
    // every water, soil+load sediment, and energy unit; sham edit preserves exact state.
    let floor_line = "let h = if t == 0 { Geo__floor_height(x,z,seed()) } else { rock[c] };";
    assert_eq!(base.matches(floor_line).count(), 1);
    let diked = base.replace(
        floor_line,
        "let h = if t == 0 { Geo__floor_height(x,z,seed()) + (if z == 20 && x >= 26 && x <= 38 { 256 } else { 0 }) } else { rock[c] };",
    );
    let sham = base.replace(
        floor_line,
        "let h = if t == 0 { Geo__floor_height(x,z,seed()) + 0 } else { rock[c] };",
    );
    let (st_open, _) = run_watershed_wasm(&mut w, &base, 1281);
    let (st_dike, _) = run_watershed_wasm(&mut w, &diked, 1281);
    let (st_sham, _) = run_watershed_wasm(&mut w, &sham, 1281);
    assert_eq!(st_open, st_sham, "sham drainage edit must preserve exact state");
    let (dw_open, _, _) = check_watershed_totals(&st_open, &cols);
    let (dw_dike, _, _) = check_watershed_totals(&st_dike, &cols);
    assert_ne!(
        dw_open, dw_dike,
        "raising upstream rock dike must causally alter downstream surface water ({dw_open} vs {dw_dike})"
    );
}
