//! Phase 40 sec 3.4: 2,048-branch Self-Organizing Tree & Pipe Model tests
//! (full 2,048-slot Wasmtime execution + 6-path Metal/SRAM causal interventions
//! for light occlusion, auxin apical dominance, phototropism, Pipe Model
//! coverage/monotonicity, exhausted pool rejection, self-pruning conservation,
//! and negative leak/invariant violation controls).
use super::*;
use std::collections::BTreeMap;
use wrela_host::WrelaHost;
use wrela_tune::world::World;

const BOTANY_FILE: &str = "phase40_botany.Wrela";

fn crop_botany_32(src: &str) -> String {
    let cropped = src
        .replace("index Branch = fin(2048);", "index Branch = fin(32);")
        .replace("step pool_lim() -> i32 { 2048 }", "step pool_lim() -> i32 { 32 }")
        .replace("clock deep = @64x;", "clock deep = @1x;");
    assert_ne!(cropped, src, "botany crop must transform cardinality and clock");
    cropped
}

fn manifest_columns(vm: &wrela_host::WrelaInstance) -> BTreeMap<String, usize> {
    let schema: serde_json::Value =
        serde_json::from_slice(vm.manifest().unwrap().canonical()).unwrap();
    schema["columns"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|col| {
            let name = col["name"].as_str()?.strip_prefix("field.")?;
            Some((name.to_owned(), col["off"].as_u64().unwrap() as usize))
        })
        .collect()
}

fn read_i32(state: &[u8], off: usize, i: usize) -> i32 {
    let addr = off + i * 4;
    i32::from_le_bytes(state[addr..addr + 4].try_into().unwrap())
}

#[test]
fn botany_2048_full_pool_growth_pipe_model_and_fast_export() {
    let mut w = worker();
    let path = entry(BOTANY_FILE);
    let src = std::fs::read_to_string(&path).unwrap();
    let linked = w.link_file(&path, src.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let wasm = w
        .request(Operation::Inspect, &linked.artifact, "wasm")
        .unwrap();
    assert!(wasm.accepted, "{}", wasm.metadata);
    let initial = World::load_checked(&mut w, &linked.artifact).unwrap();
    let bytes = initial.state().to_vec();
    let mut vm = WrelaHost::with_layout(initial.manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, initial.manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(&bytes);
    let cols = manifest_columns(&vm);

    // Run 1,601 ticks (26 @deep activations at ticks 1, 65, ..., 1601 + 1,601 @fast exports).
    let mut prev_area = vec![0i32; 2048];
    let mut init_water_total = None;
    let mut init_carbon_total = None;
    for t in 1..=1601 {
        vm.step_v2(1_000_000_000).unwrap();
        if (t - 1) % 64 != 0 && t != 2 {
            continue;
        }
        let state = vm.state();
        let mut water_sum = 0i64;
        let mut carbon_sum = 0i64;
        let mut active_count = 0usize;
        let mut exported_terms = 0usize;
        for i in 0..2048usize {
            let st = read_i32(state, cols["bud_state"], i);
            let area = read_i32(state, cols["area"], i);
            let local_a = read_i32(state, cols["local_area"], i);
            let water = read_i32(state, cols["water"], i);
            let sugar = read_i32(state, cols["sugar"], i);
            let soil = read_i32(state, cols["soil_water"], i);
            let cres = read_i32(state, cols["carbon_res"], i);
            let fw = read_i32(state, cols["fallen_water"], i);
            let fs = read_i32(state, cols["fallen_sugar"], i);
            let fwood = read_i32(state, cols["fallen_wood"], i);
            assert!(water >= 0 && sugar >= 0 && area >= 0 && soil >= 0 && cres >= 0);
            water_sum += i64::from(soil + water + sugar + area + fw + fs + fwood);
            carbon_sum += i64::from(cres + sugar + area + fs + fwood);
            let active = st == 1 || st == 2;
            if active {
                active_count += 1;
                // Surviving-area monotonicity across the full 2,048-slot pool.
                assert!(
                    area >= prev_area[i],
                    "area shrank on active branch {i} at tick {t}: {} < {}",
                    area,
                    prev_area[i]
                );
                // Pipe Model parent coverage across the full 2,048-slot pool.
                let li = 2 * i + 1;
                let ri = 2 * i + 2;
                let la = if li < 2048 {
                    read_i32(state, cols["area"], li)
                } else {
                    0
                };
                let ra = if ri < 2048 {
                    read_i32(state, cols["area"], ri)
                } else {
                    0
                };
                assert!(
                    area >= local_a + la + ra,
                    "pipe coverage violated at node {i} tick {t}: {area} < {local_a} + {la} + {ra}"
                );
            }
            if t == 2 && st == 2 {
                // Fast-clock (20 Hz) hold export MUST reflect committed @deep terminal bud pose/meta!
                assert_eq!(
                    read_i32(state, cols["export_pos_x"], i),
                    read_i32(state, cols["pos_x"], i)
                );
                assert_eq!(
                    read_i32(state, cols["export_pos_y"], i),
                    read_i32(state, cols["pos_y"], i)
                );
                assert!(read_i32(state, cols["export_meta"], i) > 0);
                exported_terms += 1;
            }
            prev_area[i] = area;
        }
        if t == 1 {
            init_water_total = Some(water_sum);
            init_carbon_total = Some(carbon_sum);
            assert_eq!(water_sum, 562);
            assert_eq!(carbon_sum, 2048 * 128 + 22);
        } else {
            assert_eq!(Some(water_sum), init_water_total, "water drift at tick {t}");
            assert_eq!(
                Some(carbon_sum),
                init_carbon_total,
                "carbon drift at tick {t}"
            );
        }
        if t == 2 {
            assert!(exported_terms >= 1, "@fast export must publish terminal buds");
        }
        if t == 1601 {
            assert!(
                active_count >= 12,
                "full 2,048-branch pool must develop a multi-level crown (got {active_count} active)"
            );
            assert!(
                read_i32(state, cols["area"], 0) >= active_count as i32,
                "trunk pipe area must cover full crown"
            );
        }
    }
}

#[test]
fn botany_six_path_interventions_occlusion_auxin_phototropism_and_pool_cap() {
    let mut w = worker();
    let mut device = None;
    let path = entry(BOTANY_FILE);
    let base = crop_botany_32(&std::fs::read_to_string(&path).unwrap());

    // 1. Baseline 12-tick 6-path run (Typed, ParIR, Audited Wasm, Wasmtime, Metal, Tiled SRAM).
    let base_bytes = link(&mut w, &path, &base);
    let mut base_lateral_birth = 0i32;
    let mut base_leader_dir_x = 0i32;
    let mut base_leader_pos_x = 0i32;
    let mut base_active_end = 0usize;
    let base_report = verify_tiled(&mut w, &base_bytes, 12, &mut device, |tick, world| {
        if tick == 12 {
            base_lateral_birth = world.read_field::<i32>("birth_lo", 2)?;
            base_leader_dir_x = world.read_field::<i32>("dir_x", 1)?;
            base_leader_pos_x = world.read_field::<i32>("pos_x", 1)?;
            for i in 0..32 {
                let st = world.read_field::<i32>("bud_state", i)?;
                if st == 1 || st == 2 {
                    base_active_end += 1;
                }
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(base_report["lawViolation"], false);
    assert_eq!(base_report["hardwareExecuted"], true);
    assert_eq!(base_report["verified"].as_array().unwrap().len(), 6);
    assert!(base_active_end >= 6, "baseline must grow >= 6 branches");
    assert_eq!(
        base_lateral_birth, 2,
        "apical dominance must suppress lateral bud b=2 on epoch 1 and release it on epoch 2"
    );
    assert!(base_leader_dir_x > 0 && base_leader_pos_x > 0, "positive +X light grad steers +X");

    // 2. Auxin apical dominance intervention: raising apical_limit to 128 releases
    // lateral bud b=2 EARLIER; lowering apical_limit to 40 keeps b=2 suppressed longer!
    let unsuppressed = base.replace(
        "step apical_limit() -> i32 { Botany__apical_thresh() }",
        "step apical_limit() -> i32 { 128 }",
    );
    let strong_apical = base.replace(
        "step apical_limit() -> i32 { Botany__apical_thresh() }",
        "step apical_limit() -> i32 { 40 }",
    );
    let mut early_lateral_birth = 0i32;
    let mut late_lateral_birth = 0i32;
    for (src, out_birth) in [
        (&unsuppressed, &mut early_lateral_birth),
        (&strong_apical, &mut late_lateral_birth),
    ] {
        let bytes = link(&mut w, &path, src);
        let rep = verify_tiled(&mut w, &bytes, 12, &mut device, |tick, world| {
            if tick == 12 {
                *out_birth = world.read_field::<i32>("birth_lo", 2)?;
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(rep["lawViolation"], false);
        assert_eq!(rep["hardwareExecuted"], true);
    }
    assert_eq!(
        early_lateral_birth, 1,
        "disabling apical dominance must sprout lateral bud immediately on epoch 1 ({early_lateral_birth} < {base_lateral_birth})"
    );
    assert!(
        late_lateral_birth == 0 || late_lateral_birth > base_lateral_birth,
        "strong apical dominance (limit 40) must delay lateral bud b=2 strictly past epoch {base_lateral_birth} (got {late_lateral_birth})"
    );

    // 3. Phototropic gradient intervention: flipping light_grad_x from +1024 to -1024
    // reverses spawned leader direction and position onto the -X side!
    let neg_light = base.replace(
        "step light_grad_x() -> i32 { 1024 }",
        "step light_grad_x() -> i32 { -1024 }",
    );
    let neg_bytes = link(&mut w, &path, &neg_light);
    let mut neg_dir_x = 0i32;
    let mut neg_pos_x = 0i32;
    let neg_rep = verify_tiled(&mut w, &neg_bytes, 6, &mut device, |tick, world| {
        if tick == 6 {
            neg_dir_x = world.read_field::<i32>("dir_x", 1)?;
            neg_pos_x = world.read_field::<i32>("pos_x", 1)?;
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(neg_rep["lawViolation"], false);
    assert_eq!(neg_rep["hardwareExecuted"], true);
    assert_eq!(neg_dir_x, -base_leader_dir_x);
    assert_eq!(neg_pos_x, -base_leader_pos_x);

    // 4. Light occlusion + unmet-demand self-pruning intervention:
    // Allow leader b=1 to sprout for 4 epochs, then apply heavy shade (external_shade = 210)
    // so light drops below 24, unmet reaches PRUNE_TICKS=3, and b=1 self-prunes while
    // transferring 100% of its water, sugar, and wood into fallen_* with ZERO ledger drift!
    let shaded_after_sprout = base.replace(
        "Botany__canopy_light(sky_sun(), occluders, external_shade())",
        "Botany__canopy_light(sky_sun(), occluders, if epoch[b] >= 4 { 210 } else { 0 })",
    );
    assert_ne!(shaded_after_sprout, base);
    let shade_bytes = link(&mut w, &path, &shaded_after_sprout);
    let mut pruned_total = 0i32;
    let mut fallen_wood_total = 0i32;
    let mut fallen_water_total = 0i32;
    let shade_rep = verify_tiled(&mut w, &shade_bytes, 12, &mut device, |tick, world| {
        if tick == 12 {
            for i in 0..32 {
                pruned_total += world.read_field::<i32>("pruned_flag", i)?;
                fallen_wood_total += world.read_field::<i32>("fallen_wood", i)?;
                fallen_water_total += world.read_field::<i32>("fallen_water", i)?;
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(shade_rep["lawViolation"], false);
    assert_eq!(shade_rep["hardwareExecuted"], true);
    assert!(pruned_total >= 1, "heavy canopy shade must trigger self-pruning");
    assert!(fallen_wood_total >= 1 && fallen_water_total >= 1, "pruning must return wood & water to fallen reservoirs");

    // 5. Exhausted pool intervention: cap pool_lim to 4 branches -> spawn refuses atomically
    // once slots 0..3 fill, preserving Pipe Model parent coverage and exact conservation!
    let tiny_pool = base.replace(
        "step pool_lim() -> i32 { 32 }",
        "step pool_lim() -> i32 { 4 }",
    );
    let tiny_bytes = link(&mut w, &path, &tiny_pool);
    let mut tiny_active = 0usize;
    let tiny_rep = verify_tiled(&mut w, &tiny_bytes, 12, &mut device, |tick, world| {
        if tick == 12 {
            for i in 0..32 {
                let st = world.read_field::<i32>("bud_state", i)?;
                if st == 1 || st == 2 {
                    assert!(i < 4, "exhausted pool must never activate slot >= 4");
                    tiny_active += 1;
                }
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(tiny_rep["lawViolation"], false);
    assert_eq!(tiny_rep["hardwareExecuted"], true);
    assert_eq!(tiny_active, 4, "tiny pool must saturate at 4 branches without violation");
}

#[test]
fn botany_rejects_prune_leaks_and_pipe_model_violations() {
    let mut w = worker();
    let mut device = None;
    let path = entry(BOTANY_FILE);
    let base = crop_botany_32(&std::fs::read_to_string(&path).unwrap());
    let shaded = base.replace(
        "Botany__canopy_light(sky_sun(), occluders, external_shade())",
        "Botany__canopy_light(sky_sun(), occluders, if epoch[b] >= 4 { 210 } else { 0 })",
    );

    // 1. Omitting fallen_water credit on prune MUST fail `water_closed`.
    let water_leak = shaded.replace(
        "store fallen_water[b] = fallen_water[b] + (if do_prune { water[b] } else { 0 });",
        "store fallen_water[b] = fallen_water[b];",
    );
    // 2. Omitting fallen_wood credit on prune MUST fail BOTH `water_closed` and `carbon_closed`.
    let wood_leak = shaded.replace(
        "store fallen_wood[b] = fallen_wood[b] + (if do_prune { area[b] } else { 0 });",
        "store fallen_wood[b] = fallen_wood[b];",
    );
    // 3. Bypassing Pipe Model headroom before leader spawn MUST fail `pipe_coverage`.
    let pipe_break = base
        .replace("let grow_one = live &&", "let grow_one = false && live &&")
        .replace("headroom >= 1 && sugar[b] >= ss + 2", "headroom >= -99 && sugar[b] >= ss + 2");
    // 4. Shrinking active branch area MUST fail `area_monotone` at tick 1.
    let shrink_area = base.replace(
        "store area[b] = area[b] + thicken_d[b];",
        "store area[b] = if area[b] > 0 { area[b] - 1 } else { 0 };",
    );

    for (label, mutated, steps, expected_laws) in [
        ("prune_water_leak", water_leak, 12, vec!["water_closed"]),
        (
            "prune_wood_leak",
            wood_leak,
            12,
            vec!["water_closed", "carbon_closed"],
        ),
        ("pipe_coverage_break", pipe_break, 4, vec!["pipe_coverage"]),
        ("area_monotone_break", shrink_area, 2, vec!["area_monotone"]),
    ] {
        assert_ne!(mutated, base, "mutant {label} must alter source");
        let bytes = link(&mut w, &path, &mutated);
        let rep = verify_tiled(&mut w, &bytes, steps, &mut device, |_, _| Ok(())).unwrap();
        assert_eq!(rep["lawViolation"], true, "mutant {label} must fail a law");
        assert_eq!(rep["hardwareExecuted"], true);
        for law in expected_laws {
            assert!(
                rep["lawMonitor"][law]["firstFailedStep"].is_number(),
                "mutant {label} must trip law {law}: {}",
                rep["lawMonitor"]
            );
        }
    }
}
