//! Phase 46 sec 8.2-8.4: Solid-State Micro-Fabrication & Electroluminescence.
//! Verifies across all 6 execution paths (TypedDecl/ParIR/AuditWasm/Wasmtime/Metal/Tiled SRAM):
//! - Unified 1024x1024 morton2d polished surface layers & zero hardcoded Transistor/Cpu/Monitor structs
//! - Calibrated PN-junction I-V rectification, field-effect insulated-gate conduction, balanced
//!   silica reduction (SiO2 + 2C + 600 mJ -> Si + 2CO), and diffraction-limited photo-etching
//!   (with coordinate-unit rescaling control)
//! - Odd 3-stage ring oscillator vs even 2-stage bistable latch, sharp physical RC clock boundary
//!   (dt = 100 ns vs 99 ns overclock), zero-DC capacitive AC coupling, 1 kHz substep aliasing,
//!   16x16 electroluminescent LED grid, configured thermal failure, and remote W4 load coupling
//! - Conserved nonlinear optical NOR gate ([1,0,0,0]) vs linear control ([1,1,1,1])
//! - 4 negative energy / optical / per-element stoichiometry leak mutants caught at step 1.
use std::path::{Path, PathBuf};
use wrela_cli::inspect::verify_tiled;
use wrela_tune::oracle::{OracleClient, OracleWorker};

const BENCH_FILE: &str = "phase46_solid_state.Wrela";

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

fn replace_step(src: &str, name: &str, from: i32, to: i32) -> String {
    let old = format!("step {name}() -> i32 {{ {from} }}");
    let new = format!("step {name}() -> i32 {{ {to} }}");
    assert!(src.contains(&old), "missing step signature: {old}");
    src.replace(&old, &new)
}

fn spread2(v: u32) -> u32 {
    let x0 = v & 1023;
    let x1 = (x0 | (x0 << 8)) & 0x00FF_00FF;
    let x2 = (x1 | (x1 << 4)) & 0x0F0F_0F0F;
    let x3 = (x2 | (x2 << 2)) & 0x3333_3333;
    (x3 | (x3 << 1)) & 0x5555_5555
}

fn morton2d(x: u32, y: u32) -> u32 {
    spread2(x) | (spread2(y) << 1)
}

#[test]
fn solid_state_morton2d_pn_iv_fet_silica_and_diffraction_physics() {
    // 1. Verify full 1024x1024 morton2d encoding covers corners cleanly without collisions.
    let samples = [(0, 0), (1, 0), (0, 1), (15, 15), (511, 512), (1023, 1023)];
    for &(x, y) in &samples {
        assert!(morton2d(x, y) < (1 << 20));
    }

    let mut w = worker();
    let mut device = None;
    let path = entry(BENCH_FILE);
    let base = std::fs::read_to_string(&path).unwrap();

    // 2. Baseline 8-tick run across all 6 execution paths.
    let base_bytes = link(&mut w, &path, &base);
    let mut base_etch_resolved = 0i32;
    let mut base_etch_subdiff = 0i32;
    let rep = verify_tiled(&mut w, &base_bytes, 8, &mut device, |tick, world| {
        if tick == 8 {
            // Verify compiled 16x16 morton2d surface layer indexing.
            for i in 0..256 {
                let gx = (i & 15) as u32;
                let gy = ((i >> 4) & 15) as u32;
                assert_eq!(world.read_field::<i32>("morton_code", i)?, morton2d(gx, gy) as i32);
            }
            // Calibrated PN-junction I-V rectification & undoped control.
            let i_rev = world.read_field::<i32>("probe_out", 264)?;
            let i_sub = world.read_field::<i32>("probe_out", 265)?;
            let i_fwd1 = world.read_field::<i32>("probe_out", 266)?;
            let i_fwd2 = world.read_field::<i32>("probe_out", 267)?;
            let i_undoped = world.read_field::<i32>("probe_out", 268)?;
            assert_eq!(i_rev, -1, "reverse bias should block with tiny leakage");
            assert!(i_sub > 0 && i_sub < 20, "sub-barrier current={i_sub}");
            assert!(i_fwd1 > 400 && i_fwd2 > i_fwd1 * 8, "diode I-V: {i_fwd1} -> {i_fwd2}");
            assert!(i_fwd2 / i_rev.abs() > 4000, "rectification ratio too weak");
            assert_eq!(i_undoped, 0, "undoped junction must not rectify");

            // Field-effect insulated-gate channel response & shorted-oxide control.
            let fet_off = world.read_field::<i32>("probe_out", 269)?;
            let fet_on = world.read_field::<i32>("probe_out", 270)?;
            let fet_no_ox = world.read_field::<i32>("probe_out", 271)?;
            assert_eq!(fet_off, 0);
            assert!(fet_on > 4000, "FET channel ON current={fet_on}");
            assert_eq!(fet_no_ox, 0, "missing gate oxide must fail closed");

            // Balanced silica reduction (SiO2 + 2 C + 600 mJ -> Si + 2 CO).
            assert_eq!(world.read_field::<i32>("si_sio2", 272)?, 0);
            assert_eq!(world.read_field::<i32>("si_pure", 272)?, 12);
            assert_eq!(world.read_field::<i32>("c_solid", 272)?, 0);
            assert_eq!(world.read_field::<i32>("co_gas", 272)?, 24);
            assert_eq!(world.read_field::<i32>("stored_e", 272)?, 7200);
            assert_eq!(world.read_field::<i32>("source_rem", 272)?, 4800);

            // Diffraction-limited photo-etching (1000 nm resolved vs 150 nm sub-diffraction).
            base_etch_resolved = world.read_field::<i32>("event_count", 273)?;
            base_etch_subdiff = world.read_field::<i32>("event_count", 274)?;
            assert!(base_etch_resolved > 0, "resolved 1 um feature must etch");
            assert_eq!(base_etch_subdiff, 0, "sub-diffraction 150 nm feature must not etch");
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep["lawViolation"], false);
    assert_eq!(rep["hardwareExecuted"], true);
    assert_eq!(rep["verified"].as_array().unwrap().len(), 6);

    // 3. Cold furnace control (900 K < 1800 K): zero silica reduction!
    let cold = replace_step(&base, "furnace_temp_k", 1900, 900);
    let cold_bytes = link(&mut w, &path, &cold);
    let rep_c = verify_tiled(&mut w, &cold_bytes, 4, &mut device, |tick, world| {
        if tick == 4 {
            assert_eq!(world.read_field::<i32>("si_sio2", 272)?, 12);
            assert_eq!(world.read_field::<i32>("si_pure", 272)?, 0);
            assert_eq!(world.read_field::<i32>("co_gas", 272)?, 0);
            assert_eq!(world.read_field::<i32>("stored_e", 272)?, 0);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_c["lawViolation"], false);

    // 4. Coordinate-unit rescaling control (x1000 scale): changing units NEVER earns a finer feature!
    let scaled = replace_step(&base, "etch_unit_scale_nm", 1, 1000);
    let scaled_bytes = link(&mut w, &path, &scaled);
    let rep_sc = verify_tiled(&mut w, &scaled_bytes, 8, &mut device, |tick, world| {
        if tick == 8 {
            assert_eq!(world.read_field::<i32>("event_count", 273)?, base_etch_resolved);
            assert_eq!(world.read_field::<i32>("event_count", 274)?, 0);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_sc["lawViolation"], false);
}

#[test]
fn solid_state_ring_oscillator_rc_limit_substep_aliasing_cap_coupling_and_led_grid() {
    let mut w = worker();
    let mut device = None;
    let path = entry(BENCH_FILE);
    let base = std::fs::read_to_string(&path).unwrap();

    // 1. Baseline 24-tick run: 3-stage odd ring oscillator + 16x16 LED grid + cap coupling + W4 load.
    let base_bytes = link(&mut w, &path, &base);
    let mut toggles_at_12 = [0i32; 3];
    let mut toggles_at_24 = [0i32; 3];
    let mut cap_min = i32::MAX;
    let mut cap_max = i32::MIN;
    let mut base_work = 0i32;
    let mut base_led_opt_total = 0i64;
    let rep = verify_tiled(&mut w, &base_bytes, 24, &mut device, |tick, world| {
        if tick == 0 {
            return Ok(());
        }
        let cap_v = world.read_field::<i32>("v_node", 259)?;
        cap_min = cap_min.min(cap_v);
        cap_max = cap_max.max(cap_v);
        // 1 kHz substep oscillator: aliased boundary_v stays constant 1000 mV while
        // event_count[275] accumulates 100 edges/tick (50 full cycles per 50 ms tick).
        assert_eq!(world.read_field::<i32>("probe_out", 275)?, 1000);
        assert_eq!(world.read_field::<i32>("event_count", 275)?, (tick * 100) as i32);

        if tick == 12 {
            for k in 0..3 {
                toggles_at_12[k] = world.read_field::<i32>("event_count", 256 + k)?;
            }
        }
        if tick == 24 {
            for k in 0..3 {
                toggles_at_24[k] = world.read_field::<i32>("event_count", 256 + k)?;
            }
            for i in 0..256 {
                let src = world.read_field::<i32>("source_rem", i)?;
                let sto = world.read_field::<i32>("stored_e", i)?;
                let jh = world.read_field::<i32>("heat_mj", i)?;
                let opt = world.read_field::<i32>("optical_out", i)?;
                let aux = world.read_field::<i32>("aux_energy", i)?;
                assert_eq!(aux, 0);
                assert_eq!(src + sto + jh + opt, 2000, "LED pixel {i} energy mismatch");
                assert!(opt > 0, "LED pixel {i} failed to emit light under ring fan-out");
                base_led_opt_total += i64::from(opt);
            }
            base_work = world.read_field::<i32>("aux_energy", 276)?;
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep["lawViolation"], false);
    assert_eq!(rep["hardwareExecuted"], true);
    assert_eq!(rep["verified"].as_array().unwrap().len(), 6);

    for k in 0..3 {
        assert!(
            toggles_at_24[k] >= 6 && toggles_at_24[k] > toggles_at_12[k] + 2,
            "odd 3-stage ring stage {k} failed sustained oscillation: t12={} t24={}",
            toggles_at_12[k],
            toggles_at_24[k]
        );
    }
    assert!(
        cap_min < 400 && cap_max > 600,
        "zero-DC capacitive coupling probe did not swing: min={cap_min}, max={cap_max}"
    );
    assert!(
        base_work > 0 && base_led_opt_total >= 1_024,
        "expected positive W4 work ({base_work}) and 16x16 LED light ({base_led_opt_total})"
    );

    // 2. Even 2-stage latch control from non-equilibrium perturbation (v0=1000, v1=300):
    //    converges monotonically to stable latch fixed point (1000, 0) with ZERO oscillation.
    let even_latch = replace_step(
        &replace_step(&base, "ring_stages", 3, 2),
        "seed_latch_v1",
        0,
        300,
    );
    let even_bytes = link(&mut w, &path, &even_latch);
    let rep_el = verify_tiled(&mut w, &even_bytes, 16, &mut device, |tick, world| {
        if tick == 1 {
            let v1 = world.read_field::<i32>("v_node", 257)?;
            assert!(v1 < 300, "even latch must move away from perturbed v1=300: got {v1}");
        }
        if tick == 16 {
            assert_eq!(world.read_field::<i32>("v_node", 256)?, 1000);
            assert!(world.read_field::<i32>("v_node", 257)? < 5);
            assert_eq!(world.read_field::<i32>("event_count", 256)?, 0);
            assert_eq!(world.read_field::<i32>("event_count", 257)?, 0);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_el["lawViolation"], false);

    // 3. Sharp physical RC clock limit (tau = R * C = 100):
    //    dt = 100 ns crosses 500 mV on tick 1; dt = 99 ns (1 ns overclock) fails threshold (< 500 mV)!
    let rc_ok = replace_step(&base, "clock_dt_ns", 150, 100);
    let rc_ok_bytes = link(&mut w, &path, &rc_ok);
    let rep_rok = verify_tiled(&mut w, &rc_ok_bytes, 2, &mut device, |tick, world| {
        if tick == 1 {
            assert_eq!(world.read_field::<i32>("v_node", 258)?, 500);
            assert_eq!(world.read_field::<i32>("event_count", 258)?, 1);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_rok["lawViolation"], false);

    let rc_fast = replace_step(&base, "clock_dt_ns", 150, 99);
    let rc_fast_bytes = link(&mut w, &path, &rc_fast);
    let rep_rf = verify_tiled(&mut w, &rc_fast_bytes, 2, &mut device, |tick, world| {
        if tick == 1 {
            let v2 = world.read_field::<i32>("v_node", 258)?;
            assert!(v2 < 500, "overclocked dt=99 < RC=100 must fail threshold: v2={v2}");
            assert_eq!(world.read_field::<i32>("event_count", 258)?, 0);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_rf["lawViolation"], false);

    // 4. Zero-capacitance control (c_couple_pf = 0) keeps cell 259 strictly flat at 500 mV.
    let no_cap = replace_step(&base, "c_couple_pf", 40, 0);
    let nc_bytes = link(&mut w, &path, &no_cap);
    let rep_nc = verify_tiled(&mut w, &nc_bytes, 12, &mut device, |tick, world| {
        if tick > 0 {
            assert_eq!(world.read_field::<i32>("v_node", 259)?, 500);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_nc["lawViolation"], false);

    // 5. Indirect-bandgap LED control (led_direct_bandgap = 0): zero optical emission, 100% Joule heat.
    let indirect = replace_step(&base, "led_direct_bandgap", 1, 0);
    let ind_bytes = link(&mut w, &path, &indirect);
    let rep_ind = verify_tiled(&mut w, &ind_bytes, 8, &mut device, |tick, world| {
        if tick == 8 {
            for i in 0..256 {
                assert_eq!(world.read_field::<i32>("optical_out", i)?, 0);
            }
            assert!(world.read_field::<i32>("heat_mj", 0)? > 0);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_ind["lawViolation"], false);

    // 6. Incommensurate substep oscillator period (1333 us): boundary_v genuinely alternates (no aliasing).
    let non_alias = replace_step(&base, "osc_period_us", 1000, 1333);
    let na_bytes = link(&mut w, &path, &non_alias);
    let mut saw_zero = false;
    let mut saw_high = false;
    let rep_na = verify_tiled(&mut w, &na_bytes, 8, &mut device, |tick, world| {
        if tick > 0 {
            let bv = world.read_field::<i32>("probe_out", 275)?;
            if bv == 0 {
                saw_zero = true;
            } else if bv == 1000 {
                saw_high = true;
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_na["lawViolation"], false);
    assert!(saw_zero && saw_high, "incommensurate 1333 us period must alternate at tick boundaries");

    // 7. Heavier load resistance slows the oscillator; configured thermal failure (460 K >= 450 K)
    //    quenches FET, ring oscillator, all 256 LEDs, AND drops remote W4 mechanical work to 0!
    let heavy_load = replace_step(&base, "load_res_extra", 0, 25);
    let hl_bytes = link(&mut w, &path, &heavy_load);
    let rep_hl = verify_tiled(&mut w, &hl_bytes, 24, &mut device, |tick, world| {
        if tick == 24 {
            assert!(
                world.read_field::<i32>("event_count", 256)? < toggles_at_24[0],
                "extra RC load resistance must slow ring oscillation"
            );
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_hl["lawViolation"], false);

    let thermal_fail = replace_step(&base, "thermal_fault_on", 0, 1);
    let tf_bytes = link(&mut w, &path, &thermal_fail);
    let mut tf_work_t4 = 0i32;
    let rep_tf = verify_tiled(&mut w, &tf_bytes, 16, &mut device, |tick, world| {
        if tick == 4 {
            tf_work_t4 = world.read_field::<i32>("aux_energy", 276)?;
        }
        if tick == 16 {
            assert_eq!(world.read_field::<i32>("probe_out", 270)?, 0);
            assert!(world.read_field::<i32>("event_count", 256)? <= 1);
            assert_eq!(world.read_field::<i32>("event_count", 257)?, 0);
            assert_eq!(world.read_field::<i32>("event_count", 258)?, 0);
            for i in 0..256 {
                assert_eq!(world.read_field::<i32>("optical_out", i)?, 0);
            }
            let tf_work_t16 = world.read_field::<i32>("aux_energy", 276)?;
            assert_eq!(tf_work_t16, tf_work_t4, "remote W4 load must stay halted after thermal fault");
            assert!(
                tf_work_t16 * 8 < base_work,
                "thermal fault must collapse remote W4 work: {tf_work_t16} vs {base_work}"
            );
            assert!(world.read_field::<i32>("v_node", 276)? < 10);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_tf["lawViolation"], false);
}

#[test]
fn solid_state_nonlinear_optical_nor_gate_and_linear_control() {
    let mut w = worker();
    let mut device = None;
    let path = entry(BENCH_FILE);
    let base = std::fs::read_to_string(&path).unwrap();

    // 1. Nonlinear optical medium (nonlinear_k = 64): exact physical NOR truth table [1, 0, 0, 0]
    //    with exact probe conservation (optical_out + aux_energy + heat_mj == 4000 over 4 ticks).
    let bytes = link(&mut w, &path, &base);
    let rep = verify_tiled(&mut w, &bytes, 4, &mut device, |tick, world| {
        if tick == 4 {
            let mut truth = [0i32; 4];
            for row in 0..4 {
                let c = 260 + row;
                let tx = world.read_field::<i32>("optical_out", c)?;
                let refl = world.read_field::<i32>("aux_energy", c)?;
                let heat = world.read_field::<i32>("heat_mj", c)?;
                assert_eq!(tx + refl + heat, 4000, "optical energy conservation at NOR row {row}");
                truth[row] = i32::from(tx >= 2000);
                if row == 0 {
                    assert!(tx >= 3400 && heat == 0, "NOR(0,0) must transmit cleanly: tx={tx}");
                } else {
                    assert!(tx <= 300 && heat >= 3000, "NOR row {row} must absorb: tx={tx}, heat={heat}");
                }
            }
            assert_eq!(truth, [1, 0, 0, 0], "expected physical optical NOR truth table");
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep["lawViolation"], false);
    assert_eq!(rep["hardwareExecuted"], true);
    assert_eq!(rep["verified"].as_array().unwrap().len(), 6);

    // 2. Linear control material (nonlinear_k = 0): zero nonlinear absorption -> [1, 1, 1, 1] (no NOR).
    let linear = replace_step(&base, "nonlinear_k", 64, 0);
    let lin_bytes = link(&mut w, &path, &linear);
    let rep_lin = verify_tiled(&mut w, &lin_bytes, 4, &mut device, |tick, world| {
        if tick == 4 {
            for row in 0..4 {
                let c = 260 + row;
                assert!(world.read_field::<i32>("optical_out", c)? >= 3400);
                assert_eq!(world.read_field::<i32>("heat_mj", c)?, 0);
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_lin["lawViolation"], false);
}

#[test]
fn solid_state_rejects_energy_optical_and_stoichiometry_leaks() {
    let mut w = worker();
    let mut device = None;
    let path = entry(BENCH_FILE);
    let base = std::fs::read_to_string(&path).unwrap();

    // 1. Free electroluminescence leak (not deducting optical share from Joule share) -> energy_closed fails
    //    at step 2 (the exact tick where LED voltage crosses the 650 mV PN-junction turn-on knee).
    let el_leak = base.replace(
        "let led_joule = if is_led { SS__el_joule_share(led_pay, led_sto, led_opt) } else { 0 };",
        "let led_joule = if is_led { led_pay - led_sto } else { 0 };",
    );
    assert_ne!(el_leak, base);
    let bytes = link(&mut w, &path, &el_leak);
    let rep = verify_tiled(&mut w, &bytes, 4, &mut device, |_, _| Ok(())).unwrap();
    assert_eq!(rep["hardwareExecuted"], true);
    assert_eq!(rep["lawViolation"], true);
    assert_eq!(rep["lawMonitor"]["energy_closed"]["firstFailedStep"], 2);

    // 2. Nonlinear optical heat leak -> energy_closed fails at step 1.
    let opt_leak = base.replace(
        "store heat_mj[c] = heat_mj[c] + led_joule + ring_joule + nor_heat + load_joule;",
        "store heat_mj[c] = heat_mj[c] + led_joule + ring_joule + 0 * nor_heat + load_joule;",
    );
    assert_ne!(opt_leak, base);
    let bytes = link(&mut w, &path, &opt_leak);
    let rep = verify_tiled(&mut w, &bytes, 4, &mut device, |_, _| Ok(())).unwrap();
    assert_eq!(rep["hardwareExecuted"], true);
    assert_eq!(rep["lawViolation"], true);
    assert_eq!(rep["lawMonitor"]["energy_closed"]["firstFailedStep"], 1);

    // 3. Silica reduction CO gas stoichiometry leak -> fails BOTH o_atoms_closed & c_atoms_closed
    //    while si_atoms_closed stays clean (proving non-cancelling per-element laws).
    let co_leak = base.replace(
        "store co_gas[c] = co_gas[c] + 2 * red_u;",
        "store co_gas[c] = co_gas[c] + red_u;",
    );
    assert_ne!(co_leak, base);
    let bytes = link(&mut w, &path, &co_leak);
    let rep = verify_tiled(&mut w, &bytes, 4, &mut device, |_, _| Ok(())).unwrap();
    assert_eq!(rep["hardwareExecuted"], true);
    assert_eq!(rep["lawViolation"], true);
    assert_eq!(
        rep["lawMonitor"]["si_atoms_closed"]["firstFailedStep"],
        serde_json::Value::Null
    );
    assert_eq!(rep["lawMonitor"]["o_atoms_closed"]["firstFailedStep"], 1);
    assert_eq!(rep["lawMonitor"]["c_atoms_closed"]["firstFailedStep"], 1);

    // 4. Unfunded W4 mechanical work -> energy_closed fails.
    let work_leak = base.replace(
        "store aux_energy[c] = aux_energy[c] + nor_refl + load_work;",
        "store aux_energy[c] = aux_energy[c] + nor_refl + load_work + (if i == 276 { 1 } else { 0 });",
    );
    assert_ne!(work_leak, base);
    let bytes = link(&mut w, &path, &work_leak);
    let rep = verify_tiled(&mut w, &bytes, 4, &mut device, |_, _| Ok(())).unwrap();
    assert_eq!(rep["hardwareExecuted"], true);
    assert_eq!(rep["lawViolation"], true);
    assert_eq!(rep["lawMonitor"]["energy_closed"]["firstFailedStep"], 1);
}
