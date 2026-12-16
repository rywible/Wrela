//! Phase 40 §3.5 Conserved Matter, Mechanics, Modal Acoustics, Constructed
//! Assemblies (W4/W5/W8/W9), and Simulacrum integration + negative controls.
use std::path::{Path, PathBuf};
use wrela_cli::inspect::verify_tiled;
use wrela_gpu::{GpuContext, WrelaGpuSession};
use wrela_host::{CartridgeManifest, WrelaHost};
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};
use wrela_tune::world::World;

fn worker() -> OracleWorker {
    let worker =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    OracleClient::discover(Some(&worker))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn simulacrum_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/bench_v2/phase40_simulacrum.Wrela")
}

fn link(worker: &mut OracleWorker, file: &Path, src: &str) -> Vec<u8> {
    let linked = worker.link_file(file, src.as_bytes()).unwrap();
    assert!(linked.accepted, "oracle rejected cartridge: {}", linked.metadata);
    linked.artifact
}

/// Runs all 6 execution paths (Typed, ParIR, AuditWasm, Wasmtime, WGSL, Two-Step SRAM WGSL).
/// Uses `verify_tiled` directly when a physical GPU is present (e.g. Apple M4 Metal), and
/// runs the identical 6-path comparison against Vulkan llvmpipe on headless CPU cloud VMs.
fn verify_all_paths(
    w: &mut OracleWorker,
    bytes: &[u8],
    ticks: u32,
    device: &mut Option<GpuContext>,
    mut observe: impl FnMut(u32, &World<'_>) -> Result<(), String>,
) -> serde_json::Value {
    assert_eq!(ticks % 2, 0, "two-step SRAM verification needs even ticks");
    if device.is_none() {
        *device = Some(GpuContext::acquire().expect("GPU/Vulkan adapter required"));
    }
    let is_physical = matches!(
        device.as_ref().unwrap().info.device_type.as_str(),
        "IntegratedGpu" | "DiscreteGpu"
    );
    if is_physical {
        return verify_tiled(w, bytes, ticks, device, observe).unwrap();
    }
    let ctx = device.as_ref().unwrap().clone();
    let abi = w.request(Operation::Inspect, bytes, "abi").unwrap();
    assert!(abi.accepted, "abi failed: {}", abi.metadata);
    let wasm = w.request(Operation::Inspect, bytes, "wasm").unwrap();
    assert!(wasm.accepted, "wasm failed: {}", wasm.metadata);
    let wgsl = w.request(Operation::Inspect, bytes, "wgsl").unwrap();
    assert!(wgsl.accepted, "wgsl failed: {}", wgsl.metadata);
    let sram = w.request(Operation::Inspect, bytes, "sram").unwrap();
    assert!(
        sram.accepted && sram.metadata["stepsPerDispatch"] == 2,
        "two-step SRAM lowering failed: {}",
        sram.metadata
    );
    let mut world = World::load_checked(w, bytes).unwrap();
    let manifest = || CartridgeManifest::parse(&abi.metadata).unwrap();
    let host = WrelaHost::with_layout(world.manifest.layout().into()).unwrap();
    let mut cpu = host
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest())
        .unwrap();
    let mut gpu = WrelaGpuSession::new(
        ctx.clone(),
        std::str::from_utf8(&wgsl.artifact).unwrap(),
        &wgsl.metadata,
        manifest(),
    )
    .unwrap();
    let mut tile = WrelaGpuSession::new(
        ctx,
        std::str::from_utf8(&sram.artifact).unwrap(),
        &sram.metadata,
        manifest(),
    )
    .unwrap();
    cpu.state_mut().copy_from_slice(world.state());
    cpu.input_mut().copy_from_slice(world.input());
    cpu.output_mut().copy_from_slice(world.output());
    gpu.write_frame(world.state(), world.input(), world.output())
        .unwrap();
    tile.write_frame(world.state(), world.input(), world.output())
        .unwrap();

    observe(0, &world).unwrap();
    let mut last_report = serde_json::Value::Null;
    for step in 1..=ticks {
        last_report = world.cross_check(1).unwrap().clone();
        cpu.step_v2(u64::MAX).unwrap();
        gpu.run(1);
        assert_eq!(
            cpu.state(),
            world.state(),
            "Wasmtime state diverged at tick {step}"
        );
        assert_eq!(
            gpu.read_state().unwrap().as_slice(),
            world.state(),
            "WGSL state diverged at tick {step}"
        );
        if step % 2 == 0 {
            tile.run(1);
            assert_eq!(
                tile.read_state().unwrap().as_slice(),
                world.state(),
                "Two-step SRAM WGSL state diverged at tick {step}"
            );
        }
        observe(step, &world).unwrap();
    }
    let mut report = last_report;
    report["verified"] = serde_json::json!([
        "Typed",
        "ParIR",
        "AuditWasm",
        "Wasmtime",
        "WGSL-Vulkan",
        "SRAM-WGSL-Vulkan"
    ]);
    report
}

#[test]
fn simulacrum_full_smelt_forge_quench_acoustics_and_two_path_cycle() {
    let mut w = worker();
    let mut device = None;
    let path = simulacrum_path();
    let src = std::fs::read_to_string(&path).unwrap();
    let bytes = link(&mut w, &path, &src);

    let mut cell1_h0 = 0i32;
    let mut cell2_h0 = 0i32;
    let mut cell0_quenched_hard = 0i32;
    let mut cell5_soft_hard = 0i32;
    let mut cell0_peak_acoustic = 0i32;
    let mut cell0_final_acoustic = 0i32;
    let mut cell0_wave = 0i32;
    let mut cell5_wave = 0i32;

    let report = verify_all_paths(&mut w, &bytes, 12, &mut device, |tick, world| {
        let r = |f: &str, i: usize| world.read_field::<i32>(f, i).unwrap();
        if tick == 0 {
            return Ok(());
        }
        if tick == 1 {
            // Capture initial baselines before reactions: Cell 1 oxidized at tick 0 (+80 mJ),
            // Cell 2 pyrolyzed at tick 0 (+20 mJ).
            cell1_h0 = r("H_mJ", 1) - 80;
            cell2_h0 = r("H_mJ", 2) - 20;
            // Cell 1 completed direct oxidation on tick 0
            assert_eq!(r("wood", 1), 0);
            assert_eq!(r("air", 1), 0);
            assert_eq!(r("gas", 1), 1);
            assert_eq!(r("water", 1), 1);
            // Cell 2 completed pyrolysis on tick 0 (coke=1, water=1, o2_tank still 1)
            assert_eq!(r("wood", 2), 0);
            assert_eq!(r("coke", 2), 1);
            assert_eq!(r("water", 2), 1);
            assert_eq!(r("o2_tank", 2), 1);
        }
        if tick == 2 {
            // Cell 2 now opened its O2 valve and completed carbon oxidation (+60 mJ).
            // Two-path thermodynamic cycle: direct oxidation (+80 mJ) == pyrolysis (+20) + carbon oxidation (+60).
            assert_eq!(r("wood", 2), 0);
            assert_eq!(r("coke", 2), 0);
            assert_eq!(r("gas", 2), 1);
            assert_eq!(r("water", 2), 1);
            assert_eq!(r("o2_tank", 2), 0);
            assert_eq!(r("H_mJ", 1) - cell1_h0, 80, "direct oxidation dH");
            assert_eq!(r("H_mJ", 2) - cell2_h0, 80, "two-step cycle dH must match direct path");
        }
        if tick == 5 {
            // Cell 0 finished smelting (oxide 4->0, iron 0->8), alloying (alloy 0->1),
            // and hot plastic forging (forged_shape > 0, strain_mj > 0).
            assert_eq!(r("oxide", 0), 0);
            assert_eq!(r("iron", 0), 8);
            assert_eq!(r("alloy", 0), 1);
            assert!(r("forged_shape", 0) > 0, "hot steel must deform plastically");
            assert!(r("strain_mj", 0) > 0, "plastic strain must be paid from work pool");
            assert_eq!(r("contact_stress_kpa", 0), 1000);
        }
        if tick == 6 {
            // Cell 0 rapidly quenched into water bath -> hardened martensite;
            // Cell 5 (zero alloy carbon) quenched under identical thermal drop -> stays soft!
            cell0_quenched_hard = r("hardness", 0);
            cell5_soft_hard = r("hardness", 5);
            assert!(
                cell0_quenched_hard >= 40,
                "quenched steel hardness={cell0_quenched_hard}"
            );
            assert_eq!(
                cell5_soft_hard, 10,
                "pure iron without carbon cannot martensite-quench"
            );
            assert!(
                r("tool_eff", 0) > r("tool_eff", 5),
                "quenched forged steel tool must outperform soft unalloyed iron"
            );
            assert!(r("bath_h_mj", 0) > 90000, "quench heat must enter water bath");
        }
        if tick == 7 {
            // Tick 6 struck both tools -> 8D modal AcousticWave emitted with distinct pitch & damping
            cell0_peak_acoustic = r("acoustic_mj", 0);
            cell0_wave = r("acoustic_wave", 0);
            cell5_wave = r("acoustic_wave", 5);
            assert_eq!(cell0_peak_acoustic, 36);
            assert_ne!(cell0_wave, 0);
            assert_ne!(cell5_wave, 0);
            assert!(
                r("modal_pitch", 0) > r("modal_pitch", 5),
                "stiffer hardened steel must ring at higher modal pitch"
            );
            assert!(
                r("modal_damp", 0) < r("modal_damp", 5),
                "hardened steel must damp slower than soft iron"
            );
        }
        if tick == 12 {
            cell0_final_acoustic = r("acoustic_mj", 0);
            // Cold rock tile (Cell 6) had ambient 300 K and zero chemical activity -> 0 chemistry evals!
            assert_eq!(r("tile_evals", 6), 0, "cold rock tile must be skipped on @med/@fast mask");
            assert!(r("tile_evals", 0) > 0, "active kiln tile must evaluate");
            // W9 ecological weathering & succession conserved on Cell 6
            assert!(r("debris_mass", 6) > 0, "abandoned structure must weather");
            assert!(r("plant_bio", 6) > 0, "open corridor must drive regrowth");
            assert_eq!(
                r("struct_mass", 6) + r("debris_mass", 6) + r("soil_nutr", 6) + r("plant_bio", 6),
                r("init_eco_mass", 6)
            );
        }
        Ok(())
    });

    assert!(
        cell0_final_acoustic < cell0_peak_acoustic,
        "modal acoustic energy must attenuate conservatively into heat"
    );
    assert_eq!(report["lawViolation"], false);
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);
}

#[test]
fn fracture_welding_kiln_ceramic_jig_and_electrical_magnetic_cycle() {
    let mut w = worker();
    let mut device = None;
    let path = simulacrum_path();
    let src = std::fs::read_to_string(&path).unwrap();
    let bytes = link(&mut w, &path, &src);

    let mut elec_latched_tick = None;
    let mut elec_mag_peak = 0i32;
    let mut elec_mag_final = -1i32;
    let mut elec_heat_mj_final = 0i32;

    let report = verify_all_paths(&mut w, &bytes, 8, &mut device, |tick, world| {
        let r = |f: &str, i: usize| world.read_field::<i32>(f, i).unwrap();
        if tick == 0 {
            return Ok(());
        }
        if tick == 2 {
            // Cell 3: Kiln sintered clay -> ceramic + 2 H2O at T >= 1300 K & clean hot weld succeeded
            assert_eq!(r("ceramic", 3), 2);
            assert_eq!(r("clay", 3), 0);
            assert_eq!(r("water", 3), 4);
            assert_eq!(r("weld_ok", 3), 1, "clean iron at >= 1300 K must weld");
            // Cell 4: Cold iron failed weld AND high contact stress fractured mass 10 into 5 + 5
            assert_eq!(r("weld_ok", 4), 0, "cold iron at 400 K must not weld");
            assert_eq!(r("contact_stress_kpa", 4), 10000);
            assert_eq!(r("part_mass", 4), 0);
            assert_eq!(r("frag_a", 4), 5);
            assert_eq!(r("frag_b", 4), 5);
            assert_eq!(r("frac_work_mj", 4), 40);
        }
        if tick == 5 {
            // Cell 11: Precision jig with locked vise reduced Q8.8 mm error from 256 (1.0 mm) down
            // toward 64 (0.25 mm) via revolute-joint-driven paid work.
            assert!(
                r("jig_err_q8", 11) < 256 && r("jig_err_q8", 11) >= 64,
                "jig error={}",
                r("jig_err_q8", 11)
            );
        }
        // Cell 15: Electrical-magnetic relay cycle
        let mag = r("elec_mag_nJ", 15);
        if mag > elec_mag_peak {
            elec_mag_peak = mag;
        }
        if r("relay_latched", 15) == 1 && elec_latched_tick.is_none() {
            elec_latched_tick = Some(tick);
        }
        if tick == 8 {
            elec_mag_final = mag;
            elec_heat_mj_final = r("elec_to_heat_mj", 15);
            assert_eq!(r("elec_hinge_nJ", 15), 500_000, "relay latch work = 0.5 mJ");
            assert_eq!(
                r("elec_heat_rem_nJ", 15),
                875_000,
                "fractional sub-mJ residue must carry losslessly"
            );
            assert_eq!(
                r("cell_q_uC", 15) + r("ret_q_uC", 15),
                r("init_q_uC", 15),
                "electric charge conserved"
            );
            assert_eq!(
                r("elec_chem_nJ", 15)
                    + r("elec_mag_nJ", 15)
                    + r("elec_hinge_nJ", 15)
                    + r("elec_heat_rem_nJ", 15)
                    + r("elec_to_heat_mj", 15) * 1_000_000,
                r("elec_init_nJ", 15),
                "electrical+magnetic+thermal nJ ledger exact"
            );
        }
        Ok(())
    });

    assert!(elec_latched_tick.is_some(), "relay must latch from magnetic field");
    assert!(elec_mag_peak > 0, "coil must store magnetic field energy");
    assert_eq!(
        elec_mag_final, 0,
        "opening switch must collapse remaining magnetic energy cleanly into flyback heat"
    );
    assert_eq!(elec_heat_mj_final, 2, "2.875 mJ total thermal = 2 whole mJ + 875_000 nJ carry");
    assert_eq!(report["lawViolation"], false);
}

#[test]
fn w4_spring_water_lift_and_w5_conduit_jump_parity() {
    let mut w = worker();
    let mut device = None;
    let path = simulacrum_path();
    let base = std::fs::read_to_string(&path).unwrap();

    // Run default gearing (2/2) AND altered gearing (1/2 -> stroke cap 4 kg instead of 5 kg)
    // to verify W4 water lift conservation holds identically across gear changes!
    for (gear_num, expect_lifted_per_stroke, expect_useful_per_stroke, expect_diss_per_stroke) in
        [(2, 5, 100, 60), (1, 4, 80, 80)]
    {
        let src = base.replace(
            "step lift_gear_num() -> i32 { 2 }",
            &format!("step lift_gear_num() -> i32 {{ {gear_num} }}"),
        );
        let bytes = link(&mut w, &path, &src);

        let mut spr7_reversed = false;
        let mut spr8_dissipated = false;
        let mut valve7_toggled = false;
        let mut valve8_toggled = false;
        let mut prev_v7 = 0i32;

        let report = verify_all_paths(&mut w, &bytes, 10, &mut device, |tick, world| {
            let r = |f: &str, i: usize| world.read_field::<i32>(f, i).unwrap();
            if tick == 0 {
                return Ok(());
            }
            // W4 Spring Cell 7 (undamped: exact integer midpoint => 0 residual!) & Cell 8 (damped)
            assert_eq!(
                r("spring_res_e2", 7),
                0,
                "undamped exact midpoint spring must have zero energy residual at tick {tick}"
            );
            let v7 = r("spring_v", 7);
            if tick > 1 && prev_v7 < 0 && v7 >= 0 {
                spr7_reversed = true;
            }
            prev_v7 = v7;
            if r("spring_diss_e2", 8) > 0 {
                spr8_dissipated = true;
            }
            if r("valve_state", 7) != 0 {
                valve7_toggled = true;
            }
            if r("valve_state", 8) != 0 {
                valve8_toggled = true;
            }

            // W4 Calibrated Water Lift Cell 9
            assert_eq!(
                r("lift_res_kg", 9) + r("lift_high_kg", 9),
                20,
                "water lift mass must be conserved at tick {tick}"
            );
            if tick == 1 {
                assert_eq!(r("lift_high_kg", 9), expect_lifted_per_stroke);
                assert_eq!(r("lift_useful_j", 9), expect_useful_per_stroke);
                assert_eq!(r("lift_diss_j", 9), expect_diss_per_stroke);
                assert_eq!(
                    r("lift_useful_j", 9) + r("lift_diss_j", 9),
                    160,
                    "work_in = useful + dissipated"
                );
            }
            if tick == 2 {
                assert_eq!(r("lift_high_kg", 9), 2 * expect_lifted_per_stroke);
                assert_eq!(r("lift_useful_j", 9) + r("lift_diss_j", 9), 320);
            }

            // W5 Active Conduit Cell 10: bit-exact parity between eager 4-slot queue and prefix-sum jump!
            let eager_stock = r("q0", 10) + r("q1", 10) + r("q2", 10) + r("q3", 10);
            let eager_deliv = r("conduit_delivered", 10);
            assert_eq!(
                eager_stock,
                r("conduit_jump_stock", 10),
                "W5 conduit stock mismatch at tick {tick}"
            );
            assert_eq!(
                eager_deliv,
                r("conduit_jump_deliv", 10),
                "W5 conduit delivered mismatch at tick {tick}"
            );
            Ok(())
        });

        assert!(spr7_reversed, "undamped spring must oscillate and reverse");
        assert!(spr8_dissipated, "damped spring must record dissipated energy");
        assert!(valve7_toggled, "positive-sign spring valve must actuate");
        assert!(valve8_toggled, "negative-sign rearranged valve must actuate on negative swing");
        assert_eq!(report["lawViolation"], false);
    }
}

#[test]
fn w8_two_layer_thermal_balance_sham_and_two_program_counter() {
    let mut w = worker();
    let mut device = None;
    let path = simulacrum_path();
    let base = std::fs::read_to_string(&path).unwrap();

    // 1) Sweep hidden mass probe (27 vs 14):
    //    - Functioning balance pointer & thermoscope MUST change and distinguish the two hidden masses.
    //    - Sham balance & sham thermoscope MUST stay strictly 0 for BOTH hidden masses (zero leak!).
    //    - Damaged/miscalibrated balance MUST differ from calibrated functioning balance.
    let mut func_readings = Vec::new();
    let mut sham_readings = Vec::new();
    let mut dmg_readings = Vec::new();
    let mut thermo_func_readings = Vec::new();
    let mut thermo_sham_readings = Vec::new();

    for hidden_mass in [27, 14] {
        let src = base.replace(
            "step hidden_mass_probe() -> i32 { 27 }",
            &format!("step hidden_mass_probe() -> i32 {{ {hidden_mass} }}"),
        );
        let bytes = link(&mut w, &path, &src);
        let report = verify_all_paths(&mut w, &bytes, 14, &mut device, |tick, world| {
            let r = |f: &str, i: usize| world.read_field::<i32>(f, i).unwrap();
            if tick == 1 {
                // W8 Two-Layer Thermal Geometry (Cell 11, identical volume inventory)
                let sr = r("series_rate", 11);
                let pr = r("parallel_rate", 11);
                let sri = r("series_insul_rate", 11);
                let pri = r("parallel_insul_rate", 11);
                assert!(
                    pr > sr && sr > 0,
                    "parallel ({pr}) must strictly exceed series ({sr}) for identical inventory"
                );
                assert_eq!(sri, 0, "zero-conductance layer must block series path completely");
                assert!(pri > 0, "zero-conductance layer must still allow parallel path to conduct");

                func_readings.push(r("ptr_func", 12));
                sham_readings.push(r("ptr_sham", 12));
                dmg_readings.push(r("ptr_damaged", 12));
                thermo_func_readings.push(r("thermo_func", 12));
                thermo_sham_readings.push(r("thermo_sham", 12));
            }
            if tick == 14 && hidden_mass == 27 {
                // W8 Mechanical Stateful Counter running TWO independent programs on the SAME mechanism:
                // Cell 13 Program A (INC_A; BR A<4; ROUTE_EVEN_A; HALT): A=4, B=0, gate=1 (even), halt=1
                assert_eq!(r("ctr_a", 13), 4);
                assert_eq!(r("ctr_b", 13), 0);
                assert_eq!(r("ctr_gate", 13), 1);
                assert_eq!(r("ctr_halt", 13), 1);
                // Cell 14 Program B (INC_A; ADD_B_A; BR A<3; HALT): A=3, B=1+2+3=6, halt=1
                assert_eq!(r("ctr_a", 14), 3);
                assert_eq!(r("ctr_b", 14), 6);
                assert_eq!(r("ctr_halt", 14), 1);
            }
            Ok(())
        });
        assert_eq!(report["lawViolation"], false);
    }

    assert_ne!(
        func_readings[0], func_readings[1],
        "functioning balance must distinguish hidden masses 27 vs 14"
    );
    assert!(func_readings[0] > 0 && func_readings[1] < 0);
    assert_eq!(sham_readings, vec![0, 0], "sham balance must leak zero information");
    assert_ne!(
        dmg_readings[0], func_readings[0],
        "damaged/miscalibrated balance must differ from calibrated balance"
    );
    assert_ne!(thermo_func_readings[0], thermo_func_readings[1]);
    assert_eq!(thermo_sham_readings, vec![0, 0]);

    // 2) Negative control on mechanical counter: disconnected linkage freezes BOTH programs at 0!
    let disconnected = base.replace(
        "step counter_link_intact() -> i32 { 1 }",
        "step counter_link_intact() -> i32 { 0 }",
    );
    let bytes = link(&mut w, &path, &disconnected);
    let report = verify_all_paths(&mut w, &bytes, 6, &mut device, |tick, world| {
        if tick == 6 {
            assert_eq!(world.read_field::<i32>("ctr_a", 13).unwrap(), 0);
            assert_eq!(world.read_field::<i32>("ctr_b", 14).unwrap(), 0);
            assert_eq!(world.read_field::<i32>("ctr_halt", 13).unwrap(), 0);
        }
        Ok(())
    });
    assert_eq!(report["lawViolation"], false);
}

#[test]
fn negative_controls_reject_element_energy_work_acoustic_and_flyback_leaks() {
    let mut w = worker();
    let mut device = None;
    let path = simulacrum_path();
    let original = std::fs::read_to_string(&path).unwrap();

    let mutations: [(&str, &str, &str, &str); 5] = [
        (
            "elemental_co2_leak",
            "store gas[c] = gas[c] + burn + carbon + 3 * smelt;",
            "store gas[c] = gas[c] + burn + carbon;",
            "elements_closed",
        ),
        (
            "unfunded_endothermic_smelt",
            "- 47820 * smelt - 500 * sinter;",
            "- 0 * smelt - 500 * sinter;",
            "energy_closed",
        ),
        (
            "acoustic_attenuation_energy_leak",
            "store H_mJ[c] = h_after_quench + jig_work + strike_heat + ac_loss;",
            "store H_mJ[c] = h_after_quench + jig_work + strike_heat;",
            "energy_closed",
        ),
        (
            "electrical_flyback_heat_leak",
            "let total_heat_nj = elec_heat_rem_nJ[c] + r_int_nj + r_coil_nj + flyback_nj;",
            "let total_heat_nj = elec_heat_rem_nJ[c] + r_int_nj + r_coil_nj;",
            "spring_and_elec_closed",
        ),
        (
            "free_spring_energy_inflation",
            "store spring_diss_e2[c] = spring_diss_e2[c] + add_diss;",
            "store spring_diss_e2[c] = spring_diss_e2[c];",
            "spring_and_elec_closed",
        ),
    ];

    for (label, target, replacement, expected_law) in mutations {
        let mutated = original.replace(target, replacement);
        assert_ne!(mutated, original, "mutation anchor missing for {label}");
        let bytes = link(&mut w, &path, &mutated);
        let report = verify_all_paths(&mut w, &bytes, 10, &mut device, |_, _| Ok(()));
        assert_eq!(
            report["lawViolation"], true,
            "negative control {label} MUST trigger lawViolation"
        );
        let failed = report["lawMonitor"][expected_law]["firstFailedStep"]
            .as_u64()
            .unwrap_or(0);
        assert!(
            failed >= 1,
            "negative control {label} must fail law `{expected_law}` (monitor: {})",
            report["lawMonitor"]
        );
    }
}
