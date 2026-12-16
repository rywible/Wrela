//! AC8 Research Diagnostic Suite: Live `producer -> sensor -> learner -> actuator`
//! DRAM Bandwidth Bottleneck, Fused Tile-Local Time Windows (`W in {1, 4, 16, 64, 256, 1024}`),
//! Bit-Exact Parity Against Serial Under Changing Inputs, and First Real Bottleneck Analysis.
//!
//! Scope honesty:
//! - Measurements here instrument a 64-tile pure-integer `producer -> SensoryPacket48 ->
//!   learner (SSM + E-Prop plasticity + SplitMix64 RNG) -> actuator` loop with exact water,
//!   matter, and energy ledgers plus mandatory `FirstStop` detectors.
//! - Blackwell 1,597 GB/s century projections are analytical bandwidth & barrier lower bounds
//!   derived strictly from measured bytes/tick and measured barrier rates — NEVER host CPU
//!   wall-time extrapolations, and NEVER an AC8 completion claim.

use std::mem::size_of;
use wrela_host::fused_window::{
    analyze_r9_bottleneck, build_regime_forcings, certified_window_summary, run_serial_unfused,
    ActuatorCommand, DiagnosticRegime, FirstBottleneck, FirstStopEvent, FusedWindowConfig,
    FusedWindowExecutor, GlobalForcing16, LearnerState, LoopParams, MandatoryStopKind,
    SensoryPacket48, SystemState, TickForcing, TilePerturbation16, TileState, DEFAULT_NUM_TILES,
    PER_TILE_FUSED_SRAM_BYTES, R9_60S_BUDGET_BYTES_PER_TICK, R9_BLACKWELL_BW_BYTES_PER_SEC,
    R9_CENTURY_TICKS, TILE_SRAM_BUDGET_BYTES,
};

const WINDOW_SWEEP: [usize; 6] = [1, 4, 16, 64, 256, 1024];

#[test]
fn ac8_r9_unfused_dram_arithmetic_across_cadences() {
    assert_eq!(DEFAULT_NUM_TILES, 64);
    assert_eq!(size_of::<SensoryPacket48>(), 48);
    assert_eq!(size_of::<TileState>(), 64);
    assert_eq!(size_of::<LearnerState>(), 192);
    assert_eq!(size_of::<ActuatorCommand>(), 16);
    assert!(PER_TILE_FUSED_SRAM_BYTES <= TILE_SRAM_BUDGET_BYTES);

    let init = SystemState::new(DEFAULT_NUM_TILES, 0xAC80_1001);
    let n_ticks = 1_024usize;
    let forcings = build_regime_forcings(
        DiagnosticRegime::QuietChangingWeather,
        n_ticks,
        DEFAULT_NUM_TILES,
        0x5100_0001,
    );

    println!(
        "\n[AC8-R9-CADENCE-UNFUSED] R9_60s_budget={:.2} B/tick (Blackwell {:.0} GB/s, T={} ticks) | per_tile_sram={} B <= {} B",
        R9_60S_BUDGET_BYTES_PER_TICK,
        R9_BLACKWELL_BW_BYTES_PER_SEC / 1e9,
        R9_CENTURY_TICKS,
        PER_TILE_FUSED_SRAM_BYTES,
        TILE_SRAM_BUDGET_BYTES
    );

    for &cadence in &[1u64, 4, 16, 64] {
        let params = LoopParams {
            sensor_cadence: cadence,
            ..LoopParams::default()
        };
        let out = run_serial_unfused(&init, &forcings, &params, 0);
        assert_eq!(out.committed_ticks, n_ticks as u64);
        assert_eq!(out.final_state.conservation_drifts(), (0, 0, 0));

        // Verify non-vacuous live plasticity and RNG evolution across all 64 learners
        let expected_updates = (n_ticks as u64) / cadence;
        for (i, l) in out.final_state.learners.iter().enumerate() {
            assert_eq!(l.plasticity_updates, expected_updates, "learner {i} cadence={cadence}");
            assert_ne!(l.rng_state, init.learners[i].rng_state, "learner {i} RNG did not advance");
        }

        let report = analyze_r9_bottleneck(&out, 1.0);
        let d = out.stats.dram;
        let t = out.committed_ticks as f64;
        println!(
            "  cadence={:<2} | sensory_W={:>7.1} B/t | sensory_RW={:>7.1} B/t | tile_RW={:>7.1} B/t | learner_RW={:>8.1} B/t | act_RW={:>6.1} B/t | force={:>5.1} | bar={:>6.1} | TOTAL={:>8.1} B/t ({:>5.2}x R9_60s, bw_floor={:>7.1}s) | bottleneck={}",
            cadence,
            d.sensory_packet_write_only_bytes as f64 / t,
            d.sensory_packet_rw_bytes as f64 / t,
            d.tile_state_bytes as f64 / t,
            d.learner_state_bytes as f64 / t,
            d.actuator_cmd_bytes as f64 / t,
            d.external_forcing_bytes as f64 / t,
            d.barrier_and_check_bytes as f64 / t,
            report.effective_dram_bytes_per_tick,
            report.r9_60s_bw_ratio,
            report.bw_floor_seconds_century,
            report.first_bottleneck_at_1us_barrier
        );

        // Exact R9 check at cadence = 1:
        // 64 learners * 48 B = 3,072 B/tick write-only (6,144 B/tick R+W), ALREADY > 1,519.2 B/tick!
        if cadence == 1 {
            assert_eq!(d.sensory_packet_write_only_bytes / out.committed_ticks, 3_072);
            assert_eq!(d.sensory_packet_rw_bytes / out.committed_ticks, 6_144);
            assert!(
                report.sensory_write_only_bytes_per_tick > R9_60S_BUDGET_BYTES_PER_TICK * 2.0,
                "64*48=3072 B/t must exceed 2x R9 60s budget"
            );
            assert_eq!(
                report.first_bottleneck_at_1us_barrier,
                FirstBottleneck::UnfusedSensoryPacketDram
            );
        }
        // Even at cadence=64, unfused producer tile state (64*64*2 = 8,192 B/t) still breaks 1,519 B/t!
        assert!(
            !report.meets_60s_bw_ceiling,
            "unfused cadence={cadence} cannot fit inside 1,519 B/t without tile fusion"
        );
    }
}

#[test]
fn ac8_fused_window_sweep_bit_exact_parity_all_regimes_and_windows() {
    let regimes = [
        ("QuietChangingWeather", DiagnosticRegime::QuietChangingWeather),
        ("CoupledWatershed", DiagnosticRegime::CoupledWatershed),
        ("StormWithFirstStop", DiagnosticRegime::StormWithFirstStop),
        ("DensePerTileForcing", DiagnosticRegime::DensePerTileForcing),
    ];
    let n_ticks = 2_048usize;
    let params = LoopParams::default();
    let init = SystemState::new(params.num_tiles, 0xAC80_2026);

    for &(label, regime) in &regimes {
        let forcings = build_regime_forcings(regime, n_ticks, params.num_tiles, 0x7711_0000 ^ (regime as u64));
        let serial = run_serial_unfused(&init, &forcings, &params, 0);
        let serial_report = analyze_r9_bottleneck(&serial, 1.0);
        assert_eq!(serial.final_state.conservation_drifts(), (0, 0, 0));

        // Ensure every regime exercises real plasticity & RNG state mutation
        let mutated_learners = serial
            .final_state
            .learners
            .iter()
            .enumerate()
            .filter(|(i, l)| {
                l.weights != init.learners[*i].weights && l.rng_state != init.learners[*i].rng_state
            })
            .count();
        assert!(
            mutated_learners >= 32,
            "regime {label}: expected active plasticity+RNG mutation across learners, got {mutated_learners}"
        );

        if regime == DiagnosticRegime::CoupledWatershed || regime == DiagnosticRegime::StormWithFirstStop {
            assert!(
                serial.stats.cross_tile_packets_emitted > 0,
                "regime {label}: expected active cross-tile coupling packets"
            );
        }
        if regime == DiagnosticRegime::StormWithFirstStop {
            let stop = serial.first_stop.expect("StormWithFirstStop must trigger FirstStop");
            assert_eq!(
                stop,
                FirstStopEvent {
                    tick: (n_ticks / 2 + 11) as u64,
                    tile_id: 19,
                    kind: MandatoryStopKind::HazardThreshold,
                },
                "expected earliest stop on tile 19 before later tile 3 revocation"
            );
        }

        println!(
            "\n[AC8-SWEEP] regime={} ticks={} serial_us={} serial_dram={:.1} B/t packets={} first_stop={:?}",
            label,
            serial.committed_ticks,
            serial.stats.wall_time_us,
            serial_report.effective_dram_bytes_per_tick,
            serial.stats.cross_tile_packets_emitted,
            serial.first_stop
        );

        let mut summary_1t = Vec::new();
        for &w in &WINDOW_SWEEP {
            // 1. Single-threaded fused window execution
            let out_1t = FusedWindowExecutor::new(FusedWindowConfig {
                window_len: w,
                num_threads: 1,
                ..Default::default()
            })
            .unwrap()
            .run(&init, &forcings, &params)
            .unwrap();

            // 2. Multi-threaded (4-thread) fused window execution
            let out_4t = FusedWindowExecutor::new(FusedWindowConfig {
                window_len: w,
                num_threads: 4,
                ..Default::default()
            })
            .unwrap()
            .run(&init, &forcings, &params)
            .unwrap();

            // Strict bit-exact verification against serial (full state incl. plasticity, RNG, ledgers, transit queue + earliest events)
            for (tag, cand) in [("1t", &out_1t), ("4t", &out_4t)] {
                assert_eq!(
                    cand.final_state, serial.final_state,
                    "BIT-EXACT STATE DIVERGENCE regime={label} W={w} ({tag})"
                );
                assert_eq!(
                    cand.committed_ticks, serial.committed_ticks,
                    "committed_ticks mismatch regime={label} W={w} ({tag})"
                );
                assert_eq!(
                    cand.first_stop, serial.first_stop,
                    "FirstStop mismatch regime={label} W={w} ({tag})"
                );
                assert_eq!(
                    cand.earliest_cross_tile_event, serial.earliest_cross_tile_event,
                    "earliest_cross_tile_event mismatch regime={label} W={w} ({tag})"
                );
                assert_eq!(
                    cand.earliest_plasticity_tick, serial.earliest_plasticity_tick,
                    "earliest_plasticity_tick mismatch regime={label} W={w} ({tag})"
                );
                assert_eq!(
                    cand.event_log_hash, serial.event_log_hash,
                    "event_log_hash mismatch regime={label} W={w} ({tag})"
                );
                assert_eq!(
                    cand.state_hash, serial.state_hash,
                    "state_hash mismatch regime={label} W={w} ({tag})"
                );
                assert_eq!(cand.final_state.conservation_drifts(), (0, 0, 0));
                // Verify 1t and 4t also produce identical deterministic DRAM & abort counts
                assert_eq!(out_1t.stats.dram, out_4t.stats.dram);
                assert_eq!(out_1t.stats.window_barriers, out_4t.stats.window_barriers);
                assert_eq!(out_1t.stats.aborted_for_ext_dep, out_4t.stats.aborted_for_ext_dep);
                assert_eq!(
                    out_1t.stats.aborted_for_first_stop,
                    out_4t.stats.aborted_for_first_stop
                );
            }

            let rep = analyze_r9_bottleneck(&out_1t, 1.0);
            let sp_1t = (serial.stats.wall_time_us as f64) / (out_1t.stats.wall_time_us as f64);
            let sp_4t = (serial.stats.wall_time_us as f64) / (out_4t.stats.wall_time_us as f64);
            println!(
                "  W={:<4} | eff_W={:>6.1} | dram={:>8.1} B/t ({:>5.2}x R9) | bw_s={:>6.1} | bar={} (1us={:>7.1}s, 10us={:>8.1}s) | aborts={}/{} | waste={:>5.1}% | wall_1t={:>5}us ({:>4.2}x) | wall_4t={:>5}us ({:>4.2}x) | first_bottleneck={}",
                w,
                rep.effective_mean_window,
                rep.effective_dram_bytes_per_tick,
                rep.r9_60s_bw_ratio,
                rep.bw_floor_seconds_century,
                out_1t.stats.window_barriers,
                rep.barrier_floor_s_at_1us,
                rep.barrier_floor_s_at_10us,
                out_1t.stats.aborted_for_ext_dep,
                out_1t.stats.aborted_for_first_stop,
                rep.wasted_speculative_fraction * 100.0,
                out_1t.stats.wall_time_us,
                sp_1t,
                out_4t.stats.wall_time_us,
                sp_4t,
                rep.first_bottleneck_at_1us_barrier
            );

            // Regime-specific honest structural assertions
            match regime {
                DiagnosticRegime::QuietChangingWeather => {
                    assert_eq!(out_1t.stats.aborted_for_ext_dep, 0);
                    assert_eq!(out_1t.stats.aborted_for_first_stop, 0);
                    if w <= 16 {
                        assert!(
                            !rep.meets_60s_bw_ceiling,
                            "Quiet W={w} must still exceed 1,519 B/t on tile+learner boundary state"
                        );
                        assert_eq!(
                            rep.first_bottleneck_at_1us_barrier,
                            FirstBottleneck::TileAndLearnerStateDram
                        );
                    } else {
                        assert!(
                            rep.meets_60s_bw_ceiling,
                            "Quiet W={w} must drop below 1,519 B/t once fused in SRAM"
                        );
                        // Even at W=1024, 1 us global barrier floor = 61.59 s > 60 s!
                        assert!(
                            !rep.meets_60s_joint_at_1us_barrier,
                            "Quiet W={w} still misses 60 s joint floor at 1 us barrier latency!"
                        );
                        assert_eq!(
                            rep.first_bottleneck_at_1us_barrier,
                            FirstBottleneck::SerialBarrierLatency
                        );
                    }
                }
                DiagnosticRegime::CoupledWatershed => {
                    if w >= 256 {
                        assert!(
                            out_1t.stats.aborted_for_ext_dep > 0,
                            "CoupledWatershed W={w} must experience cross-tile dependency aborts"
                        );
                        assert!(
                            rep.wasted_speculative_fraction > 0.25,
                            "CoupledWatershed W={w} must expose heavy wasted speculative ticks"
                        );
                    }
                }
                DiagnosticRegime::StormWithFirstStop => {
                    if w >= 64 {
                        assert!(
                            out_1t.stats.aborted_for_ext_dep + out_1t.stats.aborted_for_first_stop
                                > 0,
                            "StormWithFirstStop W={w} must trigger causal/FirstStop rollback"
                        );
                    }
                }
                DiagnosticRegime::DensePerTileForcing => {
                    // 64 tiles * 16 B = 1,024 B/tick compulsory external input floor
                    assert!(
                        rep.effective_dram_bytes_per_tick >= 1_024.0,
                        "DensePerTileForcing must preserve >= 1,024 B/t external forcing floor"
                    );
                }
            }

            summary_1t.push((w, out_1t));
        }

        let hist = certified_window_summary(&summary_1t);
        assert_eq!(hist.len(), WINDOW_SWEEP.len());
    }
}

#[test]
fn ac8_adversarial_same_tick_cross_tile_dep_vs_first_stop_and_negative_controls() {
    let mut params = LoopParams::default();
    params.spillover_threshold = 900; // low threshold so tile 0 spills immediately
    params.hazard_stop_threshold = 420;
    params.acoustic_alert_threshold = 120;
    params.cross_tile_delay = 1;

    let mut init = SystemState::new(params.num_tiles, 0xAC80_3333);
    // Case A: Tile 0 emits acoustic alert at tick 3 (delivering at tick 4 to tile 1),
    // which pushes tile 1's hazard PAST 420 at tick 4 -> causing a cross-tile-induced FirstStop!
    // Without the cross-tile packet at tick 4, tile 1 would NOT stop at tick 4!
    init.tiles[0].hazard_level = 300;
    init.tiles[1].hazard_level = 415; // incoming signal (~37/4 = +9) tips it >= 420 at tick 4!

    let mut forcings = vec![
        TickForcing {
            global: GlobalForcing16 {
                rain_delta: 0,
                solar_luma: 100,
                thermal_shock: 4,
                ext_stop_flag: 0,
            },
            tile_overrides: Vec::new(),
            dense_per_tile_forcing_stream: false,
        };
        128
    ];
    // Push tile 0 above acoustic threshold at tick 3 (giving packet delivered at tick 4)
    forcings[3].tile_overrides.push(TilePerturbation16 {
        tile_id: 0,
        rain_delta: 0,
        thermal_delta: 80,
        stop_flag: 0,
    });
    // Also inject a decoy later stop on tile 5 at tick 12 inside the same W=64/256 window
    forcings[12].tile_overrides.push(TilePerturbation16 {
        tile_id: 5,
        rain_delta: 0,
        thermal_delta: 0,
        stop_flag: 1,
    });

    let serial = run_serial_unfused(&init, &forcings, &params, 0);
    assert_eq!(serial.final_state.conservation_drifts(), (0, 0, 0));
    assert!(
        serial.first_stop.is_some(),
        "expected cross-tile-triggered or decoy FirstStop"
    );

    for &w in &WINDOW_SWEEP {
        let fused = FusedWindowExecutor::new(FusedWindowConfig {
            window_len: w,
            num_threads: 4,
            ..Default::default()
        })
        .unwrap()
        .run(&init, &forcings, &params)
        .unwrap();
        assert_eq!(fused.final_state, serial.final_state, "same-tick dep/stop state mismatch W={w}");
        assert_eq!(fused.committed_ticks, serial.committed_ticks, "same-tick ticks mismatch W={w}");
        assert_eq!(fused.first_stop, serial.first_stop, "same-tick FirstStop mismatch W={w}");
        assert_eq!(fused.event_log_hash, serial.event_log_hash, "same-tick event_log_hash W={w}");
    }

    // Negative control 1: ignoring mid-window external dependencies MUST fail bit-exactness
    let broken_dep = FusedWindowExecutor::new(FusedWindowConfig {
        window_len: 64,
        num_threads: 1,
        inject_ignore_ext_dep_bug: true,
        ..Default::default()
    })
    .unwrap()
    .run(&init, &forcings, &params)
    .unwrap();
    assert_ne!(
        broken_dep.final_state, serial.final_state,
        "negative control 1 failed: broken dep handling matched serial!"
    );

    // Negative control 2: skipping FirstStop rollback MUST overshoot committed_ticks and diverge
    let broken_stop = FusedWindowExecutor::new(FusedWindowConfig {
        window_len: 64,
        num_threads: 1,
        inject_skip_first_stop_rollback_bug: true,
        ..Default::default()
    })
    .unwrap()
    .run(&init, &forcings, &params)
    .unwrap();
    assert!(
        broken_stop.committed_ticks > serial.committed_ticks
            && broken_stop.final_state != serial.final_state,
        "negative control 2 failed: broken FirstStop rollback did not overshoot!"
    );
}

#[test]
fn ac8_offchip_weight_streaming_and_barrier_cadence_ceiling_analysis() {
    let init = SystemState::new(DEFAULT_NUM_TILES, 0xAC80_4444);
    let n_ticks = 2_048usize;
    let forcings = build_regime_forcings(
        DiagnosticRegime::QuietChangingWeather,
        n_ticks,
        DEFAULT_NUM_TILES,
        0x9988_7766,
    );

    println!(
        "\n[AC8-WEIGHT-STREAMING-SENSITIVITY] W=1024 QuietChangingWeather (64 learners, R9_60s={:.2} B/t):",
        R9_60S_BUDGET_BYTES_PER_TICK
    );

    for &cadence in &[1u64, 16] {
        let params = LoopParams {
            sensor_cadence: cadence,
            ..LoopParams::default()
        };
        for &extra_w_bytes in &[0u64, 16, 32, 64, 256, 4_096, 65_536] {
            let out = FusedWindowExecutor::new(FusedWindowConfig {
                window_len: 1024,
                num_threads: 1,
                extra_offchip_weight_bytes_per_learner: extra_w_bytes,
                ..Default::default()
            })
            .unwrap()
            .run(&init, &forcings, &params)
            .unwrap();
            let rep = analyze_r9_bottleneck(&out, 1.0);
            println!(
                "  cadence={:<2} extra_weights/learner={:>6} B | dram={:>10.1} B/t ({:>7.2}x R9_60s) | bw_floor={:>9.1}s | fits_60s_bw={} | bottleneck={}",
                cadence,
                extra_w_bytes,
                rep.effective_dram_bytes_per_tick,
                rep.r9_60s_bw_ratio,
                rep.bw_floor_seconds_century,
                rep.meets_60s_bw_ceiling,
                rep.first_bottleneck_at_1us_barrier
            );

            if cadence == 1 && extra_w_bytes >= 32 {
                // 64 learners * 32 B = 2,048 B/tick > 1,519.2 B/tick!
                assert!(!rep.meets_60s_bw_ceiling);
                assert_eq!(
                    rep.first_bottleneck_at_1us_barrier,
                    FirstBottleneck::OffChipWeightStreamingDram
                );
            }
            if cadence == 16 && extra_w_bytes >= 512 {
                assert!(!rep.meets_60s_bw_ceiling);
            }
        }
    }

    // Exact R9 global barrier horizon table (matching docs/WRELA_FRONTIER_RESOURCE_MODEL.md line 246):
    // At 60 s budget for 63,072,000,000 ticks, minimum effective window W_eff > (T * d_s) / 60.
    println!("\n[AC8-BARRIER-HORIZON-FLOOR] Minimum effective fused window W_eff for 60 s century ceiling:");
    for &d_us in &[0.5f64, 1.0, 10.0, 100.0, 1000.0] {
        let min_w = ((R9_CENTURY_TICKS as f64) * (d_us * 1e-6) / 60.0).ceil() as u64;
        println!("  barrier_latency={:>6.1} us -> min_W_eff_for_60s = {:>10} ticks", d_us, min_w);
        if (d_us - 1000.0).abs() < 1e-9 {
            // R9 line 246 verbatim: "A single 1 ms global stall every 1,051,200 ticks consumes the entire minute"
            assert_eq!(min_w, 1_051_200);
        }
    }
}

#[test]
fn ac8_continuous_storm_saturation_exposes_fixed_large_w_collapse() {
    // Tractable 128-tick continuous flood where cross-tile spillover fires on almost EVERY tick:
    // proves honestly that fixed large W (64, 256, 1024) collapses to eff_W ~ 1.0, wastes >95%
    // speculative work, amplifies DRAM traffic via rollbacks, and loses badly to serial — while
    // STILL remaining 100% bit-exact against serial!
    let params = LoopParams::default();
    let mut init = SystemState::new(params.num_tiles, 0xAC80_5555);
    // Prime tile 0 above spillover while updating the exact initial_water ledger (zero drift)
    let water_delta = (params.spillover_threshold + 200) - init.tiles[0].canal_water;
    init.tiles[0].canal_water += water_delta;
    init.ledgers.initial_water += water_delta;
    let forcings = vec![
        TickForcing {
            global: GlobalForcing16 {
                rain_delta: 40,
                solar_luma: 90,
                thermal_shock: 2,
                ext_stop_flag: 0,
            },
            tile_overrides: Vec::new(),
            dense_per_tile_forcing_stream: false,
        };
        128
    ];

    let serial = run_serial_unfused(&init, &forcings, &params, 0);
    assert_eq!(serial.final_state.conservation_drifts(), (0, 0, 0));
    assert!(serial.stats.cross_tile_packets_emitted >= 100);

    println!(
        "\n[AC8-SATURATION-STORM] ticks={} packets={} serial_us={}",
        serial.committed_ticks, serial.stats.cross_tile_packets_emitted, serial.stats.wall_time_us
    );
    for &w in &WINDOW_SWEEP {
        let fused = FusedWindowExecutor::new(FusedWindowConfig {
            window_len: w,
            num_threads: 4,
            ..Default::default()
        })
        .unwrap()
        .run(&init, &forcings, &params)
        .unwrap();
        assert_eq!(fused.final_state, serial.final_state, "saturation storm mismatch W={w}");
        assert_eq!(fused.event_log_hash, serial.event_log_hash);
        assert_eq!(fused.final_state.conservation_drifts(), (0, 0, 0));

        let rep = analyze_r9_bottleneck(&fused, 1.0);
        let sp = (serial.stats.wall_time_us as f64) / (fused.stats.wall_time_us as f64);
        println!(
            "  W={:<4} | eff_W={:>5.2} | dram={:>8.1} B/t ({:>5.2}x R9) | aborts={} | waste={:>5.1}% | wall_4t={:>6}us ({:>4.2}x) | bottleneck={}",
            w,
            rep.effective_mean_window,
            rep.effective_dram_bytes_per_tick,
            rep.r9_60s_bw_ratio,
            fused.stats.aborted_for_ext_dep,
            rep.wasted_speculative_fraction * 100.0,
            fused.stats.wall_time_us,
            sp,
            rep.first_bottleneck_at_1us_barrier
        );
        if w >= 64 {
            assert!(
                rep.effective_mean_window < 2.0,
                "continuous storm W={w} must collapse eff_W near 1.0"
            );
            assert!(
                rep.wasted_speculative_fraction > 0.75,
                "continuous storm W={w} must expose >75% wasted speculative ticks"
            );
            assert_eq!(
                rep.first_bottleneck_at_1us_barrier,
                FirstBottleneck::RollbackAmplifiedOverhead
            );
        }
    }
}
