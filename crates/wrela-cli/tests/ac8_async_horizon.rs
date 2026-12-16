//! AC8 Next Decisive Experiment (#196):
//! 1. Sufficient Cross-Tile Event-Horizon Bounds (`AsyncHorizonExecutor`) vs Lockstep
//!    Fused Windows (`FusedWindowExecutor`) vs Serial Unfused across all 4 regimes +
//!    continuous-storm saturation.
//! 2. Low-Cadence Amortized Plasticity + In-SRAM Sufficient Summary Projection
//!    (`AsyncBlockPlasticityExecutor`) proving bit-exact full-state (incl. off-chip slow
//!    weights, SRAM accumulators, RNG, ledgers, FirstStop) parity and `< 32 B/learner/tick`
//!    off-chip weight DRAM inside the `1,519.22 B/t` R9 60 s ceiling — while honestly
//!    reporting regimes & slab sizes that still miss the 60 s ceiling.

use std::mem::size_of;
use wrela_host::async_horizon::{
    analyze_async_r9, run_serial_block_plasticity, run_serial_sparse_moe_plasticity,
    AsyncBlockPlasticityExecutor, AsyncHorizonConfig, AsyncHorizonError, AsyncHorizonExecutor,
    AsyncSparseMoePlasticityExecutor, BlockPlasticityState, MoeRoutingRegime,
    SparseConsolidationMode, SparseExpertSramSummary, SparseMoePlasticityConfig,
    SparseMoePlasticityState, SramPlasticitySummary, MOE_NUM_EXPERTS,
    PER_TILE_ASYNC_SUMMARY_SRAM_BYTES, PER_TILE_SPARSE_MOE_SRAM_BYTES, SLOW_WEIGHT_LANES,
};
use wrela_host::fused_window::{
    analyze_r9_bottleneck, build_regime_forcings, run_serial_unfused, DiagnosticRegime,
    FirstBottleneck, FusedWindowConfig, FusedWindowExecutor, GlobalForcing16, LoopParams,
    SystemState, TickForcing, TilePerturbation16, DEFAULT_NUM_TILES,
    R9_60S_BUDGET_BYTES_PER_TICK, TILE_SRAM_BUDGET_BYTES,
};

#[test]
fn ac8_async_horizon_vs_lockstep_all_regimes_bit_exact_and_speedup() {
    assert_eq!(size_of::<SramPlasticitySummary>(), 320);
    assert!(PER_TILE_ASYNC_SUMMARY_SRAM_BYTES <= TILE_SRAM_BUDGET_BYTES);

    let regimes = [
        ("QuietChangingWeather", DiagnosticRegime::QuietChangingWeather),
        ("CoupledWatershed", DiagnosticRegime::CoupledWatershed),
        ("StormWithFirstStop", DiagnosticRegime::StormWithFirstStop),
        ("DensePerTileForcing", DiagnosticRegime::DensePerTileForcing),
    ];
    let n_ticks = 2_048usize;
    let params = LoopParams::default();
    let init = SystemState::new(params.num_tiles, 0xAC80_2026);

    println!(
        "\n[AC8-ASYNC-VS-LOCKSTEP] 64 tiles | per_tile_sram={} B <= {} B | R9_60s={:.2} B/t",
        PER_TILE_ASYNC_SUMMARY_SRAM_BYTES, TILE_SRAM_BUDGET_BYTES, R9_60S_BUDGET_BYTES_PER_TICK
    );

    for &(label, regime) in &regimes {
        let forcings =
            build_regime_forcings(regime, n_ticks, params.num_tiles, 0x7711_0000 ^ (regime as u64));
        let serial = run_serial_unfused(&init, &forcings, &params, 0);
        let lockstep_64 = FusedWindowExecutor::new(FusedWindowConfig {
            window_len: 64,
            num_threads: 4,
            ..Default::default()
        })
        .unwrap()
        .run(&init, &forcings, &params)
        .unwrap();
        let lock_rep = analyze_r9_bottleneck(&lockstep_64, 1.0);

        let async_1t = AsyncHorizonExecutor::new(AsyncHorizonConfig {
            epoch_len: 2_048,
            max_local_burst: 2_048,
            num_threads: 1,
            ..Default::default()
        })
        .unwrap()
        .run(&init, &forcings, &params)
        .unwrap();

        let async_4t = AsyncHorizonExecutor::new(AsyncHorizonConfig {
            epoch_len: 2_048,
            max_local_burst: 2_048,
            num_threads: 4,
            ..Default::default()
        })
        .unwrap()
        .run(&init, &forcings, &params)
        .unwrap();

        // Strict bit-exact verification against serial (full state, plasticity, RNG, ledgers, transit queue, FirstStop, event log)
        for (tag, cand) in [("async_1t", &async_1t), ("async_4t", &async_4t)] {
            assert_eq!(
                cand.loop_out.final_state, serial.final_state,
                "BIT-EXACT DIVERGENCE regime={label} ({tag})"
            );
            assert_eq!(cand.loop_out.committed_ticks, serial.committed_ticks);
            assert_eq!(cand.loop_out.first_stop, serial.first_stop);
            assert_eq!(
                cand.loop_out.earliest_cross_tile_event,
                serial.earliest_cross_tile_event
            );
            assert_eq!(
                cand.loop_out.earliest_plasticity_tick,
                serial.earliest_plasticity_tick
            );
            assert_eq!(cand.loop_out.event_log_hash, serial.event_log_hash);
            assert_eq!(cand.loop_out.state_hash, serial.state_hash);
            assert_eq!(cand.loop_out.final_state.conservation_drifts(), (0, 0, 0));
            // Sound causal lookahead guarantees ZERO cross-tile rollbacks!
            assert_eq!(
                cand.telemetry.cross_tile_rollbacks, 0,
                "regime={label} ({tag}) must have 0 cross-tile rollbacks"
            );
        }
        // Determinism across thread counts
        assert_eq!(async_1t.telemetry.dram, async_4t.telemetry.dram);
        assert_eq!(
            async_1t.telemetry.local_async_waves,
            async_4t.telemetry.local_async_waves
        );
        assert_eq!(
            async_1t.telemetry.global_epoch_barriers,
            async_4t.telemetry.global_epoch_barriers
        );

        let a_rep = analyze_async_r9(async_4t.loop_out.committed_ticks, params.num_tiles, &async_4t.telemetry);
        let sp_lock = (serial.stats.wall_time_us as f64) / (lockstep_64.stats.wall_time_us as f64);
        let sp_1t = (serial.stats.wall_time_us as f64) / (async_1t.telemetry.wall_time_us as f64);
        let sp_4t = (serial.stats.wall_time_us as f64) / (async_4t.telemetry.wall_time_us as f64);

        println!(
            "  {:<21} | ticks={:<4} pkts={:<3} | LOCK64: dram={:>7.1} B/t waste={:>4.1}% bar={:<3} wall4t={:>6}us ({:>4.2}x) | ASYNC(E=2048): dram={:>6.1} B/t ({:>4.2}x R9, bw={:>4.1}s) gbar={} (1us={:>4.1}s) waves={:<3} (100ns={:>6.1}s) mean_burst={:>6.1} xroll={} fsroll={} waste={:>4.1}% wall1t={:>5}us ({:>4.2}x) wall4t={:>5}us ({:>4.2}x) | joint60={} | bottleneck={}",
            label,
            serial.committed_ticks,
            serial.stats.cross_tile_packets_emitted,
            lock_rep.effective_dram_bytes_per_tick,
            lock_rep.wasted_speculative_fraction * 100.0,
            lockstep_64.stats.window_barriers,
            lockstep_64.stats.wall_time_us,
            sp_lock,
            a_rep.effective_dram_bytes_per_tick,
            a_rep.r9_60s_bw_ratio,
            a_rep.bw_floor_seconds_century,
            async_4t.telemetry.global_epoch_barriers,
            a_rep.global_barrier_floor_s_at_1us,
            async_4t.telemetry.local_async_waves,
            a_rep.local_wave_floor_s_at_100ns,
            a_rep.mean_local_tile_burst,
            async_4t.telemetry.cross_tile_rollbacks,
            async_4t.telemetry.first_stop_tile_rollbacks,
            a_rep.wasted_fraction * 100.0,
            async_1t.telemetry.wall_time_us,
            sp_1t,
            async_4t.telemetry.wall_time_us,
            sp_4t,
            a_rep.meets_60s_joint_at_1us_global_100ns_local,
            a_rep.first_bottleneck
        );

        // Regime-specific quantitative assertions
        match regime {
            DiagnosticRegime::QuietChangingWeather => {
                // Breaks BOTH the 1,519 B/t DRAM wall AND the 61.6 s (W=1024) 1 us global barrier wall!
                assert_eq!(async_4t.telemetry.global_epoch_barriers, 1);
                assert!(async_4t.telemetry.local_async_waves <= 8);
                assert!(a_rep.meets_60s_bw_ceiling);
                assert!(a_rep.global_barrier_floor_s_at_1us < 60.0);
                assert!(a_rep.meets_60s_joint_at_1us_global_100ns_local);
                assert_eq!(
                    a_rep.first_bottleneck,
                    FirstBottleneck::WithinBwAndBarrierFloorComputeBound
                );
            }
            DiagnosticRegime::CoupledWatershed => {
                // Eliminates lockstep's 88.6% rollback collapse and cuts DRAM by >50x!
                assert_eq!(async_4t.telemetry.global_epoch_barriers, 1);
                assert_eq!(async_4t.telemetry.wasted_tile_ticks, 0);
                assert!(
                    a_rep.effective_dram_bytes_per_tick < lock_rep.effective_dram_bytes_per_tick / 50.0,
                    "AsyncHorizon must cut CoupledWatershed DRAM by >50x vs lockstep W=64"
                );
                assert!(a_rep.meets_60s_bw_ceiling);
            }
            DiagnosticRegime::StormWithFirstStop => {
                // Eliminates lockstep's 94.6% cross-tile rollback collapse while preserving exact FirstStop!
                assert_eq!(async_4t.telemetry.global_epoch_barriers, 1);
                assert_eq!(async_4t.telemetry.cross_tile_rollbacks, 0);
                assert!(
                    a_rep.effective_dram_bytes_per_tick < lock_rep.effective_dram_bytes_per_tick / 20.0,
                    "AsyncHorizon must cut StormWithFirstStop DRAM by >20x vs lockstep W=64"
                );
                assert!(a_rep.meets_60s_bw_ceiling);
            }
            DiagnosticRegime::DensePerTileForcing => {
                assert!(a_rep.effective_dram_bytes_per_tick >= 1_024.0);
                assert!(a_rep.meets_60s_bw_ceiling);
                assert!(a_rep.meets_60s_joint_at_1us_global_100ns_local);
            }
        }
    }
}

#[test]
fn ac8_async_horizon_continuous_storm_honest_failure_report() {
    // Continuous all-to-all flood (`128` ticks, `5,874` packets): proves AsyncHorizon eliminates
    // speculative waste (`0.0%` vs `86.2%` lockstep) while HONESTLY REPORTING that all-to-all
    // per-tick physical coupling still forces `mean_local_tile_burst ~ 1.0` and FAILS 60 s!
    let params = LoopParams::default();
    let mut init = SystemState::new(params.num_tiles, 0xAC80_5555);
    let delta = (params.spillover_threshold + 200) - init.tiles[0].canal_water;
    init.tiles[0].canal_water += delta;
    init.ledgers.initial_water += delta;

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
    let lock_64 = FusedWindowExecutor::new(FusedWindowConfig {
        window_len: 64,
        num_threads: 4,
        ..Default::default()
    })
    .unwrap()
    .run(&init, &forcings, &params)
    .unwrap();
    let async_out = AsyncHorizonExecutor::new(AsyncHorizonConfig {
        epoch_len: 128,
        max_local_burst: 128,
        num_threads: 4,
        ..Default::default()
    })
    .unwrap()
    .run(&init, &forcings, &params)
    .unwrap();

    assert_eq!(async_out.loop_out.final_state, serial.final_state);
    assert_eq!(async_out.loop_out.event_log_hash, serial.event_log_hash);
    assert_eq!(async_out.telemetry.cross_tile_rollbacks, 0);
    assert_eq!(async_out.telemetry.wasted_tile_ticks, 0);

    let rep = analyze_async_r9(
        async_out.loop_out.committed_ticks,
        params.num_tiles,
        &async_out.telemetry,
    );
    println!(
        "\n[AC8-ASYNC-SATURATION-HONEST-LIMIT] ticks=128 pkts={} | LOCK64 waste={:.1}% dram={:.1} B/t | ASYNC waste={:.1}% waves={} mean_burst={:.2} dram={:.1} B/t ({:.2}x R9) local_100ns={:.1}s | joint60={} | bottleneck={}",
        serial.stats.cross_tile_packets_emitted,
        lock_64.stats.wasted_speculative_fraction() * 100.0,
        lock_64.stats.dram.effective_bytes_per_tick(lock_64.committed_ticks),
        rep.wasted_fraction * 100.0,
        async_out.telemetry.local_async_waves,
        rep.mean_local_tile_burst,
        rep.effective_dram_bytes_per_tick,
        rep.r9_60s_bw_ratio,
        rep.local_wave_floor_s_at_100ns,
        rep.meets_60s_joint_at_1us_global_100ns_local,
        rep.first_bottleneck
    );
    // Honest failure: continuous per-tick global flood STILL fails 60 s joint floor!
    assert!(!rep.meets_60s_joint_at_1us_global_100ns_local);
    assert!(async_out.telemetry.local_async_waves >= 80);
}

#[test]
fn ac8_low_cadence_amortized_plasticity_summary_projection_bit_exact_and_r9_budget() {
    assert_eq!(SLOW_WEIGHT_LANES * 2, 4_096);
    let params = LoopParams::default();
    let n_ticks = 2_048usize;

    // Part 1: 4,096 B active off-chip slow-weight slab per learner (`262,144 B` across 64 learners)
    // across BOTH QuietChangingWeather and CoupledWatershed!
    for &(label, regime) in &[
        ("QuietChangingWeather", DiagnosticRegime::QuietChangingWeather),
        ("CoupledWatershed", DiagnosticRegime::CoupledWatershed),
        ("StormWithFirstStop", DiagnosticRegime::StormWithFirstStop),
    ] {
        let init = BlockPlasticityState::new(DEFAULT_NUM_TILES, 0xAC82_0001, 4_096);
        let forcings = build_regime_forcings(
            regime,
            n_ticks,
            DEFAULT_NUM_TILES,
            0x8822_0000 ^ (regime as u64),
        );

        println!(
            "\n[AC8-AMORTIZED-PLASTICITY] regime={} slab=4096 B/learner (262,144 B total) E=2048:",
            label
        );
        for &p in &[1u64, 64, 256, 512, 1024, 4096] {
            let ser = run_serial_block_plasticity(&init, &forcings, &params, p);
            let async_p = AsyncBlockPlasticityExecutor::new(2_048, 2_048, 4, p)
                .unwrap()
                .run(&init, &forcings, &params)
                .unwrap();

            // 100% bit-exact parity across ALL tiles, learners, 131,072 slow weights, SRAM summaries, ledgers & FirstStop!
            assert_eq!(
                async_p.final_state, ser.final_state,
                "block plasticity state divergence regime={label} P={p}"
            );
            assert_eq!(async_p.committed_ticks, ser.committed_ticks);
            assert_eq!(async_p.first_stop, ser.first_stop);
            assert_eq!(async_p.event_log_hash, ser.event_log_hash);
            assert_eq!(async_p.state_hash, ser.state_hash);
            assert_eq!(async_p.final_state.sys.conservation_drifts(), (0, 0, 0));

            if p <= 1024 {
                assert!(
                    async_p.final_state.consolidations_completed >= 1,
                    "expected >= 1 off-chip consolidation for regime={label} P={p}"
                );
                assert_ne!(
                    async_p.final_state.slow_slabs, init.slow_slabs,
                    "off-chip slow weights must genuinely update via SRAM summary consolidation"
                );
            }

            let rep = analyze_async_r9(async_p.committed_ticks, DEFAULT_NUM_TILES, &async_p.telemetry);
            let sp = (ser.telemetry.wall_time_us as f64) / (async_p.telemetry.wall_time_us as f64);
            println!(
                "  P={:<4} | cons={:<4} | weight_B/learner/t={:>7.1} | total_dram={:>9.1} B/t ({:>6.2}x R9, bw={:>7.1}s) | wall_ser={:>6}us wall_async4t={:>6}us ({:>4.2}x) | fits_60s_bw={} | joint60={} | bottleneck={}",
                p,
                async_p.final_state.consolidations_completed,
                rep.offchip_weight_bytes_per_learner_per_tick,
                rep.effective_dram_bytes_per_tick,
                rep.r9_60s_bw_ratio,
                rep.bw_floor_seconds_century,
                ser.telemetry.wall_time_us,
                async_p.telemetry.wall_time_us,
                sp,
                rep.meets_60s_bw_ceiling,
                rep.meets_60s_joint_at_1us_global_100ns_local,
                rep.first_bottleneck
            );

            if regime == DiagnosticRegime::QuietChangingWeather {
                if p <= 256 {
                    assert!(
                        !rep.meets_60s_bw_ceiling,
                        "4 KiB slab P={p} still exceeds 1,519.22 B/t!"
                    );
                    assert_eq!(rep.first_bottleneck, FirstBottleneck::OffChipWeightStreamingDram);
                } else if p == 512 || p == 1024 {
                    // Breaks BELOW 32 B/learner/tick AND BELOW 1,519.22 B/t total DRAM AND BELOW 60 s joint floor!
                    assert!(rep.offchip_weight_bytes_per_learner_per_tick < 32.0);
                    assert!(rep.meets_60s_bw_ceiling);
                    assert!(rep.meets_60s_joint_at_1us_global_100ns_local);
                }
            }
        }
    }

    // Part 2: Honest large-slab scaling cliff (`4 KiB`, `16 KiB`, `64 KiB` off-chip active slabs at P=1024)
    println!("\n[AC8-LARGE-SLAB-CLIFF] QuietChangingWeather E=2048 P=1024 across off-chip active slab sizes:");
    let forcings_q = build_regime_forcings(
        DiagnosticRegime::QuietChangingWeather,
        n_ticks,
        DEFAULT_NUM_TILES,
        0x8822_9999,
    );
    for &slab_bytes in &[4_096u64, 16_384, 65_536] {
        let init_s = BlockPlasticityState::new(DEFAULT_NUM_TILES, 0xAC82_0002, slab_bytes);
        let out_s = AsyncBlockPlasticityExecutor::new(2_048, 2_048, 4, 1_024)
            .unwrap()
            .run(&init_s, &forcings_q, &params)
            .unwrap();
        let rep = analyze_async_r9(out_s.committed_ticks, DEFAULT_NUM_TILES, &out_s.telemetry);
        println!(
            "  slab={:>6} B/learner | weight_B/learner/t={:>6.1} | total_dram={:>8.1} B/t ({:>5.2}x R9, bw={:>6.1}s) | fits_60s_bw={} | bottleneck={}",
            slab_bytes,
            rep.offchip_weight_bytes_per_learner_per_tick,
            rep.effective_dram_bytes_per_tick,
            rep.r9_60s_bw_ratio,
            rep.bw_floor_seconds_century,
            rep.meets_60s_bw_ceiling,
            rep.first_bottleneck
        );
        if slab_bytes >= 16_384 {
            // Honest cliff: 16 KiB -> 32 B/learner/t (2,048 B/t > 1,519); 64 KiB -> 128 B/learner/t (8,192 B/t)!
            assert!(!rep.meets_60s_bw_ceiling);
            assert_eq!(rep.first_bottleneck, FirstBottleneck::OffChipWeightStreamingDram);
        } else {
            assert!(rep.meets_60s_bw_ceiling);
        }
    }
}

#[test]
fn ac8_async_adversarial_same_tick_dep_first_stop_and_negative_controls() {
    let mut params = LoopParams::default();
    params.spillover_threshold = 900;
    params.hazard_stop_threshold = 420;
    params.acoustic_alert_threshold = 120;
    params.cross_tile_delay = 1;

    let mut init = SystemState::new(params.num_tiles, 0xAC80_3333);
    init.tiles[0].hazard_level = 300;
    init.tiles[1].hazard_level = 415;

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
    forcings[3].tile_overrides.push(TilePerturbation16 {
        tile_id: 0,
        rain_delta: 0,
        thermal_delta: 80,
        stop_flag: 0,
    });
    forcings[12].tile_overrides.push(TilePerturbation16 {
        tile_id: 5,
        rain_delta: 0,
        thermal_delta: 0,
        stop_flag: 1,
    });

    let serial = run_serial_unfused(&init, &forcings, &params, 0);
    assert!(serial.first_stop.is_some());

    for &epoch_len in &[16usize, 64, 256] {
        let out = AsyncHorizonExecutor::new(AsyncHorizonConfig {
            epoch_len,
            max_local_burst: epoch_len,
            num_threads: 4,
            ..Default::default()
        })
        .unwrap()
        .run(&init, &forcings, &params)
        .unwrap();
        assert_eq!(out.loop_out.final_state, serial.final_state, "E={epoch_len}");
        assert_eq!(out.loop_out.first_stop, serial.first_stop, "E={epoch_len}");
        assert_eq!(out.loop_out.event_log_hash, serial.event_log_hash, "E={epoch_len}");
        assert_eq!(out.telemetry.cross_tile_rollbacks, 0);
    }

    // Negative control 1: bypassing sound `safe_emit_lb` horizon MUST diverge!
    let broken = AsyncHorizonExecutor::new(AsyncHorizonConfig {
        epoch_len: 64,
        max_local_burst: 64,
        num_threads: 1,
        inject_unsafe_horizon_overestimate_bug: true,
        ..Default::default()
    })
    .unwrap()
    .run(&init, &forcings, &params)
    .unwrap();
    assert_ne!(
        broken.loop_out.final_state, serial.final_state,
        "negative control 1 failed: unsafe horizon overestimate matched serial!"
    );

    // Negative control 2: block-plasticity parity under adversarial FirstStop + P=16 vs P=1 semantic distinction
    let mut bp_init = BlockPlasticityState::new(params.num_tiles, 0xAC80_3333, 4_096);
    bp_init.sys.tiles[0].hazard_level = 300;
    bp_init.sys.tiles[1].hazard_level = 415;
    for &p in &[1u64, 4, 16] {
        let ser_bp = run_serial_block_plasticity(&bp_init, &forcings, &params, p);
        let async_bp = AsyncBlockPlasticityExecutor::new(64, 64, 4, p)
            .unwrap()
            .run(&bp_init, &forcings, &params)
            .unwrap();
        assert_eq!(async_bp.final_state, ser_bp.final_state, "bp P={p}");
        assert_eq!(async_bp.first_stop, ser_bp.first_stop, "bp P={p}");
        assert_eq!(async_bp.event_log_hash, ser_bp.event_log_hash, "bp P={p}");
    }
    let ser_p1 = run_serial_block_plasticity(&bp_init, &forcings, &params, 1);
    let ser_p16 = run_serial_block_plasticity(&bp_init, &forcings, &params, 16);
    assert_ne!(
        ser_p1.final_state.slow_slabs, ser_p16.final_state.slow_slabs,
        "negative control 2 failed: P=16 must not be conflated with P=1 per-tick plasticity!"
    );
}

#[test]
fn ac8_nonzero_initial_tick_checkpoint_resume_and_no_speculative_plasticity_leak() {
    // Regression 1 (exact #212 counterexample):
    // Resume at `initial.tick = 1` with `sensor_cadence = 10`, FirstStop on tile 0 at `tick = 5`
    // (`commit_end = 6`), while tiles 1..63 speculatively advance past `tick = 10` inside `E = 64`.
    // `earliest_plasticity_tick` MUST be `None` (NOT leaked `Some(10)` from rolled-back tiles)!
    let params_cad10 = LoopParams {
        sensor_cadence: 10,
        ..LoopParams::default()
    };
    let mut ckpt_t1 = SystemState::new(DEFAULT_NUM_TILES, 0xAC81_9901);
    ckpt_t1.tick = 1;
    let mut forcings_64 = build_regime_forcings(
        DiagnosticRegime::QuietChangingWeather,
        64,
        DEFAULT_NUM_TILES,
        0xAC81_9902,
    );
    // Forcing index `4` corresponds to absolute world `tick = base_tick (1) + 4 = 5`!
    forcings_64[4].tile_overrides.push(TilePerturbation16 {
        tile_id: 0,
        rain_delta: 0,
        thermal_delta: 0,
        stop_flag: 1,
    });

    let ser_t1 = run_serial_unfused(&ckpt_t1, &forcings_64, &params_cad10, 0);
    assert_eq!(ser_t1.committed_ticks, 5);
    assert_eq!(ser_t1.final_state.tick, 6);
    assert_eq!(ser_t1.earliest_plasticity_tick, None);
    assert_eq!(
        ser_t1.first_stop.map(|s| (s.tick, s.tile_id)),
        Some((5, 0))
    );

    let async_t1 = AsyncHorizonExecutor::new(AsyncHorizonConfig {
        epoch_len: 64,
        max_local_burst: 64,
        num_threads: 4,
        ..Default::default()
    })
    .unwrap()
    .run(&ckpt_t1, &forcings_64, &params_cad10)
    .unwrap();
    assert_eq!(async_t1.loop_out.final_state, ser_t1.final_state);
    assert_eq!(async_t1.loop_out.committed_ticks, ser_t1.committed_ticks);
    assert_eq!(async_t1.loop_out.first_stop, ser_t1.first_stop);
    assert_eq!(
        async_t1.loop_out.earliest_plasticity_tick, None,
        "speculative plasticity tick leaked across FirstStop rollback!"
    );
    assert_eq!(async_t1.loop_out.event_log_hash, ser_t1.event_log_hash);
    assert!(
        async_t1.telemetry.first_stop_tile_rollbacks > 0,
        "expected rolled-back tiles that speculated past tick 10"
    );

    // Regression 2: Nonzero `initial.tick = 320` checkpoint resume with live in-flight transit
    // packets + mid-epoch FirstStop for BOTH `AsyncHorizonExecutor` and `AsyncBlockPlasticityExecutor`!
    let params = LoopParams::default();
    let init = SystemState::new(DEFAULT_NUM_TILES, 0xAC81_9903);
    let phase1 = build_regime_forcings(
        DiagnosticRegime::CoupledWatershed,
        320,
        DEFAULT_NUM_TILES,
        0xAC81_9904,
    );
    let mut phase2 = build_regime_forcings(
        DiagnosticRegime::CoupledWatershed,
        320,
        DEFAULT_NUM_TILES,
        0xAC81_9905,
    );
    // Trigger FirstStop at absolute tick `320 + 171 = 491` on tile 19
    phase2[171].tile_overrides.push(TilePerturbation16 {
        tile_id: 19,
        rain_delta: 0,
        thermal_delta: 2_500,
        stop_flag: 0,
    });

    let ckpt_320 = run_serial_unfused(&init, &phase1, &params, 0).final_state;
    assert_eq!(ckpt_320.tick, 320);

    let ser_resume = run_serial_unfused(&ckpt_320, &phase2, &params, 0);
    let async_resume = AsyncHorizonExecutor::new(AsyncHorizonConfig {
        epoch_len: 256,
        max_local_burst: 256,
        num_threads: 4,
        ..Default::default()
    })
    .unwrap()
    .run(&ckpt_320, &phase2, &params)
    .unwrap();
    assert_eq!(async_resume.loop_out.final_state, ser_resume.final_state);
    assert_eq!(
        async_resume.loop_out.committed_ticks,
        ser_resume.committed_ticks
    );
    assert_eq!(async_resume.loop_out.first_stop, ser_resume.first_stop);
    assert_eq!(
        async_resume.loop_out.earliest_plasticity_tick,
        ser_resume.earliest_plasticity_tick
    );
    assert_eq!(
        async_resume.loop_out.event_log_hash,
        ser_resume.event_log_hash
    );
    assert_eq!(async_resume.telemetry.cross_tile_rollbacks, 0);
    assert_eq!(
        async_resume.loop_out.final_state.conservation_drifts(),
        (0, 0, 0)
    );

    // Same nonzero-tick checkpoint resume for `AsyncBlockPlasticityExecutor` (`P = 64`)
    let bp_init = BlockPlasticityState::new(DEFAULT_NUM_TILES, 0xAC81_9906, 4_096);
    let bp_ckpt_320 = run_serial_block_plasticity(&bp_init, &phase1, &params, 64).final_state;
    assert_eq!(bp_ckpt_320.sys.tick, 320);

    let bp_ser_resume = run_serial_block_plasticity(&bp_ckpt_320, &phase2, &params, 64);
    let bp_async_resume = AsyncBlockPlasticityExecutor::new(256, 256, 4, 64)
        .unwrap()
        .run(&bp_ckpt_320, &phase2, &params)
        .unwrap();
    assert_eq!(bp_async_resume.final_state, bp_ser_resume.final_state);
    assert_eq!(bp_async_resume.committed_ticks, bp_ser_resume.committed_ticks);
    assert_eq!(bp_async_resume.first_stop, bp_ser_resume.first_stop);
    assert_eq!(bp_async_resume.event_log_hash, bp_ser_resume.event_log_hash);
    assert_eq!(bp_async_resume.final_state.sys.conservation_drifts(), (0, 0, 0));
}

#[test]
fn ac8_sparse_active_expert_dirty_mask_16k_64k_slabs_and_uniform_stress_control() {
    assert_eq!(MOE_NUM_EXPERTS, 48);
    assert_eq!(size_of::<SparseExpertSramSummary>(), 488);
    assert!(PER_TILE_SPARSE_MOE_SRAM_BYTES <= TILE_SRAM_BUDGET_BYTES);

    let params = LoopParams::default();
    let n_ticks = 2_048usize;

    println!(
        "\n[AC8-SPARSE-MOE-DIRTY-MASK] 64 learners x 48 experts (Top-2) | per_tile_sram={} B <= {} B | R9_60s={:.2} B/t",
        PER_TILE_SPARSE_MOE_SRAM_BYTES, TILE_SRAM_BUDGET_BYTES, R9_60S_BUDGET_BYTES_PER_TICK
    );

    let regimes = [
        ("QuietChangingWeather", DiagnosticRegime::QuietChangingWeather),
        ("CoupledWatershed", DiagnosticRegime::CoupledWatershed),
    ];
    let slab_cadence_grid = [
        (16_384u64, 512u64),
        (16_384u64, 1_024u64),
        (65_536u64, 512u64),
        (65_536u64, 1_024u64),
    ];
    let routings = [
        ("Skewed_4of48", MoeRoutingRegime::SkewedClustered { active_pool_size: 4 }),
        ("Skewed_8of48", MoeRoutingRegime::SkewedClustered { active_pool_size: 8 }),
        ("Uniform_48of48", MoeRoutingRegime::UniformAdversarial),
    ];

    for &(reg_label, regime) in &regimes {
        let forcings = build_regime_forcings(
            regime,
            n_ticks,
            DEFAULT_NUM_TILES,
            0xAC8C_0000 ^ (regime as u64),
        );
        println!("  --- Regime: {reg_label} (ticks={n_ticks}, E=2048) ---");
        for &(slab_bytes, p) in &slab_cadence_grid {
            let init = SparseMoePlasticityState::new(DEFAULT_NUM_TILES, 0xAC8C_1111, slab_bytes);
            for &(route_label, routing) in &routings {
                let cfg_dense = SparseMoePlasticityConfig {
                    epoch_len: 2_048,
                    max_local_burst: 2_048,
                    num_threads: 4,
                    plasticity_block_p: p,
                    routing,
                    mode: SparseConsolidationMode::DenseFullSlab,
                    inject_stale_dirty_mask_drop: false,
                    enforce_stale_mask_check: true,
                };
                let mut cfg_sparse = cfg_dense;
                cfg_sparse.mode = SparseConsolidationMode::SparseDirtyMask;

                let ser_dense =
                    run_serial_sparse_moe_plasticity(&init, &forcings, &params, &cfg_dense)
                        .unwrap();
                let async_dense = AsyncSparseMoePlasticityExecutor::new(cfg_dense)
                    .unwrap()
                    .run(&init, &forcings, &params)
                    .unwrap();
                let async_sparse = AsyncSparseMoePlasticityExecutor::new(cfg_sparse)
                    .unwrap()
                    .run(&init, &forcings, &params)
                    .unwrap();

                // 100% bit-exact parity across ALL tiles, learners, 48x64 expert weights, SRAM summaries & FirstStop!
                assert_eq!(
                    async_dense.final_state, ser_dense.final_state,
                    "dense async diverged vs serial reg={reg_label} slab={slab_bytes} P={p} route={route_label}"
                );
                assert_eq!(
                    async_sparse.final_state, ser_dense.final_state,
                    "sparse dirty-mask diverged vs serial dense reg={reg_label} slab={slab_bytes} P={p} route={route_label}"
                );
                assert_eq!(async_sparse.state_hash, ser_dense.state_hash);
                assert_eq!(async_sparse.event_log_hash, ser_dense.event_log_hash);
                assert_eq!(async_sparse.first_stop, ser_dense.first_stop);
                assert_eq!(async_sparse.committed_ticks, ser_dense.committed_ticks);
                assert_eq!(async_sparse.telemetry.cross_tile_rollbacks, 0);
                assert_eq!(async_sparse.final_state.sys.conservation_drifts(), (0, 0, 0));
                assert!(async_sparse.final_state.consolidations_completed >= 2);
                assert_ne!(
                    async_sparse.final_state.expert_slabs, init.expert_slabs,
                    "off-chip expert weights must genuinely update"
                );

                let rep_dense = analyze_async_r9(
                    async_dense.committed_ticks,
                    DEFAULT_NUM_TILES,
                    &async_dense.telemetry,
                );
                let rep_sparse = analyze_async_r9(
                    async_sparse.committed_ticks,
                    DEFAULT_NUM_TILES,
                    &async_sparse.telemetry,
                );

                println!(
                    "    slab={:>5}B P={:<4} {:<14} | dirty={:>4.1}/48 (max={:>2}) | DENSE={:>8.1} B/t (R9={}) | SPARSE: wt={:>6.2} B/l/t tot={:>8.1} B/t ({:>5.2}x R9, bw={:>6.1}s) fits_R9={} joint60={} | {}",
                    slab_bytes,
                    p,
                    route_label,
                    async_sparse.avg_dirty_experts(),
                    async_sparse.max_dirty_experts_seen,
                    rep_dense.effective_dram_bytes_per_tick,
                    rep_dense.meets_60s_bw_ceiling,
                    rep_sparse.offchip_weight_bytes_per_learner_per_tick,
                    rep_sparse.effective_dram_bytes_per_tick,
                    rep_sparse.r9_60s_bw_ratio,
                    rep_sparse.bw_floor_seconds_century,
                    rep_sparse.meets_60s_bw_ceiling,
                    rep_sparse.meets_60s_joint_at_1us_global_100ns_local,
                    rep_sparse.first_bottleneck
                );

                // Dense baseline ALWAYS misses R9 on 16 KiB and 64 KiB slabs at P in {512, 1024}!
                assert!(
                    !rep_dense.meets_60s_bw_ceiling,
                    "dense slab={slab_bytes} P={p} must fail 1,519.22 B/t ceiling"
                );

                match routing {
                    MoeRoutingRegime::SkewedClustered { active_pool_size: 4 } => {
                        assert!(async_sparse.max_dirty_experts_seen <= 4);
                        // Breakthrough: 4/48 sparse dirty-mask brings BOTH 16 KiB AND 64 KiB slabs
                        // inside the 1,519.22 B/t R9 ceiling at BOTH P=512 and P=1024!
                        assert!(
                            rep_sparse.meets_60s_bw_ceiling,
                            "4/48 sparse dirty-mask should fit R9 for slab={slab_bytes} P={p} reg={reg_label}"
                        );
                        if regime == DiagnosticRegime::QuietChangingWeather {
                            assert!(rep_sparse.meets_60s_joint_at_1us_global_100ns_local);
                        }
                    }
                    MoeRoutingRegime::SkewedClustered { active_pool_size: 8 } => {
                        assert!(async_sparse.max_dirty_experts_seen <= 8);
                        if slab_bytes == 16_384 || p == 1_024 {
                            // 16 KiB (P=512,1024) and 64 KiB (P=1024) fit R9!
                            assert!(
                                rep_sparse.meets_60s_bw_ceiling,
                                "8/48 sparse dirty-mask should fit R9 for slab={slab_bytes} P={p} reg={reg_label}"
                            );
                        } else {
                            // Honest boundary: 64 KiB at P=512 with 8/48 dirty (~2,731 B/t) still exceeds R9!
                            assert!(
                                !rep_sparse.meets_60s_bw_ceiling,
                                "8/48 sparse dirty-mask on 64 KiB P=512 must honestly exceed R9"
                            );
                            assert_eq!(
                                rep_sparse.first_bottleneck,
                                FirstBottleneck::OffChipWeightStreamingDram
                            );
                        }
                    }
                    MoeRoutingRegime::UniformAdversarial => {
                        // Honest worst-case degradation: ALL 48/48 experts dirtied -> degrades back to dense
                        // (plus 8-byte dirty-mask header) and FAILS R9 on every 16 KiB & 64 KiB config!
                        assert_eq!(async_sparse.max_dirty_experts_seen, 48);
                        assert!(
                            (async_sparse.avg_dirty_experts() - 48.0).abs() < 1e-6,
                            "uniform adversarial routing must dirty all 48/48 experts"
                        );
                        assert!(
                            async_sparse.telemetry.dram.offchip_weight_stream_bytes
                                >= async_dense.telemetry.dram.offchip_weight_stream_bytes,
                            "48/48 uniform sparse must not undercount vs dense!"
                        );
                        assert!(
                            !rep_sparse.meets_60s_bw_ceiling,
                            "48/48 uniform adversarial routing must honestly fail R9!"
                        );
                        assert_eq!(
                            rep_sparse.first_bottleneck,
                            FirstBottleneck::OffChipWeightStreamingDram
                        );
                    }
                    MoeRoutingRegime::SkewedClustered { .. } => unreachable!(),
                }
            }
        }
    }

    // StormWithFirstStop bit-exact parity under mid-epoch FirstStop rollback (64 KiB, P=512, 4/48)
    let storm_forcings = build_regime_forcings(
        DiagnosticRegime::StormWithFirstStop,
        n_ticks,
        DEFAULT_NUM_TILES,
        0xAC8C_5555,
    );
    let init_64k = SparseMoePlasticityState::new(DEFAULT_NUM_TILES, 0xAC8C_2222, 65_536);
    let cfg_storm_dense = SparseMoePlasticityConfig {
        epoch_len: 2_048,
        max_local_burst: 2_048,
        num_threads: 4,
        plasticity_block_p: 512,
        routing: MoeRoutingRegime::SkewedClustered { active_pool_size: 4 },
        mode: SparseConsolidationMode::DenseFullSlab,
        inject_stale_dirty_mask_drop: false,
        enforce_stale_mask_check: true,
    };
    let mut cfg_storm_sparse = cfg_storm_dense;
    cfg_storm_sparse.mode = SparseConsolidationMode::SparseDirtyMask;
    let storm_ser =
        run_serial_sparse_moe_plasticity(&init_64k, &storm_forcings, &params, &cfg_storm_dense)
            .unwrap();
    let storm_sparse = AsyncSparseMoePlasticityExecutor::new(cfg_storm_sparse)
        .unwrap()
        .run(&init_64k, &storm_forcings, &params)
        .unwrap();
    assert_eq!(storm_sparse.final_state, storm_ser.final_state);
    assert_eq!(storm_sparse.first_stop, storm_ser.first_stop);
    assert_eq!(storm_sparse.event_log_hash, storm_ser.event_log_hash);
    assert_eq!(storm_sparse.state_hash, storm_ser.state_hash);
    assert_eq!(storm_sparse.telemetry.cross_tile_rollbacks, 0);

    // Negative controls:
    // 1. Fail-closed stale dirty-mask rejection (dropping a genuinely dirtied expert bit returns Err!)
    let mut cfg_stale_fail = cfg_storm_sparse;
    cfg_stale_fail.inject_stale_dirty_mask_drop = true;
    cfg_stale_fail.enforce_stale_mask_check = true;
    let forcings_short = build_regime_forcings(
        DiagnosticRegime::QuietChangingWeather,
        512,
        DEFAULT_NUM_TILES,
        0xAC8C_7777,
    );
    let err_stale = AsyncSparseMoePlasticityExecutor::new(cfg_stale_fail)
        .unwrap()
        .run(&init_64k, &forcings_short, &params)
        .expect_err("dropping a genuinely dirtied expert bit MUST fail closed with StaleDirtyMask");
    assert!(matches!(err_stale, AsyncHorizonError::StaleDirtyMask { .. }));

    // 2. Non-vacuity proof: bypassing stale-mask guard silently skips an active expert and diverges!
    let mut cfg_stale_bypass = cfg_stale_fail;
    cfg_stale_bypass.enforce_stale_mask_check = false;
    let dense_short =
        run_serial_sparse_moe_plasticity(&init_64k, &forcings_short, &params, &cfg_storm_dense)
            .unwrap();
    let diverged = AsyncSparseMoePlasticityExecutor::new(cfg_stale_bypass)
        .unwrap()
        .run(&init_64k, &forcings_short, &params)
        .unwrap();
    assert_ne!(diverged.final_state.expert_slabs, dense_short.final_state.expert_slabs);
    assert_ne!(diverged.state_hash, dense_short.state_hash);

    // 3. Invalid active_pool_size validation fail-closed
    for bad_pool in [0usize, 1, 49] {
        let mut cfg_bad = cfg_storm_sparse;
        cfg_bad.routing = MoeRoutingRegime::SkewedClustered {
            active_pool_size: bad_pool,
        };
        assert!(matches!(
            AsyncSparseMoePlasticityExecutor::new(cfg_bad),
            Err(AsyncHorizonError::InvalidMoeActivePool { pool_size }) if pool_size == bad_pool
        ));
    }
    println!(
        "  [AC8-SPARSE-MOE-CTRL] StormWithFirstStop(64KiB,P=512,4/48) bit_exact=true | stale_mask_rejected={err_stale} | bypass_diverged=true | invalid_pool_rejected=true"
    );
}
