//! Phase 44 Production Wrela Graduation Suite (#220 — Closing Silo #5):
//! Exercises `HomeWorldSession`, `DualSuperblock`, `Pi5ResourceEnvelope`,
//! `Tick64`/`RolloverQueue`, and `HashlifeDagCache` directly on **REAL compiled
//! `.Wrela` worlds** (`cartridges/showcase/FrontierWorld.Wrela` and
//! `cartridges/bench_v2/phase40_watershed.Wrela`) executing through the verified
//! `wrela-oracle` (`ParIR -> Wasmtime`) pipeline.
//!
//! Zero standalone Rust mini-worlds or synthetic toy grids!

use std::path::PathBuf;
use std::process::Command;
use wrela_cli::inspect::WatchPrograms;
use wrela_cli::spatial_runtime::{
    measure_wrela_page_hashlife_dedup, run_cow_delta_wal_adversarial_every_page_dirty_control,
    run_live_wrela_bitslice_breach_control, run_live_wrela_bitslice_column_scan,
    run_live_wrela_bitslice_consensus3, run_live_wrela_coupled_ac8_profile,
    run_live_wrela_cow_delta_wal_benchmark, run_live_wrela_lightcone,
    run_live_wrela_lightcone_violation_control, run_live_wrela_parareal,
    verify_live_wasm_parir_parity, CompiledWrelaWorld, CoupledAc8WorldKind, LiveWrelaArchipelago,
    LiveWrelaPararealSystem, LiveWrelaSpatialSession, SpatialRuntimeError, WrelaCanonicalState,
    WrelaCoarsePredictor, WrelaDetectorState, WrelaFirstStopRule, WrelaTickInput,
    AC8_R9_CEILING_BYTES_PER_TICK, AC8_TARGET_TICKS_PER_SEC,
};
use wrela_gpu::{GpuContext, WrelaGpuSession};
use wrela_host::archipelago::ArchipelagoError;
use wrela_host::bitslice_exec::{BitSliceError, TritPlane64};
use wrela_host::fnv1a_64;
use wrela_host::hashlife_dag::DEFAULT_DAG_MAX_BYTES;
use wrela_host::lightcone_sched::{Box3D, BubbleScheduleConfig, LightConeError};
use wrela_host::parareal_sched::{run_serial, run_serial_windowed, HistoryCursor, PararealConfig};
use wrela_host::spatial_os::SpatialOsError;
use wrela_host::time_schedule::Tick64;
use wrela_host::{CartridgeManifest, WrelaHost};
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};
use wrela_tune::world::World;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn spawn_oracle_worker() -> OracleWorker {
    let oracle_bin = std::env::var_os("WRELA_ORACLE")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo_root().join("spec/.lake/build/bin/wrela-oracle"));
    OracleClient::discover(Some(oracle_bin.as_path()))
        .expect("wrela-oracle binary required")
        .spawn_worker()
        .expect("spawn wrela-oracle worker")
}

#[test]
fn phase44_frontier_world_spatial_os_power_loss_tear_cold_restore_and_branching() {
    let mut worker = spawn_oracle_worker();
    let path = repo_root().join("cartridges/showcase/FrontierWorld.Wrela");
    let compiled = CompiledWrelaWorld::compile_from_file(&mut worker, &path)
        .expect("compile FrontierWorld.Wrela via wrela-oracle");
    assert!(compiled.parir_verified);

    // 1. Validate real Pi 5 hardware resource envelope against compiled FrontierWorld sizes
    let env = compiled.pi5_envelope(2 * 1024 * 1024);
    env.validate().expect("FrontierWorld must fit Pi5 envelope");

    // 2. Verify live Wasmtime == ParIR bit-exactness over 8 ticks
    let (par_state_h, par_out_h) =
        verify_live_wasm_parir_parity(&compiled, &mut worker, 8, 1_000_000_000)
            .expect("FrontierWorld Wasmtime == ParIR parity");

    // 3. Uninterrupted 36-tick serial Wasmtime reference
    let mut ref_vm = compiled.instantiate(&compiled.init_state_bytes).unwrap();
    for _ in 0..36 {
        ref_vm.step_v2(1_000_000_000).unwrap();
    }
    let ref_state = ref_vm.state().to_vec();
    let ref_state_hash = fnv1a_64(&ref_state);
    let ref_output_hash = fnv1a_64(ref_vm.output());
    assert_ne!(ref_state, compiled.init_state_bytes);

    // 4. Live Spatial OS session: step 18 -> branch & return_home -> power-loss tear -> cold restore -> step 18!
    let mut live = LiveWrelaSpatialSession::new(compiled.clone(), 1_000_000_000).unwrap();
    live.step_ticks(18).unwrap();
    let tick18_state = live.active_vm.state().to_vec();
    let tick18_hash = live.active_state_hash();
    let tick18_gen = live.active_superblock_gen().unwrap();
    assert_eq!(live.tick64, Tick64::new(0, 18));
    assert_eq!(tick18_gen, 19);

    // 4a. Live CoW alternate history branch -> diverge 6 ticks -> return_home with PAUSED (Δτ = 0)
    live.branch_live("what_if_drought").unwrap();
    live.step_ticks(6).unwrap();
    assert_eq!(live.tick64, Tick64::new(0, 24));
    assert_ne!(live.active_state_hash(), tick18_hash);

    let branch_gen = live.active_superblock_gen().unwrap();
    let receipt = live.return_home_live().unwrap();
    assert_eq!(
        receipt.paused_child_branch.as_deref(),
        Some("what_if_drought")
    );
    assert!(receipt.child_paused_delta_tau_zero);
    assert_eq!(live.tick64, Tick64::new(0, 18));
    assert_eq!(live.active_vm.state(), tick18_state.as_slice());

    // Closing #239: `return_home_live()` commits a fresh monotonic DualSuperblock checkpoint
    // anchored directly on Home so an immediate power-loss tear recovers Home with zero extra step!
    let home_gen = live.active_superblock_gen().unwrap();
    assert_eq!(home_gen, branch_gen + 1);

    // 4b. Simulate sudden power loss mid-write while committing tick 19 immediately after return_home
    let tear = live.simulate_power_loss_tear_mid_write().unwrap();
    assert_eq!(tear.last_committed_gen, home_gen);
    assert_eq!(tear.last_committed_tick64, Tick64::new(0, 18));
    assert_eq!(tear.last_committed_state_hash, tick18_hash);
    assert_eq!(tear.lost_uncommitted_tick64, Tick64::new(0, 19));
    assert!(!live.durable_superblock.slots[tear.torn_slot_index].is_valid());

    // 4c. Brand-new cold restore from torn DualSuperblock + WAL -> resume 18 ticks -> exact match at tick 36!
    let (mut restored, report) = LiveWrelaSpatialSession::cold_restore(
        compiled.clone(),
        &live.durable_superblock,
        &live.wal,
        Some(home_gen),
        1_000_000_000,
    )
    .expect("cold restore from torn DualSuperblock must succeed on surviving valid slot");
    assert_eq!(report.restored_branch, "home");
    assert_eq!(report.restored_tick64, Tick64::new(0, 18));
    assert_eq!(report.restored_state_hash, tick18_hash);

    restored.step_ticks(18).unwrap();
    assert_eq!(restored.tick64, Tick64::new(0, 36));
    assert_eq!(restored.active_vm.state(), ref_state.as_slice());
    assert_eq!(restored.active_state_hash(), ref_state_hash);
    assert_eq!(restored.active_output_hash(), ref_output_hash);

    // 5. Four fail-closed negative controls:
    // 5a. Double-corrupted superblock rejected!
    let mut bad_sb = live.durable_superblock.clone();
    bad_sb.slots[0].checksum ^= 0xDEAD;
    bad_sb.slots[1].checksum ^= 0xBEEF;
    let err_corrupt =
        LiveWrelaSpatialSession::cold_restore(compiled.clone(), &bad_sb, &live.wal, None, 1_000_000_000)
            .err()
            .expect("double-corrupted superblock must fail closed");
    assert!(matches!(
        err_corrupt,
        SpatialRuntimeError::SpatialOs(SpatialOsError::SuperblockCorrupted(_))
    ));

    // 5b. Stale-epoch replay rejected!
    let err_stale = LiveWrelaSpatialSession::cold_restore(
        compiled.clone(),
        &live.durable_superblock,
        &live.wal,
        Some(home_gen + 1),
        1_000_000_000,
    )
    .err()
    .expect("stale superblock epoch must fail closed");
    assert!(matches!(
        err_stale,
        SpatialRuntimeError::StaleEpochRejected { .. }
    ));

    // 5c. 1-bit WAL state tampering rejected!
    let mut tampered_wal = live.wal.clone();
    let valid_wal_head = live.durable_superblock.recover_highest_valid().unwrap().wal_head;
    tampered_wal.get_mut(&valid_wal_head).unwrap().state_bytes[16] ^= 0x01;
    let err_tamper = LiveWrelaSpatialSession::cold_restore(
        compiled.clone(),
        &live.durable_superblock,
        &tampered_wal,
        None,
        1_000_000_000,
    )
    .err()
    .expect("1-bit tampered WAL state must fail closed");
    assert!(matches!(
        err_tamper,
        SpatialRuntimeError::CheckpointHashMismatch { .. }
    ));

    // 5d. S6 E5 mandatory stop seal blocks live stepping until explicit external authorization!
    restored.session.trigger_e5_stop("safety_audit_seal");
    let err_e5 = restored
        .step_ticks(1)
        .expect_err("E5 stop seal must block live Wrela stepping");
    assert!(matches!(
        err_e5,
        SpatialRuntimeError::SpatialOs(SpatialOsError::E5StopSealed { .. })
    ));
    restored.session.authorize_external_e5_resume();
    restored.step_ticks(1).unwrap();
    assert_eq!(restored.tick64, Tick64::new(0, 37));

    println!(
        "[PHASE44-LIVE-FRONTIER] state_bytes={} wasm_bytes={} parir_8t_hash={:#x} out={:#x} | torn_cold_restore_36t=BIT_EXACT ({:#x}) | pi5_active_ram_mb={:.1} seed_kb={:.1}",
        compiled.init_state_bytes.len(),
        compiled.wasm_bytes.len(),
        par_state_h,
        par_out_h,
        ref_state_hash,
        env.total_active_ram_bytes() as f64 / (1024.0 * 1024.0),
        env.seed_bundle_bytes as f64 / 1024.0
    );
}

#[test]
fn phase44_watershed_spatial_os_power_loss_tear_cold_restore_parity() {
    let mut worker = spawn_oracle_worker();
    let path = repo_root().join("cartridges/bench_v2/phase40_watershed.Wrela");
    let compiled = CompiledWrelaWorld::compile_from_file(&mut worker, &path)
        .expect("compile phase40_watershed.Wrela via wrela-oracle");
    assert!(compiled.parir_verified);

    // Validate real Pi 5 hardware resource envelope against compiled 64x64 Watershed sizes
    let env = compiled.pi5_envelope(4 * 1024 * 1024);
    env.validate()
        .expect("phase40_watershed must fit Pi5 envelope");

    // Verify live Wasmtime == ParIR bit-exactness over 2 ticks on the real 64x64 watershed
    let (par_h, _) = verify_live_wasm_parir_parity(&compiled, &mut worker, 2, 1_000_000_000)
        .expect("phase40_watershed Wasmtime == ParIR parity");

    // Uninterrupted 12-tick serial Wasmtime reference
    let mut ref_vm = compiled.instantiate(&compiled.init_state_bytes).unwrap();
    for _ in 0..12 {
        ref_vm.step_v2(1_000_000_000).unwrap();
    }
    let ref_state = ref_vm.state().to_vec();
    let ref_hash = fnv1a_64(&ref_state);
    let ref_out_hash = fnv1a_64(ref_vm.output());
    assert_ne!(ref_state, compiled.init_state_bytes);

    // Live Spatial OS session: 6 ticks -> power-loss tear mid-write -> cold restore -> 6 ticks!
    let mut live = LiveWrelaSpatialSession::new(compiled.clone(), 1_000_000_000).unwrap();
    live.step_ticks(6).unwrap();
    let gen6 = live.active_superblock_gen().unwrap();
    let hash6 = live.active_state_hash();

    let tear = live.simulate_power_loss_tear_mid_write().unwrap();
    assert_eq!(tear.last_committed_gen, gen6);
    assert_eq!(tear.last_committed_state_hash, hash6);
    assert!(!live.durable_superblock.slots[tear.torn_slot_index].is_valid());

    let (mut restored, rep) = LiveWrelaSpatialSession::cold_restore(
        compiled.clone(),
        &live.durable_superblock,
        &live.wal,
        Some(gen6),
        1_000_000_000,
    )
    .expect("cold restore on torn 64x64 phase40_watershed must succeed");
    assert_eq!(rep.restored_tick64, Tick64::new(0, 6));
    assert_eq!(rep.restored_state_hash, hash6);

    restored.step_ticks(6).unwrap();
    assert_eq!(restored.tick64, Tick64::new(0, 12));
    assert_eq!(restored.active_vm.state(), ref_state.as_slice());
    assert_eq!(restored.active_state_hash(), ref_hash);
    assert_eq!(restored.active_output_hash(), ref_out_hash);

    // Negative controls: stale epoch & double-corrupt superblock rejected!
    assert!(matches!(
        LiveWrelaSpatialSession::cold_restore(
            compiled.clone(),
            &live.durable_superblock,
            &live.wal,
            Some(gen6 + 1),
            1_000_000_000,
        ),
        Err(SpatialRuntimeError::StaleEpochRejected { .. })
    ));
    let mut bad = live.durable_superblock.clone();
    bad.slots[0].checksum ^= 1;
    bad.slots[1].checksum ^= 1;
    assert!(matches!(
        LiveWrelaSpatialSession::cold_restore(compiled.clone(), &bad, &live.wal, None, 1_000_000_000),
        Err(SpatialRuntimeError::SpatialOs(SpatialOsError::SuperblockCorrupted(_)))
    ));

    println!(
        "[PHASE44-LIVE-WATERSHED] state_bytes={} wasm_bytes={} parir_2t_hash={:#x} | torn_cold_restore_12t=BIT_EXACT ({:#x}) | pi5_active_ram_mb={:.1} seed_kb={:.1}",
        compiled.init_state_bytes.len(),
        compiled.wasm_bytes.len(),
        par_h,
        ref_hash,
        env.total_active_ram_bytes() as f64 / (1024.0 * 1024.0),
        env.seed_bundle_bytes as f64 / 1024.0
    );
}

#[test]
fn phase44_tick64_high_word_rollover_on_real_compiled_wrela_worlds() {
    let mut worker = spawn_oracle_worker();
    let worlds = [
        (
            "FrontierWorld",
            repo_root().join("cartridges/showcase/FrontierWorld.Wrela"),
        ),
        (
            "phase40_watershed",
            repo_root().join("cartridges/bench_v2/phase40_watershed.Wrela"),
        ),
    ];

    for (label, path) in worlds {
        let compiled = CompiledWrelaWorld::compile_from_file(&mut worker, &path).unwrap();

        // 1. Live session positioned at `2^32 - 2` (`Tick64 { hi: 0, lo: u32::MAX - 1 }`)
        let mut rollover = LiveWrelaSpatialSession::new(compiled.clone(), 1_000_000_000).unwrap();
        let start_t = Tick64::new(0, u32::MAX - 1);
        rollover.set_rollover_clock_position(start_t).unwrap();
        let due_a = rollover.schedule_delayed_work(3, 0xAA01).unwrap();
        let due_b = rollover.schedule_delayed_work(4, 0xBB02).unwrap();
        assert_eq!(due_a, Tick64::new(1, 1));
        assert_eq!(due_b, Tick64::new(1, 2));

        // Step tick 1: 2^32 - 2 -> 2^32 - 1 (`(0, u32::MAX)`), no delayed work due yet
        let fired1 = rollover.step_ticks(1).unwrap();
        assert_eq!(rollover.tick64, Tick64::new(0, u32::MAX));
        assert!(fired1.is_empty());

        // Step tick 2: 2^32 - 1 -> 2^32 (`(1, 0)`), exact low-word wrap + periodic @4/@16/@64 active!
        let fired2 = rollover.step_ticks(1).unwrap();
        assert_eq!(rollover.tick64, Tick64::new(1, 0));
        assert_eq!(rollover.tick64.to_u64(), 1u64 << 32);
        assert!(rollover.tick64.periodic_active(4));
        assert!(rollover.tick64.periodic_active(16));
        assert!(rollover.tick64.periodic_active(64));
        assert!(fired2.is_empty());

        // Step tick 3: 2^32 -> 2^32 + 1 (`(1, 1)`), `due_a` MUST fire strictly here!
        let fired3 = rollover.step_ticks(1).unwrap();
        assert_eq!(rollover.tick64, Tick64::new(1, 1));
        assert_eq!(fired3.len(), 1);
        assert_eq!(fired3[0].payload, 0xAA01);
        assert_eq!(fired3[0].due, Tick64::new(1, 1));

        // Step tick 4: 2^32 + 1 -> 2^32 + 2 (`(1, 2)`), `due_b` MUST fire strictly here!
        let fired4 = rollover.step_ticks(1).unwrap();
        assert_eq!(rollover.tick64, Tick64::new(1, 2));
        assert_eq!(fired4.len(), 1);
        assert_eq!(fired4[0].payload, 0xBB02);

        // 2. Compare physical state `state[4..]` across `2^32 - 2 -> 2^32 + 2` against matched
        //    residue-mod-64 control `62 -> 66`: proves real `.Wrela` periodic clocks are 100%
        //    invariant across 32-bit wrap!
        let mut mod64_ctrl = LiveWrelaSpatialSession::new(compiled.clone(), 1_000_000_000).unwrap();
        mod64_ctrl
            .set_rollover_clock_position(Tick64::new(0, 62))
            .unwrap();
        mod64_ctrl.step_ticks(4).unwrap();
        assert_eq!(mod64_ctrl.tick64, Tick64::new(0, 66));

        let rollover_phys_hash = fnv1a_64(&rollover.active_vm.state()[4..]);
        let mod64_phys_hash = fnv1a_64(&mod64_ctrl.active_vm.state()[4..]);
        assert_eq!(
            &rollover.active_vm.state()[4..],
            &mod64_ctrl.active_vm.state()[4..],
            "{label}: physical state diverged across 2^32 rollover vs matched mod-64 phase!"
        );

        println!(
            "[PHASE44-LIVE-ROLLOVER] world={} 2^32-2->2^32+2 final=({},{}) delayed_queue=EXACT phys_state_vs_mod64=BIT_EXACT ({:#x})",
            label, rollover.tick64.hi, rollover.tick64.lo, rollover_phys_hash
        );
        let _ = mod64_phys_hash;
    }
}

#[test]
fn phase44_hashlife_dag_real_wrela_state_page_dedup_and_collision_control() {
    let mut worker = spawn_oracle_worker();

    // 1. Real FrontierWorld.Wrela (128 ticks = 2 full 64-tick clock cycles, 256 B pages)
    let fw_path = repo_root().join("cartridges/showcase/FrontierWorld.Wrela");
    let fw = CompiledWrelaWorld::compile_from_file(&mut worker, &fw_path).unwrap();
    let fw_rep = measure_wrela_page_hashlife_dedup(
        &fw,
        128,
        64,
        64,
        DEFAULT_DAG_MAX_BYTES,
        false,
        1_000_000_000,
    )
    .unwrap();
    assert!(fw_rep.total_page_observations > 0);
    assert_eq!(
        fw_rep.content_dedup_hits + fw_rep.content_unique_pages,
        fw_rep.total_page_observations
    );
    assert_eq!(
        fw_rep.transition_hits + fw_rep.transition_misses,
        fw_rep.total_page_observations
    );
    assert_eq!(
        fw_rep.bit_exact_transition_hits + fw_rep.cross_page_halo_mismatches,
        fw_rep.transition_hits
    );
    assert!(
        fw_rep.content_dedup_ratio() > 10.0,
        "expected strong content-addressed page dedup across 128 FrontierWorld ticks"
    );
    assert!(
        fw_rep.transition_hits > 0 && fw_rep.bit_exact_transition_hits > 0,
        "expected real Cycle-2 transition hits across 128 ticks (2 x 64-tick clock cycles)"
    );

    // Forced-hash-collision negative control on 8 ticks (2,048 page obs) of real FrontierWorld!
    let fw_8_ref = measure_wrela_page_hashlife_dedup(
        &fw,
        8,
        4,
        64,
        DEFAULT_DAG_MAX_BYTES,
        false,
        1_000_000_000,
    )
    .unwrap();
    let fw_8_coll = measure_wrela_page_hashlife_dedup(
        &fw,
        8,
        4,
        64,
        DEFAULT_DAG_MAX_BYTES,
        true,
        1_000_000_000,
    )
    .unwrap();
    assert!(
        fw_8_coll.hash_collisions_resolved > 0,
        "forced hash collision control must resolve real structural collisions"
    );
    assert_eq!(fw_8_coll.content_dedup_hits, fw_8_ref.content_dedup_hits);
    assert_eq!(fw_8_coll.transition_hits, fw_8_ref.transition_hits);
    assert_eq!(
        fw_8_coll.bit_exact_transition_hits,
        fw_8_ref.bit_exact_transition_hits
    );
    assert_eq!(
        fw_8_coll.cross_page_halo_mismatches,
        fw_8_ref.cross_page_halo_mismatches
    );

    // 2. Real 64x64 phase40_watershed.Wrela (16 ticks = 4 x 4-tick cycles, 1,024 B pages)
    let ws_path = repo_root().join("cartridges/bench_v2/phase40_watershed.Wrela");
    let ws = CompiledWrelaWorld::compile_from_file(&mut worker, &ws_path).unwrap();
    let ws_rep = measure_wrela_page_hashlife_dedup(
        &ws,
        16,
        4,
        256,
        DEFAULT_DAG_MAX_BYTES,
        false,
        1_000_000_000,
    )
    .unwrap();
    assert!(ws_rep.total_page_observations > 0);
    assert_eq!(
        ws_rep.content_dedup_hits + ws_rep.content_unique_pages,
        ws_rep.total_page_observations
    );
    assert_eq!(
        ws_rep.transition_hits + ws_rep.transition_misses,
        ws_rep.total_page_observations
    );
    assert_eq!(
        ws_rep.bit_exact_transition_hits + ws_rep.cross_page_halo_mismatches,
        ws_rep.transition_hits
    );
    assert!(ws_rep.content_dedup_ratio() > 2.0);
    assert!(ws_rep.transition_hits > 0);

    for r in [&fw_rep, &ws_rep] {
        println!(
            "[PHASE44-LIVE-HASHLIFE-DEDUP] world={} ticks={} period={} state_B={} pages/t={} obs={} | content_unique={} dedup={:.2}x | trans_hits={} ({:.1}%) exact_trans={} ({:.1}%) halo_mismatches={} quiescent={} | peak_dag_kb={:.1} wasm_us={} dag_us={} overhead={:.2}x",
            r.world_name,
            r.ticks_measured,
            r.clock_period,
            r.state_bytes,
            r.pages_per_tick,
            r.total_page_observations,
            r.content_unique_pages,
            r.content_dedup_ratio(),
            r.transition_hits,
            r.transition_hit_rate() * 100.0,
            r.bit_exact_transition_hits,
            r.bit_exact_transition_rate() * 100.0,
            r.cross_page_halo_mismatches,
            r.unchanged_quiescent_pages,
            r.peak_dag_bytes as f64 / 1024.0,
            r.wasm_step_us,
            r.dag_lookup_insert_us,
            r.dag_overhead_ratio_vs_wasm()
        );
    }
    println!(
        "[PHASE44-LIVE-HASHLIFE-COLLISION-CTRL] world=FrontierWorld (8t) forced_collisions_resolved={} exact_eq_checks={} hits_preserved={}",
        fw_8_coll.hash_collisions_resolved,
        fw_8_coll.exact_comparisons,
        fw_8_coll.transition_hits == fw_8_ref.transition_hits
            && fw_8_coll.content_dedup_hits == fw_8_ref.content_dedup_hits
    );
}


#[test]
fn phase44_archipelago_cow_64_live_wrela_islands_isolation_and_compression() {
    let mut worker = spawn_oracle_worker();

    // =========================================================================
    // A. Real compiled `FrontierWorld.Wrela`: 64 live CoW islands across 4
    //    distinct physical astronomical/hydrological regimes (daylight,
    //    planetary night, disk-overlap solar eclipse, heavy rain storm).
    // =========================================================================
    let fw_path = repo_root().join("cartridges/showcase/FrontierWorld.Wrela");
    let fw = CompiledWrelaWorld::compile_from_file(&mut worker, &fw_path)
        .expect("compile FrontierWorld.Wrela");
    let mut fw_arch = LiveWrelaArchipelago::new(fw.clone(), 64, 64, 1_000_000_000).unwrap();

    // Initial CoW state: 0 private pages across all 64 islands.
    let fw_init_rep = fw_arch.memory_report();
    assert_eq!(fw_init_rep.total_private_pages, 0);
    assert!(fw_init_rep.compression_ratio() > 20.0);

    // Localized intervention on islands 48..64 (adjusting initial sky_vapor[0] / surface_water[0]
    // while preserving exact water conservation +0 net); island 0 MUST have 0-byte bleed!
    for id in 48..64 {
        let sv0 = fw_arch.read_island_field_i32(id, "sky_vapor", 0).unwrap();
        let sw0 = fw_arch.read_island_field_i32(id, "surface_water", 0).unwrap();
        fw_arch
            .write_island_field_i32(id, "sky_vapor", 0, sv0 - 10)
            .unwrap();
        fw_arch
            .write_island_field_i32(id, "surface_water", 0, sw0 + 10)
            .unwrap();
    }
    assert_eq!(
        fw_arch.islands[0].overlay.private_page_count(),
        0,
        "intervening on islands 48..64 must not fault any private CoW page on island 0"
    );
    assert_eq!(
        fw_arch.materialize_island_state(0).unwrap(),
        fw.init_state_bytes,
        "zero-telepathy violation: island 0 bytes mutated by interventions on other islands!"
    );

    // Step ALL 64 live FrontierWorld islands 12 ticks each across 4 real physical regimes:
    let drive_day: i32 = 4 | (43 << 8) | (180 << 16);
    let drive_night: i32 = drive_day | (32 << 24);
    let drive_eclipse: i32 = drive_day | (1 << 30);
    let drive_storm: i32 = 16 | (43 << 8) | (180 << 16);
    let regimes = [
        (0..16usize, drive_day),
        (16..32usize, drive_night),
        (32..48usize, drive_eclipse),
        (48..64usize, drive_storm),
    ];
    for (range, drive) in &regimes {
        let payload = drive.to_le_bytes();
        for id in range.clone() {
            fw_arch
                .step_island(id, 12, Some(("env_drive", &payload)))
                .unwrap();
        }
    }

    // Verify deterministic within-regime parity and cross-regime physical divergence:
    let h_day = fw_arch.islands[0].state_hash;
    let h_night = fw_arch.islands[16].state_hash;
    let h_eclipse = fw_arch.islands[32].state_hash;
    let h_storm = fw_arch.islands[48].state_hash;
    for id in 0..16 {
        assert_eq!(fw_arch.islands[id].state_hash, h_day);
    }
    for id in 16..32 {
        assert_eq!(fw_arch.islands[id].state_hash, h_night);
    }
    for id in 32..48 {
        assert_eq!(fw_arch.islands[id].state_hash, h_eclipse);
    }
    for id in 48..64 {
        assert_eq!(fw_arch.islands[id].state_hash, h_storm);
    }
    assert_ne!(h_day, h_night);
    assert_ne!(h_day, h_eclipse);
    assert_ne!(h_day, h_storm);
    assert_ne!(h_night, h_eclipse);

    // Verify physical astronomical causality on live CoW island fields:
    let ins_day = fw_arch
        .read_island_field_i32(0, "astro_insolation", 0)
        .unwrap();
    let ins_night = fw_arch
        .read_island_field_i32(16, "astro_insolation", 0)
        .unwrap();
    let wood_day = fw_arch.read_island_field_i32(0, "plant_wood", 0).unwrap();
    let wood_night = fw_arch.read_island_field_i32(16, "plant_wood", 0).unwrap();
    let wood_eclipse = fw_arch.read_island_field_i32(32, "plant_wood", 0).unwrap();
    assert_eq!(ins_day, 256);
    assert_eq!(ins_night, 0);
    assert!(wood_day > wood_night, "daylight wood ({wood_day}) must exceed night ({wood_night})");
    assert!(
        wood_day > wood_eclipse,
        "daylight wood ({wood_day}) must exceed eclipse ({wood_eclipse})"
    );

    // Verify 100% bit-exact parity of sampled islands from ALL 4 regimes against brand-new
    // independent standalone `WrelaInstance`s!
    let samples = [
        (0usize, drive_day, false),
        (16usize, drive_night, false),
        (32usize, drive_eclipse, false),
        (48usize, drive_storm, true),
    ];
    for (id, drive, intervened) in samples {
        let mut ref_vm = fw.instantiate(&fw.init_state_bytes).unwrap();
        if intervened {
            let sv_off = fw.state_column_i32_offset("sky_vapor", 0).unwrap();
            let sw_off = fw.state_column_i32_offset("surface_water", 0).unwrap();
            let sv0 = i32::from_le_bytes(ref_vm.state()[sv_off..sv_off + 4].try_into().unwrap());
            let sw0 = i32::from_le_bytes(ref_vm.state()[sw_off..sw_off + 4].try_into().unwrap());
            ref_vm.state_mut()[sv_off..sv_off + 4].copy_from_slice(&(sv0 - 10).to_le_bytes());
            ref_vm.state_mut()[sw_off..sw_off + 4].copy_from_slice(&(sw0 + 10).to_le_bytes());
        }
        let payload = drive.to_le_bytes();
        for _ in 0..12 {
            assert!(ref_vm.push_channel("env_drive", &payload).unwrap());
            ref_vm.step_v2(1_000_000_000).unwrap();
        }
        let isl_state = fw_arch.materialize_island_state(id).unwrap();
        assert_eq!(
            isl_state.as_slice(),
            ref_vm.state(),
            "FrontierWorld CoW island {id} diverged from independent standalone WrelaInstance!"
        );
    }

    // Fail-closed unknown island negative control:
    assert!(matches!(
        fw_arch.step_island(999, 1, None),
        Err(SpatialRuntimeError::Archipelago(
            ArchipelagoError::UnknownIsland(999)
        ))
    ));

    let fw_rep = fw_arch.memory_report();
    assert!(
        fw_rep.compression_ratio() > 1.5,
        "expected real CoW compression even with all 64 FrontierWorld islands active, got {:.2}x",
        fw_rep.compression_ratio()
    );

    // =========================================================================
    // B. Real compiled 64x64 `phase40_watershed.Wrela`: 64 live CoW islands
    //    (112.0 MiB unshared dense state!), localized perturbations across
    //    islands 1..63, 8 active islands stepped 4 live Wasmtime ticks each,
    //    0-byte cross-island bleed on untouched island 0, bit-exact parity.
    // =========================================================================
    let ws_path = repo_root().join("cartridges/bench_v2/phase40_watershed.Wrela");
    let ws = CompiledWrelaWorld::compile_from_file(&mut worker, &ws_path)
        .expect("compile phase40_watershed.Wrela");
    let mut ws_arch = LiveWrelaArchipelago::new(ws.clone(), 64, 256, 1_000_000_000).unwrap();

    // Perturb islands 1..63 on distinct cells (leaving island 0 completely untouched!)
    for id in 1..64usize {
        let cell = (id * 37) % 4096;
        let w0 = ws_arch.read_island_field_i32(id, "water", cell).unwrap();
        let h0 = ws_arch.read_island_field_i32(id, "heat", cell).unwrap();
        ws_arch
            .write_island_field_i32(id, "water", cell, w0 + (id as i32))
            .unwrap();
        ws_arch
            .write_island_field_i32(id, "heat", cell, h0 + 50)
            .unwrap();
    }
    assert_eq!(ws_arch.islands[0].overlay.private_page_count(), 0);
    assert_eq!(
        ws_arch.materialize_island_state(0).unwrap(),
        ws.init_state_bytes
    );

    // Step 8 distinct active islands across 4 live Wasmtime ticks each:
    let active_ws_islands = [1usize, 8, 16, 24, 32, 40, 48, 56];
    for &id in &active_ws_islands {
        ws_arch.step_island(id, 4, None).unwrap();
    }

    // Island 0 MUST remain bit-for-bit untouched with 0 private CoW pages!
    assert_eq!(ws_arch.islands[0].overlay.private_page_count(), 0);
    assert_eq!(
        ws_arch.materialize_island_state(0).unwrap(),
        ws.init_state_bytes,
        "zero-telepathy violation on 64x64 watershed island 0!"
    );

    // Verify 100% bit-exact parity of active islands 1 and 32 against independent standalone VMs:
    for &id in &[1usize, 32usize] {
        let cell = (id * 37) % 4096;
        let mut ref_vm = ws.instantiate(&ws.init_state_bytes).unwrap();
        let w_off = ws.state_column_i32_offset("water", cell).unwrap();
        let h_off = ws.state_column_i32_offset("heat", cell).unwrap();
        let w0 = i32::from_le_bytes(ref_vm.state()[w_off..w_off + 4].try_into().unwrap());
        let h0 = i32::from_le_bytes(ref_vm.state()[h_off..h_off + 4].try_into().unwrap());
        ref_vm.state_mut()[w_off..w_off + 4].copy_from_slice(&(w0 + (id as i32)).to_le_bytes());
        ref_vm.state_mut()[h_off..h_off + 4].copy_from_slice(&(h0 + 50).to_le_bytes());
        for _ in 0..4 {
            ref_vm.step_v2(1_000_000_000).unwrap();
        }
        let isl_state = ws_arch.materialize_island_state(id).unwrap();
        assert_eq!(
            isl_state.as_slice(),
            ref_vm.state(),
            "phase40_watershed CoW island {id} diverged from independent standalone WrelaInstance!"
        );
    }
    assert_ne!(
        ws_arch.islands[1].state_hash,
        ws_arch.islands[32].state_hash
    );

    let ws_rep = ws_arch.memory_report();
    assert!(
        ws_rep.compression_ratio() > 5.0,
        "expected >5x CoW compression on 64-island 112 MiB watershed, got {:.2}x",
        ws_rep.compression_ratio()
    );

    for (tag, rep) in [
        ("FrontierWorld(64/64_active_12t)", &fw_rep),
        ("phase40_watershed(64_isl_8_active_4t)", &ws_rep),
    ] {
        println!(
            "[PHASE44-LIVE-ARCHIPELAGO-COW] {} islands={} state_B={} | dense_mb={:.2} actual_mb={:.2} (base_mb={:.2} priv_mb={:.2} idx_kb={:.1}) | compression={:.2}x | shared_pages={} priv_pages={}",
            tag,
            rep.host_report.num_islands,
            rep.state_bytes_per_island,
            rep.host_report.unshared_dense_bytes as f64 / (1024.0 * 1024.0),
            rep.host_report.total_actual_bytes as f64 / (1024.0 * 1024.0),
            rep.host_report.shared_base_bytes as f64 / (1024.0 * 1024.0),
            rep.host_report.total_private_cow_bytes as f64 / (1024.0 * 1024.0),
            rep.host_report.total_index_overhead_bytes as f64 / 1024.0,
            rep.compression_ratio(),
            rep.total_shared_pages,
            rep.total_private_pages
        );
    }
}

#[test]
fn phase44_parareal_live_wrela_convergence_mid_horizon_shock_and_collision_control() {
    let mut worker = spawn_oracle_worker();
    let fw_path = repo_root().join("cartridges/showcase/FrontierWorld.Wrela");
    let fw = CompiledWrelaWorld::compile_from_file(&mut worker, &fw_path)
        .expect("compile FrontierWorld.Wrela");

    let drive_day: i32 = 4 | (43 << 8) | (180 << 16);
    let drive_night_shock: i32 = 12 | (43 << 8) | (180 << 16) | (32 << 24);
    let make_inputs = |n: usize, shock_from: Option<usize>| -> Vec<WrelaTickInput> {
        (0..n)
            .map(|t| {
                let drv = match shock_from {
                    Some(s) if t >= s => drive_night_shock,
                    _ => drive_day,
                };
                WrelaTickInput {
                    tick_index: t,
                    channel_push: Some(("env_drive".to_string(), drv.to_le_bytes().to_vec())),
                }
            })
            .collect()
    };

    let day_64 = make_inputs(64, None);
    let shock_64 = make_inputs(64, Some(20));
    let warm_baseline_64 =
        LiveWrelaPararealSystem::record_warm_baseline(&fw, &day_64, 1_000_000_000).unwrap();

    // Independent uninterrupted standalone Wasmtime references (unshocked vs shocked at tick 20):
    let run_standalone_ref = |inputs: &[WrelaTickInput]| -> Vec<u8> {
        let mut vm = fw.instantiate(&fw.init_state_bytes).unwrap();
        for inp in inputs {
            if let Some((ch, bytes)) = &inp.channel_push {
                assert!(vm.push_channel(ch, bytes).unwrap());
            }
            vm.step_v2(1_000_000_000).unwrap();
        }
        vm.state().to_vec()
    };
    let standalone_day_64 = run_standalone_ref(&day_64);
    let standalone_shock_64 = run_standalone_ref(&shock_64);
    assert_ne!(
        standalone_day_64, standalone_shock_64,
        "mid-horizon night+storm shock at tick 20 must physically alter FrontierWorld state"
    );

    let cfg_64 = PararealConfig {
        window_size: 8,
        max_windows: 8,
        max_iterations: 16,
        num_threads: 4,
        adaptive_backoff: false,
        disable_serial_fallback: true,
        force_hash_collision: false,
    };

    // 1. Naive `ClockAdvanceOnly` coarse predictor (64 ticks, W=8, 4 threads) -> BIT-EXACT!
    let sys_naive =
        LiveWrelaPararealSystem::new(fw.clone(), 1_000_000_000, WrelaCoarsePredictor::ClockAdvanceOnly);
    let rep_naive = run_live_wrela_parareal(&sys_naive, &day_64, cfg_64.clone()).unwrap();
    assert!(rep_naive.bit_exact_state && rep_naive.bit_exact_events && rep_naive.bit_exact_stop);
    assert_eq!(rep_naive.metrics.serial_fallback_ticks, 0);
    assert_eq!(rep_naive.final_state_hash, fnv1a_64(&standalone_day_64));

    // 2. Corrupted `AdversarialCorruptByte` coarse predictor -> STILL 100% BIT-EXACT!
    let water_off = fw.state_column_i32_offset("surface_water", 0).unwrap();
    let sys_corrupt = LiveWrelaPararealSystem::new(
        fw.clone(),
        1_000_000_000,
        WrelaCoarsePredictor::AdversarialCorruptByte {
            byte_offset: water_off,
            xor_mask: 0x5A,
        },
    );
    let rep_corrupt = run_live_wrela_parareal(&sys_corrupt, &day_64, cfg_64.clone()).unwrap();
    assert!(rep_corrupt.bit_exact_state && rep_corrupt.bit_exact_events && rep_corrupt.bit_exact_stop);
    assert_eq!(rep_corrupt.metrics.serial_fallback_ticks, 0);
    assert_eq!(rep_corrupt.final_state_hash, fnv1a_64(&standalone_day_64));

    // 3. `WarmBaselineTrajectory` + Mid-Horizon Shock at tick 20:
    //    Pre-shock windows 1 & 2 accept speculatively; boundary 24 rejects unshocked baseline,
    //    rolls back suffix windows 3..7, and re-converges 100% BIT-EXACT to shocked serial!
    let sys_shock =
        LiveWrelaPararealSystem::new(fw.clone(), 1_000_000_000, warm_baseline_64.clone());
    let rep_shock = run_live_wrela_parareal(&sys_shock, &shock_64, cfg_64.clone()).unwrap();
    assert!(rep_shock.bit_exact_state && rep_shock.bit_exact_events && rep_shock.bit_exact_stop);
    assert_eq!(rep_shock.metrics.serial_fallback_ticks, 0);
    assert!(
        rep_shock.metrics.speculative_windows_accepted >= 2,
        "pre-shock windows 1 & 2 should accept speculatively, got {}",
        rep_shock.metrics.speculative_windows_accepted
    );
    assert!(
        rep_shock.metrics.speculative_windows_rolled_back >= 5,
        "mid-horizon shock at tick 20 must roll back post-shock windows 3..7, got {}",
        rep_shock.metrics.speculative_windows_rolled_back
    );
    assert_eq!(rep_shock.final_state_hash, fnv1a_64(&standalone_shock_64));
    assert_ne!(rep_shock.final_state_hash, fnv1a_64(&standalone_day_64));

    // 4. Forced hash-collision negative control (`force_hash_collision = true`):
    //    Proves exact 65,536-byte structural `Eq` catches EVERY forced boundary hash collision!
    let mut cfg_coll = cfg_64.clone();
    cfg_coll.force_hash_collision = true;
    let rep_coll = run_live_wrela_parareal(&sys_shock, &shock_64, cfg_coll).unwrap();
    assert!(rep_coll.bit_exact_state && rep_coll.bit_exact_events && rep_coll.bit_exact_stop);
    assert!(
        rep_coll.metrics.hash_collisions_caught > 0,
        "forced hash collision control must catch real structural mismatches on 65 KB FrontierWorld state"
    );
    assert_eq!(rep_coll.final_state_hash, fnv1a_64(&standalone_shock_64));

    // 5. Real `.Wrela` S6 `FirstStop` early-stop rollback control (stop as soon as plant_wood[0] >= 8):
    let wood_off = fw.state_column_i32_offset("plant_wood", 0).unwrap();
    let sys_stop = LiveWrelaPararealSystem::new(fw.clone(), 1_000_000_000, warm_baseline_64)
        .with_first_stop_rule(WrelaFirstStopRule {
            byte_offset: wood_off,
            threshold_ge: 8,
            reason: "wood_threshold_reached".to_string(),
        });
    let rep_stop = run_live_wrela_parareal(&sys_stop, &day_64, cfg_64).unwrap();
    assert!(rep_stop.bit_exact_state && rep_stop.bit_exact_events && rep_stop.bit_exact_stop);
    assert!(
        rep_stop.stop_event.is_some(),
        "plant_wood[0] >= 8 FirstStop must fire within 64 daylight ticks"
    );
    assert!(
        rep_stop.metrics.early_stop_rollbacks > 0
            && rep_stop.metrics.speculative_windows_rolled_back > 0,
        "FirstStop inside an early window must roll back speculative suffix windows"
    );

    // 6. Steady-state warm parallel sweep (256 ticks = 8 x 32-tick windows across 4 threads):
    //    Verifies 1-iteration parallel convergence on real compiled FrontierWorld.Wrela and
    //    reports honest measured wall-clock speedup (no inflation!).
    let day_256 = make_inputs(256, None);
    let warm_256 =
        LiveWrelaPararealSystem::record_warm_baseline(&fw, &day_256, 1_000_000_000).unwrap();
    let sys_warm_256 =
        LiveWrelaPararealSystem::new_with_workers(fw.clone(), 4, 1_000_000_000, warm_256).unwrap();
    let cfg_256 = PararealConfig {
        window_size: 32,
        max_windows: 8,
        max_iterations: 8,
        num_threads: 4,
        adaptive_backoff: false,
        disable_serial_fallback: true,
        force_hash_collision: false,
    };
    let rep_warm_256 = run_live_wrela_parareal(&sys_warm_256, &day_256, cfg_256).unwrap();
    assert!(rep_warm_256.bit_exact_state && rep_warm_256.bit_exact_events && rep_warm_256.bit_exact_stop);
    assert_eq!(rep_warm_256.metrics.iterations, 1);
    assert_eq!(rep_warm_256.metrics.speculative_windows_accepted, 7);
    assert_eq!(rep_warm_256.metrics.speculative_windows_rolled_back, 0);
    assert_eq!(rep_warm_256.cold_jit_compiles, 1);
    assert_eq!(rep_warm_256.runtime_jit_compiles, 0);

    // 6b. Longer horizon warm steady-state sweeps on `FrontierWorld.Wrela` (1,024 ticks: 4T & 8T)
    let day_1024 = make_inputs(1024, None);
    let warm_1024 =
        LiveWrelaPararealSystem::record_warm_baseline(&fw, &day_1024, 1_000_000_000).unwrap();
    let sys_warm_1024_4t =
        LiveWrelaPararealSystem::new_with_workers(fw.clone(), 4, 1_000_000_000, warm_1024.clone())
            .unwrap();
    let cfg_1024_4t = PararealConfig {
        window_size: 128,
        max_windows: 8,
        max_iterations: 8,
        num_threads: 4,
        adaptive_backoff: false,
        disable_serial_fallback: true,
        force_hash_collision: false,
    };
    let rep_warm_1024_4t =
        run_live_wrela_parareal(&sys_warm_1024_4t, &day_1024, cfg_1024_4t).unwrap();
    assert!(rep_warm_1024_4t.bit_exact_state && rep_warm_1024_4t.bit_exact_events && rep_warm_1024_4t.bit_exact_stop);
    assert_eq!(rep_warm_1024_4t.metrics.iterations, 1);
    assert_eq!(rep_warm_1024_4t.metrics.speculative_windows_accepted, 7);
    assert_eq!(rep_warm_1024_4t.metrics.speculative_windows_rolled_back, 0);
    assert_eq!(rep_warm_1024_4t.cold_jit_compiles, 1);
    assert_eq!(rep_warm_1024_4t.runtime_jit_compiles, 0);
    assert_eq!(rep_warm_1024_4t.per_tick_state_allocs, 0);

    let sys_warm_1024_8t =
        LiveWrelaPararealSystem::new_with_workers(fw.clone(), 8, 1_000_000_000, warm_1024).unwrap();
    let cfg_1024_8t = PararealConfig {
        window_size: 64,
        max_windows: 16,
        max_iterations: 8,
        num_threads: 8,
        adaptive_backoff: false,
        disable_serial_fallback: true,
        force_hash_collision: false,
    };
    let rep_warm_1024_8t =
        run_live_wrela_parareal(&sys_warm_1024_8t, &day_1024, cfg_1024_8t).unwrap();
    assert!(rep_warm_1024_8t.bit_exact_state && rep_warm_1024_8t.bit_exact_events && rep_warm_1024_8t.bit_exact_stop);
    assert_eq!(rep_warm_1024_8t.metrics.iterations, 1);
    assert_eq!(rep_warm_1024_8t.metrics.speculative_windows_accepted, 15);
    assert_eq!(rep_warm_1024_8t.metrics.speculative_windows_rolled_back, 0);
    assert_eq!(rep_warm_1024_8t.cold_jit_compiles, 2);
    assert_eq!(rep_warm_1024_8t.runtime_jit_compiles, 0);
    assert_eq!(rep_warm_1024_8t.per_tick_state_allocs, 0);
    assert_eq!(rep_warm_1024_8t.final_state_hash, rep_warm_1024_4t.final_state_hash);

    // Explicit `fine_window == tick-by-tick run_serial` equivalence check (including FirstStop!):
    let fw_init_cur = HistoryCursor::new(
        WrelaCanonicalState::from_vec(fw.init_state_bytes.clone()),
        WrelaDetectorState::default(),
    );
    let fw_tick_ref = run_serial(&sys_stop, fw_init_cur.clone(), &day_64);
    let fw_win_ref = run_serial_windowed(&sys_stop, fw_init_cur, &day_64);
    assert_eq!(
        fw_win_ref, fw_tick_ref,
        "zero-alloc fine_window must match tick-by-tick run_serial bit-exact (incl. FirstStop)"
    );

    // 7. Real compiled 64x64 `phase40_watershed.Wrela` (1,835,008 B = 1.75 MiB state!):
    //    Zero-alloc `fine_window` eliminates per-tick 1.83 MB glibc mmap TLB shootdowns!
    //    Measured across BOTH 4 workers (jit=1/0) AND 8 workers (jit=2/0) over 256 ticks,
    //    plus forced hash-collision negative control and `fine_window == run_serial` parity!
    let ws_path = repo_root().join("cartridges/bench_v2/phase40_watershed.Wrela");
    let ws = CompiledWrelaWorld::compile_from_file(&mut worker, &ws_path)
        .expect("compile phase40_watershed.Wrela");
    let ws_inputs_256: Vec<WrelaTickInput> = (0..256)
        .map(|t| WrelaTickInput {
            tick_index: t,
            channel_push: None,
        })
        .collect();
    let ws_warm_256 =
        LiveWrelaPararealSystem::record_warm_baseline(&ws, &ws_inputs_256, 1_000_000_000).unwrap();

    // Explicit `fine_window == tick-by-tick run_serial` equivalence on 1.83 MB watershed (4 ticks):
    let sys_ws_4t =
        LiveWrelaPararealSystem::new_with_workers(ws.clone(), 4, 1_000_000_000, ws_warm_256.clone())
            .unwrap();
    let ws_init_cur = HistoryCursor::new(
        WrelaCanonicalState::from_vec(ws.init_state_bytes.clone()),
        WrelaDetectorState::default(),
    );
    let ws_tick_ref = run_serial(&sys_ws_4t, ws_init_cur.clone(), &ws_inputs_256[..4]);
    let ws_win_ref = run_serial_windowed(&sys_ws_4t, ws_init_cur, &ws_inputs_256[..4]);
    assert_eq!(
        ws_win_ref, ws_tick_ref,
        "1.83 MB watershed fine_window must match tick-by-tick run_serial bit-exact"
    );

    let cfg_ws_256_4t = PararealConfig {
        window_size: 32,
        max_windows: 8,
        max_iterations: 8,
        num_threads: 4,
        adaptive_backoff: false,
        disable_serial_fallback: true,
        force_hash_collision: false,
    };
    let rep_ws_256_4t =
        run_live_wrela_parareal(&sys_ws_4t, &ws_inputs_256, cfg_ws_256_4t).unwrap();
    assert!(rep_ws_256_4t.bit_exact_state && rep_ws_256_4t.bit_exact_events && rep_ws_256_4t.bit_exact_stop);
    assert_eq!(rep_ws_256_4t.metrics.iterations, 1);
    assert_eq!(rep_ws_256_4t.metrics.speculative_windows_accepted, 7);
    assert_eq!(rep_ws_256_4t.metrics.speculative_windows_rolled_back, 0);
    assert_eq!(rep_ws_256_4t.cold_jit_compiles, 1);
    assert_eq!(rep_ws_256_4t.runtime_jit_compiles, 0);
    assert_eq!(rep_ws_256_4t.per_tick_state_allocs, 0);

    let sys_ws_8t =
        LiveWrelaPararealSystem::new_with_workers(ws.clone(), 8, 1_000_000_000, ws_warm_256)
            .unwrap();
    let cfg_ws_256_8t = PararealConfig {
        window_size: 32,
        max_windows: 8,
        max_iterations: 8,
        num_threads: 8,
        adaptive_backoff: false,
        disable_serial_fallback: true,
        force_hash_collision: false,
    };
    let rep_ws_256_8t =
        run_live_wrela_parareal(&sys_ws_8t, &ws_inputs_256, cfg_ws_256_8t).unwrap();
    assert!(rep_ws_256_8t.bit_exact_state && rep_ws_256_8t.bit_exact_events && rep_ws_256_8t.bit_exact_stop);
    assert_eq!(rep_ws_256_8t.metrics.iterations, 1);
    assert_eq!(rep_ws_256_8t.metrics.speculative_windows_accepted, 7);
    assert_eq!(rep_ws_256_8t.metrics.speculative_windows_rolled_back, 0);
    assert_eq!(rep_ws_256_8t.cold_jit_compiles, 2);
    assert_eq!(rep_ws_256_8t.runtime_jit_compiles, 0);
    assert_eq!(rep_ws_256_8t.per_tick_state_allocs, 0);
    assert_eq!(rep_ws_256_8t.final_state_hash, rep_ws_256_4t.final_state_hash);

    // Forced hash-collision negative control on 8 ticks of 1.83 MB `phase40_watershed.Wrela`:
    let sys_ws_coll = LiveWrelaPararealSystem::new_with_workers(
        ws.clone(),
        2,
        1_000_000_000,
        WrelaCoarsePredictor::ClockAdvanceOnly,
    )
    .unwrap();
    let cfg_ws_coll = PararealConfig {
        window_size: 4,
        max_windows: 2,
        max_iterations: 4,
        num_threads: 2,
        adaptive_backoff: false,
        disable_serial_fallback: true,
        force_hash_collision: true,
    };
    let rep_ws_coll =
        run_live_wrela_parareal(&sys_ws_coll, &ws_inputs_256[..8], cfg_ws_coll).unwrap();
    assert!(rep_ws_coll.bit_exact_state && rep_ws_coll.bit_exact_events && rep_ws_coll.bit_exact_stop);
    assert_eq!(rep_ws_coll.runtime_jit_compiles, 0);
    assert_eq!(rep_ws_coll.per_tick_state_allocs, 0);
    assert!(
        rep_ws_coll.metrics.hash_collisions_caught > 0,
        "forced hash collision control must catch real structural mismatches on 1.83 MB watershed"
    );

    for (label, rep) in [
        ("Frontier/ClockAdvanceOnly(64t,W=8,4T)", &rep_naive),
        ("Frontier/AdversarialCorrupt(64t,W=8,4T)", &rep_corrupt),
        ("Frontier/WarmBaseline+Shock@20(64t,W=8,4T)", &rep_shock),
        ("Frontier/ForcedHashCollision(64t,W=8,4T)", &rep_coll),
        ("Frontier/FirstStop_wood>=8(64t,W=8,4T)", &rep_stop),
        ("Frontier/WarmSteadyState(256t,W=32,4T)", &rep_warm_256),
        ("Frontier/WarmSteadyState(1024t,W=128,4T)", &rep_warm_1024_4t),
        ("Frontier/WarmSteadyState(1024t,W=64,8T)", &rep_warm_1024_8t),
        ("Watershed/WarmSteadyState(256t,W=32,4T)", &rep_ws_256_4t),
        ("Watershed/WarmSteadyState(256t,W=32,8T)", &rep_ws_256_8t),
        ("Watershed/ForcedHashCollision(8t,W=4,2T)", &rep_ws_coll),
    ] {
        assert_eq!(
            rep.runtime_jit_compiles, 0,
            "{label}: persistent pre-compiled pool must perform 0 runtime JIT compiles!"
        );
        assert_eq!(
            rep.per_tick_state_allocs, 0,
            "{label}: zero-alloc fine_window must perform 0 per-tick state Vec allocations!"
        );
        assert!(
            rep.window_executions > 0,
            "{label}: expected fine_window executions > 0"
        );
        println!(
            "[PHASE44-LIVE-PARAREAL] {} iters={} fine={} acc={} rb={} coll={} stop={} jit={}/{} wins={} allocs={} | cold_pool_us={} cold_ser_us={} | raw_us={} ser_us={} par_us={} | warm={:.2}x warm_vs_raw={:.2}x cold={:.2}x cold_vs_raw={:.2}x | bit_exact={} hash={:#x}",
            label,
            rep.metrics.iterations,
            rep.metrics.fine_steps_executed,
            rep.metrics.speculative_windows_accepted,
            rep.metrics.speculative_windows_rolled_back,
            rep.metrics.hash_collisions_caught,
            rep.metrics.early_stop_rollbacks,
            rep.cold_jit_compiles,
            rep.runtime_jit_compiles,
            rep.window_executions,
            rep.per_tick_state_allocs,
            rep.cold_pool_init_us,
            rep.cold_serial_compile_us,
            rep.raw_wasm_serial_us,
            rep.serial_us,
            rep.parareal_us,
            rep.speedup,
            rep.speedup_vs_raw_wasm,
            rep.cold_speedup,
            rep.cold_speedup_vs_raw_wasm,
            rep.bit_exact_state && rep.bit_exact_events && rep.bit_exact_stop,
            rep.final_state_hash
        );
    }
}

#[test]
fn phase44_wrela_spatial_cli_check_and_negative_controls() {
    use std::process::Command;

    let bin = PathBuf::from(env!("CARGO_BIN_EXE_wrela"));
    let root = repo_root();
    let oracle_bin = std::env::var_os("WRELA_ORACLE")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("spec/.lake/build/bin/wrela-oracle"));
    let fw_path = root.join("cartridges/showcase/FrontierWorld.Wrela");

    // 1. Positive CLI test: run `wrela spatial --check` TWICE and verify exact deterministic JSON receipt!
    let run_cli = |extra_args: &[&str]| {
        Command::new(&bin)
            .current_dir(&root)
            .arg("spatial")
            .args(extra_args)
            .output()
            .expect("spawn wrela spatial")
    };

    let oracle_str = oracle_bin.to_string_lossy().to_string();
    let fw_str = fw_path.to_string_lossy().to_string();
    let args = [
        "--check",
        fw_str.as_str(),
        "--ticks",
        "24",
        "--islands",
        "16",
        "--workers",
        "4",
        "--oracle",
        oracle_str.as_str(),
    ];

    let out1 = run_cli(&args);
    assert!(
        out1.status.success(),
        "wrela spatial --check failed (exit {:?}):\nstderr:\n{}",
        out1.status.code(),
        String::from_utf8_lossy(&out1.stderr)
    );
    let json1: serde_json::Value =
        serde_json::from_slice(&out1.stdout).expect("wrela spatial stdout must be valid JSON");

    let out2 = run_cli(&args);
    assert!(
        out2.status.success(),
        "second wrela spatial --check failed:\nstderr:\n{}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let json2: serde_json::Value =
        serde_json::from_slice(&out2.stdout).expect("second wrela spatial stdout must be valid JSON");

    assert_eq!(json1["status"], "ok");
    assert_eq!(
        json1["deterministic_receipt"], json2["deterministic_receipt"],
        "deterministic_receipt must be 100% identical across repeated CLI runs"
    );

    let r = &json1["deterministic_receipt"];
    assert_eq!(r["world"], "FrontierWorld");
    assert_eq!(r["parir_verified"], true);
    assert_eq!(r["pi5_envelope"]["valid"], true);
    assert_eq!(r["spatial_os"]["torn_cold_restore_bit_exact"], true);
    assert_eq!(r["spatial_os"]["restored_branch"], "home");
    assert_eq!(r["spatial_os"]["stale_epoch_rejected"], true);
    assert_eq!(r["spatial_os"]["double_corrupt_rejected"], true);
    assert_eq!(r["archipelago_cow"]["zero_bleed_verified"], true);
    assert_eq!(r["archipelago_cow"]["standalone_parity_bit_exact"], true);
    assert!(r["archipelago_cow"]["compression_ratio_x100"].as_u64().unwrap() > 100);
    assert_eq!(r["parareal"]["bit_exact"], true);
    assert_eq!(r["parareal"]["runtime_jit_compiles"], 0);
    assert!(r["parareal"]["forced_hash_collisions_caught"].as_u64().unwrap() > 0);
    assert_eq!(r["chunk_pager"]["sleep_roundtrip_verified"], true);
    assert_eq!(r["chunk_pager"]["tamper_rejected"], true);
    assert!(r["chunk_pager"]["fragment_mass"].as_u64().unwrap() > 0);
    assert!(r["chunk_pager"]["cold_slab_bytes"].as_u64().unwrap() > 0);
    assert_eq!(r["gutenberg_pack"]["e4_intersecting_windows"], 0);
    assert_eq!(r["gutenberg_pack"]["ram_bounded"], true);
    assert_eq!(r["gutenberg_pack"]["open_read_verified"], true);
    assert_eq!(r["gutenberg_pack"]["zone15_isolated"], true);
    assert_eq!(r["gutenberg_pack"]["catalog_roundtrip_verified"], true);
    assert_eq!(r["gutenberg_pack"]["tamper_rejected"], true);
    assert_eq!(r["bitslice_exec"]["zero_lsb_exact"], true);
    assert_eq!(r["bitslice_exec"]["breach_control_pinpointed"], true);
    assert_eq!(r["bitslice_exec"]["corrupt_trit_rejected"], true);
    assert_eq!(r["experiment_ledger"]["roundtrip_verified"], true);
    assert_eq!(r["experiment_ledger"]["tamper_rejected"], true);

    println!(
        "[PHASE44-CLI-SPATIAL] world={} final_hash={} cow_x100={} parareal_warm={}x crust_mineral={} slab_B={} lib_glyph={} ram_B={} ledger_commit={} bytes={}",
        r["world"],
        r["spatial_os"]["final_state_hash"],
        r["archipelago_cow"]["compression_ratio_x100"],
        json1["timing_telemetry"]["warm_speedup"],
        r["chunk_pager"]["mined_mineral"],
        r["chunk_pager"]["cold_slab_bytes"],
        r["gutenberg_pack"]["volume0_glyph_word"],
        r["gutenberg_pack"]["resident_ram_bytes"],
        r["experiment_ledger"]["manifest_commitment_hash"],
        r["experiment_ledger"]["checkpoint_bytes"]
    );

    // 2. Fail-closed CLI negative controls (all MUST exit non-zero!):
    let bad_missing = run_cli(&[]);
    assert!(!bad_missing.status.success(), "missing --check must fail closed");

    let bad_flag = run_cli(&["--check", fw_str.as_str(), "--unknown-flag"]);
    assert!(!bad_flag.status.success(), "unknown flag must fail closed");

    let bad_ticks = run_cli(&["--check", fw_str.as_str(), "--ticks", "0"]);
    assert!(!bad_ticks.status.success(), "--ticks 0 must fail closed");

    let bad_islands = run_cli(&["--check", fw_str.as_str(), "--islands", "0"]);
    assert!(!bad_islands.status.success(), "--islands 0 must fail closed");

    let bad_workers = run_cli(&["--check", fw_str.as_str(), "--workers", "0"]);
    assert!(!bad_workers.status.success(), "--workers 0 must fail closed");

    let bad_missing_file = run_cli(&["--check", "cartridges/does_not_exist_spatial.Wrela"]);
    assert!(
        !bad_missing_file.status.success(),
        "nonexistent cartridge path must fail closed"
    );

    let corrupt_path = std::env::temp_dir().join(format!(
        "wrela_spatial_corrupt_{}.Wrela",
        std::process::id()
    ));
    std::fs::write(&corrupt_path, b"world Broken { invalid syntax @@@").unwrap();
    let corrupt_str = corrupt_path.to_string_lossy().to_string();
    let bad_corrupt = run_cli(&["--check", corrupt_str.as_str(), "--oracle", oracle_str.as_str()]);
    let _ = std::fs::remove_file(&corrupt_path);
    assert!(
        !bad_corrupt.status.success(),
        "corrupted .Wrela source must fail closed with non-zero exit"
    );
}


#[test]
fn phase44_lightcone_scheduler_live_wrela_watershed_parity_and_violation_controls() {
    let mut worker = spawn_oracle_worker();
    let ws_path = repo_root().join("cartridges/bench_v2/phase40_watershed.Wrela");
    let ws = CompiledWrelaWorld::compile_from_file(&mut worker, &ws_path)
        .expect("compile phase40_watershed.Wrela");

    // 4 disjoint 8x8 interior bubbles on real 64x64 `phase40_watershed.Wrela`.
    // Each active `@deep` firing runs 8 `locality: 1` passes -> exact causal radius r = 8.
    // With horizon_ticks = 64 (1 active `@deep` firing at tick 0 -> K = 1), required halo margin
    // is R + K * r = 8 -> each bubble halo is 24x24 = 576 cells strictly inside [1..63), while
    // 3,520 / 4,096 (85.9%) of the grid OUTSIDE each bubble's halo is adversarially scrambled!
    let interiors = [
        Box3D {
            x0: 9,
            x1: 17,
            y0: 9,
            y1: 17,
            z0: 0,
            z1: 1,
        },
        Box3D {
            x0: 39,
            x1: 47,
            y0: 9,
            y1: 17,
            z0: 0,
            z1: 1,
        },
        Box3D {
            x0: 9,
            x1: 17,
            y0: 39,
            y1: 47,
            z0: 0,
            z1: 1,
        },
        Box3D {
            x0: 39,
            x1: 47,
            y0: 39,
            y1: 47,
            z0: 0,
            z1: 1,
        },
    ];

    let cfg = BubbleScheduleConfig {
        horizon_k: 1,
        initial_read_radius: 0,
        sram_budget_bytes: 16_384,
        num_threads: 4,
        explicit_halo_margin: None,
    };

    let rep = run_live_wrela_lightcone(
        &ws,
        64,
        64,
        &interiors,
        64,
        8,
        cfg.clone(),
        1_000_000_000,
    )
    .expect("certified LightConeBubbleScheduler execution on phase40_watershed.Wrela must succeed");

    assert!(rep.columns_verified >= 64, "expected all grid2d(64,64) columns discovered");
    assert_eq!(rep.bubbles_executed, 4);
    assert_eq!(rep.certified_halo_margin, 8);
    assert_eq!(rep.total_interior_cells, 256);
    assert_eq!(rep.per_column_sram_bytes, 24 * 24 * 4 * 2);
    assert!(rep.per_column_sram_bytes <= 16_384);
    assert_eq!(rep.scrambled_outside_halo_cells_per_bubble, vec![3520, 3520, 3520, 3520]);
    assert!(
        rep.interior_bit_exact_vs_serial,
        "certified LightCone interiors MUST match full-grid serial Wasmtime 100% bit-exact despite 85.9% outside-halo adversarial scrambling!"
    );
    assert!(
        rep.complement_invariant_vs_base,
        "LightCone complement outside Union(interiors) MUST remain 100% invariant!"
    );

    // Fail-closed scheduler negative control 1: undersized causal-cone halo rejected!
    let mut cfg_under = cfg.clone();
    cfg_under.explicit_halo_margin = Some(4);
    let err_under = run_live_wrela_lightcone(&ws, 64, 64, &interiors, 64, 8, cfg_under, 1_000_000_000)
        .expect_err("undersized halo margin 4 < 8 must fail closed");
    assert!(matches!(
        err_under,
        SpatialRuntimeError::LightCone(LightConeError::UndersizedHalo {
            provided_margin: 4,
            required_margin: 8,
            ..
        })
    ));

    // Fail-closed scheduler negative control 2: overlapping bubble interiors rejected!
    let overlap_interiors = [
        interiors[0],
        Box3D {
            x0: 15,
            x1: 23,
            y0: 9,
            y1: 17,
            z0: 0,
            z1: 1,
        },
    ];
    let err_overlap = run_live_wrela_lightcone(
        &ws,
        64,
        64,
        &overlap_interiors,
        64,
        8,
        cfg.clone(),
        1_000_000_000,
    )
    .expect_err("overlapping bubble interiors must fail closed");
    assert!(matches!(
        err_overlap,
        SpatialRuntimeError::LightCone(LightConeError::OverlappingBubbleInteriors { a: 0, b: 1 })
    ));

    // Fail-closed scheduler negative control 3: out-of-bounds interior rejected!
    let oob_interiors = [Box3D {
        x0: 60,
        x1: 65,
        y0: 9,
        y1: 17,
        z0: 0,
        z1: 1,
    }];
    let err_oob =
        run_live_wrela_lightcone(&ws, 64, 64, &oob_interiors, 64, 8, cfg.clone(), 1_000_000_000)
            .expect_err("out-of-bounds bubble interior must fail closed");
    assert!(matches!(
        err_oob,
        SpatialRuntimeError::LightCone(LightConeError::OutOfBounds { bubble: 0 })
    ));

    // Fail-closed scheduler negative control 4: R3 SRAM budget exceeded rejected!
    let mut cfg_small_sram = cfg;
    cfg_small_sram.sram_budget_bytes = 2_048;
    let err_sram =
        run_live_wrela_lightcone(&ws, 64, 64, &interiors, 64, 8, cfg_small_sram, 1_000_000_000)
            .expect_err("bubble exceeding R3 SRAM budget must fail closed");
    assert!(matches!(
        err_sram,
        SpatialRuntimeError::LightCone(LightConeError::SramBudgetExceeded { .. })
    ));

    // Live physical causal-cone violation negative control on real compiled `phase40_watershed.Wrela`:
    // Bypassing the halo (scrambling cells immediately adjacent to `interiors[0]`) MUST visibly
    // corrupt words inside `interiors[0]` after stepping real Wasmtime — proving non-vacuity!
    let corrupted_words =
        run_live_wrela_lightcone_violation_control(&ws, 64, 64, interiors[0], 64, 1_000_000_000)
            .expect("live causal-cone violation control must execute");
    assert!(
        corrupted_words > 0,
        "violating the causal cone on real phase40_watershed.Wrela MUST corrupt interior cells (non-vacuity check)!"
    );

    println!(
        "[PHASE44-LIVE-LIGHTCONE] world={} grid={}x{} cols={} bubbles={} margin={} interior_words={} complement_words={} scrambled_outside_halo=3520/4096 | per_col_sram_B={} full_bubble_B={} | bit_exact={} complement_inv={} | violation_corrupted_words={} | serial_us={} bubbles_us={} digest={:#x}",
        rep.world_name,
        rep.nx,
        rep.ny,
        rep.columns_verified,
        rep.bubbles_executed,
        rep.certified_halo_margin,
        rep.total_interior_words_verified,
        rep.complement_words_preserved,
        rep.per_column_sram_bytes,
        rep.full_state_bubble_bytes,
        rep.interior_bit_exact_vs_serial,
        rep.complement_invariant_vs_base,
        corrupted_words,
        rep.serial_us,
        rep.lightcone_bubbles_us,
        rep.interior_digest
    );
}


#[test]
fn phase44_bitslice64_live_wrela_watershed_columns_parity_breach_and_latency() {
    let mut worker = spawn_oracle_worker();
    let ws_path = repo_root().join("cartridges/bench_v2/phase40_watershed.Wrela");
    let ws = CompiledWrelaWorld::compile_from_file(&mut worker, &ws_path)
        .expect("compile phase40_watershed.Wrela");

    // Step real compiled 64x64 `phase40_watershed.Wrela` for 128 ticks (2 full `@deep` firings)
    // so `water`, `load`, `heat`, `drowned_snag`, and `stagnation_ticks` hold live evolved values.
    let mut vm = ws.instantiate(&ws.init_state_bytes).unwrap();
    for _ in 0..128 {
        vm.step_v2(1_000_000_000).unwrap();
    }
    let evolved_state = vm.state().to_vec();

    // 1. Exact 64-lane `BitSlice64<32>` + `TritPlane64` min/max/threshold & FirstStop scans
    //    across all 5 compiled `grid2d(64,64)` columns (4,096 cells = 64 tiles each).
    let targets = [
        ("water", 1i32, 4i32),
        ("load", 0i32, 2i32),
        ("heat", 2000i32, 2450i32),
        ("drowned_snag", 0i32, 1i32),
        ("stagnation_ticks", 0i32, 1i32),
    ];
    for (col_name, lo_t, hi_t) in targets {
        let rep = run_live_wrela_bitslice_column_scan(
            &ws,
            &evolved_state,
            col_name,
            lo_t,
            hi_t,
            64,
        )
        .unwrap_or_else(|e| panic!("bitslice scan on {col_name} failed: {e}"));

        assert_eq!(rep.card, 4096);
        assert_eq!(rep.num_tiles, 64);
        assert_eq!(rep.bs_min, rep.scalar_min);
        assert_eq!(rep.bs_max, rep.scalar_max);
        assert!(
            rep.exact_zero_lsb_parity,
            "0-LSB parity mismatch between BitSlice64<32> and scalar on {col_name}"
        );
        assert!(rep.trit_plane_invariant_valid);

        println!(
            "[PHASE44-LIVE-BITSLICE64] col={} card={} tiles={} min={} max={} hi_trig={} lo_quiet={} first={:?} | tr_ns={} bs1_ns={} sc1_ns={} bs64_ns={} sc64_ns={} | cold_1q={:.2}x amort_64q={:.2}x warm_64q={:.2}x | zero_lsb={} digest={:#x}",
            rep.column_name,
            rep.card,
            rep.num_tiles,
            rep.bs_min,
            rep.bs_max,
            rep.high_trigger_count,
            rep.low_quiescent_count,
            rep.first_trigger_cell,
            rep.transpose_ns,
            rep.bitslice_single_query_ns,
            rep.scalar_single_query_ns,
            rep.bitslice_multi_query_ns,
            rep.scalar_multi_query_ns,
            rep.cold_single_speedup,
            rep.amortized_multi_speedup,
            rep.warm_resident_multi_speedup,
            rep.exact_zero_lsb_parity,
            rep.mask_digest
        );
    }

    // 2. Multi-column 64-lane `TritPlane64::majority3` consensus alert across (water, load, heat):
    let (maj_pos, maj_neg, maj_exact) = run_live_wrela_bitslice_consensus3(
        &ws,
        &evolved_state,
        [("water", 1, 4), ("load", 0, 2), ("heat", 2000, 2450)],
    )
    .unwrap();
    assert!(
        maj_exact,
        "TritPlane64::majority3 consensus across (water, load, heat) must match scalar 0-LSB!"
    );

    // 3. Sharp 1-cell threshold-breach negative controls (interior tile & final lane 4095):
    let (water_breach_ok, water_breach_cell) =
        run_live_wrela_bitslice_breach_control(&ws, &evolved_state, "water", 2027).unwrap();
    assert!(
        water_breach_ok && water_breach_cell == Some(2027),
        "BitSlice64<32> must pinpoint exact single-cell breach at cell 2027 (tile 31, lane 43)"
    );
    let (stag_breach_ok, stag_breach_cell) =
        run_live_wrela_bitslice_breach_control(&ws, &evolved_state, "stagnation_ticks", 4095)
            .unwrap();
    assert!(
        stag_breach_ok && stag_breach_cell == Some(4095),
        "BitSlice64<32> must pinpoint exact single-cell breach at final cell 4095 (tile 63, lane 63)"
    );

    // 4. Fail-closed `TritPlane64` invariant rejection negative control (`pos & neg != 0`):
    assert!(matches!(
        TritPlane64::from_raw(0x00FF, 0x0080),
        Err(BitSliceError::CorruptedTritPlane {
            overlap_mask: 0x0080
        })
    ));

    println!(
        "[PHASE44-LIVE-BITSLICE64-CTRL] consensus3(water,load,heat) pos={} neg={} exact={} | breach_water=2027(ok={}) breach_stag=4095(ok={}) | corrupt_trit_rejected=true",
        maj_pos, maj_neg, maj_exact, water_breach_ok, stag_breach_ok
    );
}

#[test]
fn phase44_ac8_convergence_cartridge_check_six_path_and_live_spatial_cli() {
    let oracle_bin = std::env::var_os("WRELA_ORACLE")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo_root().join("spec/.lake/build/bin/wrela-oracle"));
    let oracle_s = oracle_bin.to_string_lossy().to_string();
    let cart_path = repo_root().join("cartridges/bench_v2/phase44_ac8_convergence.Wrela");
    let cart_s = cart_path.to_string_lossy().to_string();
    let wrela_bin = env!("CARGO_BIN_EXE_wrela");

    // 1. Live `wrela check` on `phase44_ac8_convergence.Wrela` (importing BOTH `std/time_warp.Wrela` + `std/hub_convergence.Wrela`)
    let chk = Command::new(wrela_bin)
        .args(["check", &cart_s, "--oracle", &oracle_s])
        .output()
        .expect("spawn wrela check");
    assert!(
        chk.status.success(),
        "wrela check phase44_ac8_convergence.Wrela failed:\n{}\n{}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );

    // 2. Live `wrela prove --v2 --require-all --require-integer` (2/2 static conservation proofs!)
    let prv = Command::new(wrela_bin)
        .args([
            "prove",
            &cart_s,
            "--v2",
            "--require-all",
            "--require-integer",
            "archipelago_mass_closed",
            "--require-integer",
            "reservoir_mass_closed",
            "--oracle",
            &oracle_s,
        ])
        .output()
        .expect("spawn wrela prove");
    let prv_out = String::from_utf8_lossy(&prv.stdout);
    assert!(
        prv.status.success(),
        "wrela prove phase44_ac8_convergence.Wrela failed:\n{prv_out}\n{}",
        String::from_utf8_lossy(&prv.stderr)
    );
    assert!(
        prv_out.contains("world=Phase44Ac8Convergence proved=2/2 route=v2"),
        "unexpected prove output: {prv_out}"
    );

    // 3. Live `wrela inspect --stage isolation` (`privateHistory: true`, `physicalDependencies: false`)
    let iso = Command::new(wrela_bin)
        .args(["inspect", &cart_s, "--stage", "isolation", "--oracle", &oracle_s])
        .output()
        .expect("spawn wrela inspect isolation");
    assert!(
        iso.status.success(),
        "wrela inspect isolation failed: {}",
        String::from_utf8_lossy(&iso.stderr)
    );
    let iso_json: serde_json::Value = serde_json::from_slice(&iso.stdout).unwrap();
    assert_eq!(iso_json["privateHistory"], true, "{iso_json}");
    assert_eq!(iso_json["physicalDependencies"], false, "{iso_json}");

    // 4. Full 6-path bit-exact parity (`Typed`, `ParIR`, `AuditWasm`, `Wasmtime`, `WGSL`, `2-step SRAM WGSL`)
    let mut w = spawn_oracle_worker();
    let src_bytes = std::fs::read(&cart_path).unwrap();
    let linked = w.link_file(&cart_path, &src_bytes).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);

    let mut gpu = Some(GpuContext::acquire().expect("GPU/Vulkan adapter required"));
    let is_physical = matches!(
        gpu.as_ref().unwrap().info.device_type.as_str(),
        "IntegratedGpu" | "DiscreteGpu"
    );
    let shared_bytes: u64 = if is_physical {
        let mut programs = WatchPrograms::default();
        let rep = programs
            .compare(&mut w, &linked.artifact, 6, &mut gpu, |_tick, _world| Ok(()))
            .unwrap();
        assert_eq!(rep["verified"].as_array().unwrap().len(), 6);
        rep["sram"]["sharedBytes"].as_u64().unwrap()
    } else {
        let ctx = gpu.as_ref().unwrap().clone();
        let abi = w.request(Operation::Inspect, &linked.artifact, "abi").unwrap();
        assert!(abi.accepted, "{}", abi.metadata);
        let wasm = w.request(Operation::Inspect, &linked.artifact, "wasm").unwrap();
        assert!(wasm.accepted, "{}", wasm.metadata);
        let wgsl = w.request(Operation::Inspect, &linked.artifact, "wgsl").unwrap();
        assert!(wgsl.accepted, "{}", wgsl.metadata);
        let sram = w.request(Operation::Inspect, &linked.artifact, "sram").unwrap();
        assert!(
            sram.accepted && sram.metadata["stepsPerDispatch"] == 2,
            "{}",
            sram.metadata
        );
        let sb = sram.metadata["passes"]
            .as_array()
            .map(|ps| {
                ps.iter()
                    .filter_map(|p| p["sharedBytes"].as_u64())
                    .max()
                    .unwrap_or(0)
            })
            .unwrap_or(0);
        let mut world = World::load_checked(&mut w, &linked.artifact).unwrap();
        let manifest = || CartridgeManifest::parse(&abi.metadata).unwrap();
        let host = WrelaHost::with_layout(world.manifest.layout().into()).unwrap();
        let mut cpu = host
            .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest())
            .unwrap();
        let mut gpu_sess = WrelaGpuSession::new(
            ctx.clone(),
            std::str::from_utf8(&wgsl.artifact).unwrap(),
            &wgsl.metadata,
            manifest(),
        )
        .unwrap();
        let mut tile_sess = WrelaGpuSession::new(
            ctx,
            std::str::from_utf8(&sram.artifact).unwrap(),
            &sram.metadata,
            manifest(),
        )
        .unwrap();
        cpu.state_mut().copy_from_slice(world.state());
        cpu.input_mut().copy_from_slice(world.input());
        cpu.output_mut().copy_from_slice(world.output());
        gpu_sess
            .write_frame(world.state(), world.input(), world.output())
            .unwrap();
        tile_sess
            .write_frame(world.state(), world.input(), world.output())
            .unwrap();

        for t in 1..=6u32 {
            let next = world.cross_check(1).unwrap();
            assert_eq!(next["lawViolation"], false, "step {t}: {next}");
            assert_eq!(next["checkedSteps"], 1);
            assert_eq!(next["scheduledParSteps"], 1);
            assert_eq!(next["referenceKernels"], serde_json::json!([]));
            cpu.step_v2(u64::MAX).unwrap();
            gpu_sess.run(1);
            assert_eq!(cpu.state(), world.state(), "Wasmtime diverged at tick {t}");
            assert_eq!(
                gpu_sess.read_state().unwrap().as_slice(),
                world.state(),
                "WGSL diverged at tick {t}"
            );
            if t % 2 == 0 {
                tile_sess.run(1);
                assert_eq!(
                    tile_sess.read_state().unwrap().as_slice(),
                    world.state(),
                    "SRAM WGSL diverged at tick {t}"
                );
            }
        }
        sb
    };
    assert!(shared_bytes <= 16_384, "SRAM sharedBytes {shared_bytes} > 16384");

    // 5. Live compiled causal interventions on `TimeWarp` + `HubConvergence` fields in Wasmtime
    let compiled = CompiledWrelaWorld::compile_from_file(&mut w, &cart_path)
        .expect("compile phase44_ac8_convergence.Wrela");
    assert_eq!(compiled.world_name, "phase44_ac8_convergence");

    let mut vm_default = compiled.instantiate(&compiled.init_state_bytes).unwrap();
    for _ in 0..10 {
        vm_default.step_v2(1_000_000_000).unwrap();
    }
    let mut arch_sum = 0i32;
    let mut res_sum = 0i32;
    let mut total_fees = 0i32;
    let mut total_consumed = 0i32;
    for i in 0..4usize {
        assert_eq!(vm_default.read_field::<i32>("morton_roundtrip_ok", i).unwrap(), 1);
        assert_eq!(vm_default.read_field::<i32>("cones_disjoint_out", i).unwrap(), 1);
        assert_eq!(vm_default.read_field::<i32>("sheaf_h1_out", i).unwrap(), 0);
        assert_eq!(vm_default.read_field::<i32>("curated_verified_out", i).unwrap(), 4);
        assert!(vm_default.read_field::<i32>("pub_export_out", i).unwrap() > 0);
        arch_sum += vm_default.read_field::<i32>("island_inv", i).unwrap()
            + vm_default.read_field::<i32>("transit_escrow", i).unwrap()
            + vm_default.read_field::<i32>("transit_fee_sink", i).unwrap();
        res_sum += vm_default.read_field::<i32>("res_source", i).unwrap()
            + vm_default.read_field::<i32>("res_level", i).unwrap();
        total_fees += vm_default.read_field::<i32>("transit_fee_sink", i).unwrap();
        total_consumed += vm_default.read_field::<i32>("rx_consumed", i).unwrap();
    }
    assert_eq!(arch_sum, 4000, "archipelago_mass_closed drift");
    assert_eq!(res_sum, 2400, "reservoir_mass_closed drift");
    assert!(total_fees > 0 && total_consumed >= 4, "expected live transit fees & admitted receipts");

    // Causal intervention: revoke public export (bit 4) + inject H1 sheaf obstruction (bit 5)
    let mut vm_h1 = compiled.instantiate(&compiled.init_state_bytes).unwrap();
    let ctrl_revoke_and_h1: i32 = (1 << 4) | (1 << 5);
    for _ in 0..4 {
        assert!(vm_h1.push_channel("hub_ctrl", &ctrl_revoke_and_h1.to_le_bytes()).unwrap());
        vm_h1.step_v2(1_000_000_000).unwrap();
    }
    for i in 0..4usize {
        assert_eq!(vm_h1.read_field::<i32>("pub_export_out", i).unwrap(), 0);
        assert_eq!(vm_h1.read_field::<i32>("sheaf_h1_out", i).unwrap(), 1);
        assert_eq!(vm_h1.read_field::<i32>("curated_verified_out", i).unwrap(), 3);
    }

    // 6. Live `wrela spatial --check cartridges/bench_v2/phase44_ac8_convergence.Wrela` (deterministic JSON receipt!)
    let run_spatial = || {
        Command::new(wrela_bin)
            .args([
                "spatial",
                "--check",
                &cart_s,
                "--ticks",
                "24",
                "--islands",
                "16",
                "--workers",
                "4",
                "--oracle",
                &oracle_s,
            ])
            .output()
            .expect("spawn wrela spatial --check")
    };
    let out1 = run_spatial();
    assert!(
        out1.status.success(),
        "wrela spatial --check phase44_ac8_convergence failed:\n{}\n{}",
        String::from_utf8_lossy(&out1.stdout),
        String::from_utf8_lossy(&out1.stderr)
    );
    let out2 = run_spatial();
    assert!(out2.status.success());

    let j1: serde_json::Value = serde_json::from_slice(&out1.stdout).unwrap();
    let j2: serde_json::Value = serde_json::from_slice(&out2.stdout).unwrap();
    assert_eq!(j1["status"], "ok");
    assert_eq!(
        j1["deterministic_receipt"], j2["deterministic_receipt"],
        "wrela spatial deterministic_receipt must be 100% identical across repeated runs"
    );
    let r = &j1["deterministic_receipt"];
    assert_eq!(r["world"], "phase44_ac8_convergence");
    assert_eq!(r["parir_verified"], true);
    assert_eq!(r["parareal"]["bit_exact"], true);
    assert_eq!(r["parareal"]["runtime_jit_compiles"], 0);
    assert_eq!(r["bitslice_exec"]["zero_lsb_exact"], true);
    assert_eq!(r["bitslice_exec"]["breach_control_pinpointed"], true);
    assert_eq!(r["bitslice_exec"]["corrupt_trit_rejected"], true);
    assert_eq!(r["experiment_ledger"]["roundtrip_verified"], true);
    assert_eq!(r["experiment_ledger"]["tamper_rejected"], true);

    println!(
        "[PHASE44-AC8-CONVERGENCE-WRELA] world=Phase44Ac8Convergence proved=2/2 isolation=privateHistory:true six_path=6/6 sram_B={} fees={} receipts={} spatial_hash={} parareal_warm={}x",
        shared_bytes,
        total_fees,
        total_consumed,
        r["spatial_os"]["final_state_hash"],
        j1["timing_telemetry"]["warm_speedup"]
    );
}

#[test]
fn phase44_m12_coupled_ac8_profile_valley_and_village_live_3m_mind_and_torn_restore() {
    let mut worker = spawn_oracle_worker();
    let per_resident_params =
        wrela_host::wmind04_io::Wmind04Config::scale_default(2026, 10_240).total_params() as u64;
    assert_eq!(per_resident_params, 1_451_904);
    let targets = [
        (
            "cartridges/showcase/ValleyFrontier.Wrela",
            CoupledAc8WorldKind::ValleyFrontier,
            24usize,
            4usize,
            1usize,
            per_resident_params,
        ),
        (
            "cartridges/showcase/VillageDialogue.Wrela",
            CoupledAc8WorldKind::VillageDialogue,
            16usize,
            4usize,
            3usize,
            per_resident_params * 3,
        ),
    ];

    for &(rel_path, kind, ticks, ckpt_cadence, exp_residents, exp_params) in &targets {
        let path = repo_root().join(rel_path);
        let compiled = CompiledWrelaWorld::compile_from_file(&mut worker, &path)
            .unwrap_or_else(|e| panic!("compile {rel_path}: {e}"));
        assert!(compiled.parir_verified);

        let rep = run_live_wrela_coupled_ac8_profile(
            &compiled,
            kind,
            ticks,
            ckpt_cadence,
            0x4412_0000 ^ (exp_residents as u64),
            1_000_000_000,
        )
        .unwrap_or_else(|e| panic!("coupled AC8 profile {rel_path}: {e}"));

        assert_eq!(rep.num_residents, exp_residents);
        assert_eq!(rep.total_learned_params, exp_params);
        assert_eq!(rep.total_ticks, ticks);
        assert_eq!(
            rep.core_leech24_sensorium_bytes_per_tick,
            (48 * exp_residents) as u64
        );
        assert!(
            rep.torn_cold_restore_bit_exact,
            "{rel_path}: mid-run torn power-loss cold-restore MUST be 100% bit-exact!"
        );
        assert!(
            rep.one_bit_tamper_rejected,
            "{rel_path}: 1-bit WAL tamper MUST be rejected fail-closed!"
        );
        assert!(
            rep.conservation_verified,
            "{rel_path}: exact conservation laws MUST hold after coupled execution!"
        );
        let pct_sum = rep.wasm_pct + rep.mind_pct + rep.cow_checkpoint_pct;
        assert!(
            (pct_sum - 100.0).abs() < 0.1,
            "percentage decomposition must sum to 100%, got {pct_sum}"
        );
        assert!(rep.measured_ticks_per_sec.is_finite() && rep.measured_ticks_per_sec > 0.0);
        assert!(
            rep.ac8_speedup_gap_factor > 1.0,
            "CPU-only control must remain below the 1,051,200,000 ticks/s AC8 boundary"
        );
        assert_eq!(
            rep.ac8_century_wall_seconds_at_measured_rate,
            63_072_000_000.0 / rep.measured_ticks_per_sec
        );
        assert_eq!(
            rep.ac8_speedup_gap_factor,
            1_051_200_000.0 / rep.measured_ticks_per_sec
        );

        println!(
            "[PHASE44-M12-COUPLED-AC8] world={} residents={} params={} ticks={} ckpts={} | sens_core={}B/t sens_tot={}B/t cow_dirty={:.1}B/t ckpt={:.1}B/t total={:.1}B/t (R9={:.2}B/t) | wall={}us (wasm={}us {:.2}% | mind={}us {:.2}% | cow_ckpt={}us {:.2}%) | rate={:.1} t/s (target={:.0} t/s, gap={:.0}x, century={:.1}s) | torn_restore=BIT_EXACT tamper_rej={} conserved={} hash={:#x}",
            rep.world_name,
            rep.num_residents,
            rep.total_learned_params,
            rep.total_ticks,
            rep.checkpoints_written,
            rep.core_leech24_sensorium_bytes_per_tick,
            rep.total_sensorium_bytes_per_tick,
            rep.cow_dirty_bytes_per_tick,
            rep.checkpoint_bytes_per_tick,
            rep.total_measured_bytes_per_tick,
            AC8_R9_CEILING_BYTES_PER_TICK,
            rep.total_wall_us,
            rep.wasm_step_us,
            rep.wasm_pct,
            rep.mind_cpu_us,
            rep.mind_pct,
            rep.cow_checkpoint_us,
            rep.cow_checkpoint_pct,
            rep.measured_ticks_per_sec,
            AC8_TARGET_TICKS_PER_SEC,
            rep.ac8_speedup_gap_factor,
            rep.ac8_century_wall_seconds_at_measured_rate,
            rep.one_bit_tamper_rejected,
            rep.conservation_verified,
            rep.final_world_hash
        );
    }
}

#[test]
fn phase44_m12_village_and_valley_parareal_cow_pi5_and_live_spatial_cli() {
    let mut worker = spawn_oracle_worker();
    let oracle_bin = std::env::var_os("WRELA_ORACLE")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo_root().join("spec/.lake/build/bin/wrela-oracle"));
    let oracle_s = oracle_bin.to_string_lossy().to_string();
    let wrela_bin = env!("CARGO_BIN_EXE_wrela");

    for &(rel_path, exp_world_name) in &[
        ("cartridges/showcase/VillageDialogue.Wrela", "VillageDialogue"),
        ("cartridges/showcase/ValleyFrontier.Wrela", "ValleyFrontier"),
    ] {
        let path = repo_root().join(rel_path);
        let path_s = path.to_string_lossy().to_string();
        let compiled = CompiledWrelaWorld::compile_from_file(&mut worker, &path)
            .unwrap_or_else(|e| panic!("compile {rel_path}: {e}"));
        assert_eq!(compiled.world_name, exp_world_name);
        assert!(compiled.parir_verified);

        // 1. Pi 5 R4 Resource Envelope (`<= 300 MB` active RAM)
        let env = compiled.pi5_envelope(2 * 1024 * 1024);
        env.validate()
            .unwrap_or_else(|e| panic!("{exp_world_name} must fit Pi5 R4 envelope: {e}"));
        assert!(env.total_active_ram_bytes() <= 300 * 1024 * 1024);

        // 2. 64-Island `LiveWrelaArchipelago` CoW Compression + 0-byte bleed + standalone parity
        let mut arch = LiveWrelaArchipelago::new(compiled.clone(), 64, 64, 1_000_000_000)
            .expect("create 64-island LiveWrelaArchipelago");
        let active_islands = [0usize, 8, 16, 24, 32, 40, 48, 56];
        for &isl in &active_islands {
            arch.step_island(isl, 12, None)
                .unwrap_or_else(|e| panic!("step island {isl} on {exp_world_name}: {e}"));
        }
        // Zero cross-island bleed on ALL 56 untouched islands!
        let base_hash = fnv1a_64(&compiled.init_state_bytes);
        for isl in 0..64usize {
            if !active_islands.contains(&isl) {
                assert_eq!(
                    arch.islands[isl].overlay.private_page_count(),
                    0,
                    "{exp_world_name}: untouched island {isl} faulted private pages!"
                );
                let st = arch.materialize_island_state(isl).unwrap();
                assert_eq!(
                    st.as_slice(),
                    compiled.init_state_bytes.as_slice(),
                    "{exp_world_name}: CoW bleed detected on untouched island {isl}!"
                );
                assert_eq!(fnv1a_64(&st), base_hash);
            }
        }
        // Standalone bit-exact parity on stepped islands!
        let mut ref_vm = compiled.instantiate(&compiled.init_state_bytes).unwrap();
        for _ in 0..12 {
            ref_vm.step_v2(1_000_000_000).unwrap();
        }
        for &isl in &active_islands {
            let st = arch.materialize_island_state(isl).unwrap();
            assert_eq!(
                st.as_slice(),
                ref_vm.state(),
                "{exp_world_name}: island {isl} diverged from standalone Wasmtime!"
            );
        }
        let cow_rep = arch.memory_report();
        let dense_mb = (cow_rep.host_report.unshared_dense_bytes as f64) / (1024.0 * 1024.0);
        let actual_mb = (cow_rep.host_report.total_actual_bytes as f64) / (1024.0 * 1024.0);
        let cow_ratio = cow_rep.compression_ratio();
        assert!(
            cow_ratio > 2.0,
            "{exp_world_name}: expected >2x CoW compression across 64 islands, got {cow_ratio:.2}x"
        );

        println!(
            "[PHASE44-M12-COW-PI5] world={} state_B={} pi5_ram={:.1}MB seed={:.1}KB | 64_islands(8_act_12t): dense={:.2}MB actual={:.2}MB ratio={:.2}x shared_pg={} priv_pg={} bleed=0B",
            exp_world_name,
            compiled.init_state_bytes.len(),
            (env.total_active_ram_bytes() as f64) / (1024.0 * 1024.0),
            (env.seed_bundle_bytes as f64) / 1024.0,
            dense_mb,
            actual_mb,
            cow_ratio,
            cow_rep.total_shared_pages,
            cow_rep.total_private_pages
        );

        // 3. Zero-Alloc Multi-Core `Parareal` (`4T` and `8T`, `256` ticks `W=32`)
        let inputs: Vec<WrelaTickInput> = (0..256)
            .map(|t| WrelaTickInput {
                tick_index: t,
                channel_push: None,
            })
            .collect();
        let warm =
            LiveWrelaPararealSystem::record_warm_baseline(&compiled, &inputs, 1_000_000_000)
                .unwrap();
        for &threads in &[4usize, 8usize] {
            let sys = LiveWrelaPararealSystem::new_with_workers(
                compiled.clone(),
                threads,
                1_000_000_000,
                warm.clone(),
            )
            .unwrap();
            let cfg = PararealConfig {
                window_size: 32,
                max_windows: 8,
                max_iterations: 8,
                num_threads: threads,
                adaptive_backoff: false,
                disable_serial_fallback: true,
                force_hash_collision: false,
            };
            let rep = run_live_wrela_parareal(&sys, &inputs, cfg)
                .unwrap_or_else(|e| panic!("Parareal {exp_world_name} {threads}T: {e}"));
            assert!(rep.bit_exact_state && rep.bit_exact_events && rep.bit_exact_stop);
            assert_eq!(rep.runtime_jit_compiles, 0);
            assert_eq!(rep.per_tick_state_allocs, 0);
            assert_eq!(rep.metrics.speculative_windows_rolled_back, 0);
            assert_eq!(rep.metrics.serial_fallback_ticks, 0);
            println!(
                "[PHASE44-M12-PARAREAL] world={} ({}T,256t,W=32) iters={} acc={} rb={} jit={}/{} allocs={} | raw_us={} ser_us={} par_us={} | warm={:.2}x warm_vs_raw={:.2}x cold={:.2}x | bit_exact=true hash={:#x}",
                exp_world_name,
                threads,
                rep.metrics.iterations,
                rep.metrics.speculative_windows_accepted,
                rep.metrics.speculative_windows_rolled_back,
                rep.cold_jit_compiles,
                rep.runtime_jit_compiles,
                rep.per_tick_state_allocs,
                rep.raw_wasm_serial_us,
                rep.serial_us,
                rep.parareal_us,
                rep.speedup,
                rep.speedup_vs_raw_wasm,
                rep.cold_speedup,
                rep.final_state_hash
            );
        }

        // 4. Live `wrela spatial --check` repeated-run deterministic JSON receipt
        let run_cli = || {
            Command::new(wrela_bin)
                .args([
                    "spatial",
                    "--check",
                    &path_s,
                    "--ticks",
                    "24",
                    "--islands",
                    "16",
                    "--workers",
                    "4",
                    "--oracle",
                    &oracle_s,
                ])
                .output()
                .expect("spawn wrela spatial --check")
        };
        let o1 = run_cli();
        assert!(
            o1.status.success(),
            "wrela spatial --check {exp_world_name} failed:\n{}\n{}",
            String::from_utf8_lossy(&o1.stdout),
            String::from_utf8_lossy(&o1.stderr)
        );
        let o2 = run_cli();
        assert!(o2.status.success());
        let j1: serde_json::Value = serde_json::from_slice(&o1.stdout).unwrap();
        let j2: serde_json::Value = serde_json::from_slice(&o2.stdout).unwrap();
        assert_eq!(j1["status"], "ok");
        assert_eq!(
            j1["deterministic_receipt"], j2["deterministic_receipt"],
            "{exp_world_name}: deterministic_receipt must match across repeated runs"
        );
        let r = &j1["deterministic_receipt"];
        assert_eq!(r["world"], exp_world_name);
        assert_eq!(r["parareal"]["bit_exact"], true);
        assert_eq!(r["parareal"]["runtime_jit_compiles"], 0);
        assert_eq!(r["bitslice_exec"]["zero_lsb_exact"], true);
        assert_eq!(r["experiment_ledger"]["roundtrip_verified"], true);
        assert_eq!(r["experiment_ledger"]["tamper_rejected"], true);
        println!(
            "[PHASE44-M12-CLI-SPATIAL] world={} hash={} cow_x100={} parareal_warm={}x bitslice_col={} ledger_ok=true",
            r["world"],
            r["spatial_os"]["final_state_hash"],
            r["archipelago_cow"]["compression_ratio_x100"],
            j1["timing_telemetry"]["warm_speedup"],
            r["bitslice_exec"]["column"]
        );
    }
}

#[test]
fn phase44_m13_cow_delta_wal_r9_durability_tear_tamper_and_adversarial_controls() {
    let mut worker = spawn_oracle_worker();
    let total_ticks = 128usize;
    let cadences = [4usize, 16, 64];

    println!(
        "\n[PHASE44-M13-COW-DELTA-WAL] R9_60s={:.2} B/t | ticks={total_ticks} | stripe=256 B XOR-run + IEEE-CRC32 + DualSuperblock",
        AC8_R9_CEILING_BYTES_PER_TICK
    );

    // 1. Live compiled `.Wrela` worlds: ValleyFrontier, VillageDialogue, FoldValleyLiving
    for &(rel_path, exp_world) in &[
        ("cartridges/showcase/ValleyFrontier.Wrela", "ValleyFrontier"),
        ("cartridges/showcase/VillageDialogue.Wrela", "VillageDialogue"),
        ("cartridges/showcase/FoldValleyLiving.Wrela", "FoldValleyLiving"),
    ] {
        let path = repo_root().join(rel_path);
        let compiled = CompiledWrelaWorld::compile_from_file(&mut worker, &path)
            .unwrap_or_else(|e| panic!("compile {rel_path}: {e}"));
        assert_eq!(compiled.world_name, exp_world);

        for &cadence in &cadences {
            let rep =
                run_live_wrela_cow_delta_wal_benchmark(&compiled, total_ticks, cadence, 1_000_000_000)
                    .unwrap_or_else(|e| panic!("CoW-Delta WAL {exp_world} P={cadence}: {e}"));

            println!(
                "  {:<32} P={:<2} | dirty={:>5.1}/{:<3} | FULL={:>8.1} B/t (R9={:<5}) | DELTA={:>7.1} B/t (amort={:>7.1} B/t, {:>6.1}x, R9={:<5}) | enc={}us rep={}us | tear_exact={} tamper=5/5 hash={:#x}",
                rep.label,
                rep.ckpt_cadence,
                rep.avg_dirty_stripes,
                rep.total_stripes,
                rep.full_wal_bytes_per_tick,
                rep.fits_r9_full_wal,
                rep.steady_delta_wal_bytes_per_tick,
                rep.amortized_total_wal_bytes_per_tick,
                rep.delta_compression_vs_full,
                rep.fits_r9_steady_delta_wal,
                rep.encode_total_us,
                rep.replay_cold_us,
                rep.torn_tail_cold_restore_bit_exact,
                rep.final_state_hash
            );

            assert!(
                rep.torn_tail_cold_restore_bit_exact,
                "{exp_world} P={cadence}: cold WrelaInstance restore across torn tail MUST be 100% bit-exact!"
            );
            assert!(rep.base_1bit_tamper_rejected, "{exp_world}: base 1-bit tamper must fail closed");
            assert!(rep.delta_payload_1bit_tamper_rejected, "{exp_world}: delta payload 1-bit tamper must fail closed");
            assert!(rep.delta_crc_1bit_tamper_rejected, "{exp_world}: delta CRC32 1-bit tamper must fail closed");
            assert!(rep.delta_truncation_rejected, "{exp_world}: delta truncation must fail closed");
            assert!(rep.broken_chain_rejected, "{exp_world}: broken delta chain must fail closed");

            if cadence <= 16 {
                assert!(
                    !rep.fits_r9_full_wal,
                    "{exp_world} P={cadence}: full 64 KiB WAL baseline must exceed R9 ceiling"
                );
            }
            assert!(
                rep.fits_r9_steady_delta_wal,
                "{exp_world} P={cadence}: CoW-Delta WAL must drive durability cleanly below R9 ({:.1} > {:.2})",
                rep.steady_delta_wal_bytes_per_tick,
                AC8_R9_CEILING_BYTES_PER_TICK
            );
            assert!(
                rep.delta_compression_vs_full > 10.0,
                "{exp_world} P={cadence}: expected >10x WAL compression vs full state, got {:.1}x",
                rep.delta_compression_vs_full
            );
        }
    }

    // 2. Honest adversarial stress control: 100% every-byte/every-stripe dirty (`256/256` stripes)
    for &cadence in &cadences {
        let rep = run_cow_delta_wal_adversarial_every_page_dirty_control(65_536, total_ticks, cadence)
            .unwrap_or_else(|e| panic!("adversarial every-page-dirty P={cadence}: {e}"));

        println!(
            "  {:<32} P={:<2} | dirty={:>5.1}/{:<3} | FULL={:>8.1} B/t (R9={:<5}) | DELTA={:>7.1} B/t (amort={:>7.1} B/t, {:>6.2}x, R9={:<5}) | enc={}us rep={}us | tear_exact={} tamper=5/5 hash={:#x}",
            rep.label,
            rep.ckpt_cadence,
            rep.avg_dirty_stripes,
            rep.total_stripes,
            rep.full_wal_bytes_per_tick,
            rep.fits_r9_full_wal,
            rep.steady_delta_wal_bytes_per_tick,
            rep.amortized_total_wal_bytes_per_tick,
            rep.delta_compression_vs_full,
            rep.fits_r9_steady_delta_wal,
            rep.encode_total_us,
            rep.replay_cold_us,
            rep.torn_tail_cold_restore_bit_exact,
            rep.final_state_hash
        );

        assert!((rep.avg_dirty_stripes - 256.0).abs() < 1e-6);
        assert!(rep.torn_tail_cold_restore_bit_exact);
        assert!(rep.base_1bit_tamper_rejected);
        assert!(rep.delta_payload_1bit_tamper_rejected);
        assert!(rep.delta_crc_1bit_tamper_rejected);
        assert!(rep.delta_truncation_rejected);
        assert!(rep.broken_chain_rejected);

        if cadence <= 16 {
            // Honest worst-case degradation: 100% dirty 64 KiB state degrades back to dense WAL and FAILS R9!
            assert!(
                !rep.fits_r9_steady_delta_wal,
                "adversarial every-page-dirty P={cadence} MUST honestly fail R9!"
            );
        } else {
            // At P=64, even 100%-dirty 64 KiB (~1,040 B/t) fits inside 1,519.22 B/t R9!
            assert!(
                rep.fits_r9_steady_delta_wal,
                "adversarial every-page-dirty P=64 (~1040 B/t) should fit R9"
            );
        }
    }
}
