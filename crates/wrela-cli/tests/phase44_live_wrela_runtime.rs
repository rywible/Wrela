//! Phase 44 Production Wrela Graduation Suite (#220 — Closing Silo #5):
//! Exercises `HomeWorldSession`, `DualSuperblock`, `Pi5ResourceEnvelope`,
//! `Tick64`/`RolloverQueue`, and `HashlifeDagCache` directly on **REAL compiled
//! `.Wrela` worlds** (`cartridges/showcase/FrontierWorld.Wrela` and
//! `cartridges/bench_v2/phase40_watershed.Wrela`) executing through the verified
//! `wrela-oracle` (`ParIR -> Wasmtime`) pipeline.
//!
//! Zero standalone Rust mini-worlds or synthetic toy grids!

use std::path::PathBuf;
use wrela_cli::spatial_runtime::{
    measure_wrela_page_hashlife_dedup, verify_live_wasm_parir_parity, CompiledWrelaWorld,
    LiveWrelaSpatialSession, SpatialRuntimeError,
};
use wrela_host::fnv1a_64;
use wrela_host::hashlife_dag::DEFAULT_DAG_MAX_BYTES;
use wrela_host::spatial_os::SpatialOsError;
use wrela_host::time_schedule::Tick64;
use wrela_tune::oracle::{OracleClient, OracleWorker};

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

    let receipt = live.return_home_live().unwrap();
    assert_eq!(
        receipt.paused_child_branch.as_deref(),
        Some("what_if_drought")
    );
    assert!(receipt.child_paused_delta_tau_zero);
    assert_eq!(live.tick64, Tick64::new(0, 18));
    assert_eq!(live.active_vm.state(), tick18_state.as_slice());

    // Re-anchor durable checkpoint on Home at tick 18 before simulating power cut mid-write
    let home_gen = live.set_rollover_clock_position(Tick64::new(0, 18)).unwrap();

    // 4b. Simulate sudden power loss mid-write while committing tick 19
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
