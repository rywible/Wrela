//! Live `wrela spatial` CLI subcommand (Phase 44 M7):
//! Runs real compiled `.Wrela` worlds through `wrela-oracle` -> `ParIR` -> `Wasmtime`
//! exercising `HomeWorldSession` + ACID `DualSuperblock` power-loss tear/restore,
//! `Archipelago` CoW page sharing, persistent-pool multi-core `Parareal`,
//! `Pi5ResourceEnvelope` validation, and `wrela-flash::experiment_ledger`
//! (`DurableAuditCheckpoint`) atomic verification + tamper rejection.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use wrela_cli::spatial_runtime::{
    run_live_wrela_parareal, CompiledWrelaWorld, LiveWrelaArchipelago, LiveWrelaPararealSystem,
    LiveWrelaSpatialSession, SpatialRuntimeError, WrelaCoarsePredictor, WrelaTickInput,
};
use wrela_flash::experiment_ledger::{
    CustodyPartition, DurableAuditCheckpoint, ExperimentManifest, LedgerError, ResourceCostLedger,
    E5_CONSECUTIVE_TRIGGER,
};
use wrela_host::fnv1a_64;
use wrela_host::parareal_sched::PararealConfig;
use wrela_host::spatial_os::SpatialOsError;
use wrela_host::time_schedule::Tick64;
use wrela_tune::oracle::OracleClient;

const FUEL_PER_TICK: u64 = 1_000_000_000;

fn spatial_usage() {
    eprintln!(
        "usage: wrela spatial --check <cartridge.Wrela> [--ticks N] [--islands K] [--workers W] [--oracle BIN]\n\
         \n\
         options:\n\
         \x20 --check <file.Wrela>  Compile and verify a real .Wrela cartridge through Spatial OS, Archipelago CoW, Parareal, Pi 5 envelope, and ExperimentLedger\n\
         \x20 --ticks N             Logical ticks to run (default: 32, range: 2..=4096)\n\
         \x20 --islands K           Number of isolated Archipelago CoW islands (default: 16, range: 1..=1024)\n\
         \x20 --workers W           Pre-compiled Parareal worker count (default: 4, range: 1..=64)\n\
         \x20 --oracle BIN          Optional explicit path to wrela-oracle binary\n\
         \x20 -h, --help            Show this help message"
    );
}

struct SpatialCliArgs {
    cartridge: PathBuf,
    ticks: usize,
    islands: usize,
    workers: usize,
    oracle_bin: Option<PathBuf>,
}

fn parse_usize_flag(args: &[String], i: &mut usize, flag: &str) -> Result<usize, String> {
    *i += 1;
    let raw = args
        .get(*i)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    raw.parse::<usize>()
        .map_err(|_| format!("invalid integer for {flag}: {raw:?}"))
}

fn parse_args(args: &[String]) -> Result<Option<SpatialCliArgs>, String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        spatial_usage();
        return Ok(None);
    }

    let mut cartridge: Option<PathBuf> = None;
    let mut ticks: usize = 32;
    let mut islands: usize = 16;
    let mut workers: usize = 4;
    let mut oracle_bin: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--check" => {
                i += 1;
                let path = args
                    .get(i)
                    .ok_or_else(|| "missing cartridge path for --check".to_string())?;
                if path.starts_with('-') {
                    return Err(format!("expected cartridge path after --check, got {path:?}"));
                }
                cartridge = Some(PathBuf::from(path));
            }
            "--ticks" => {
                ticks = parse_usize_flag(args, &mut i, "--ticks")?;
            }
            "--islands" => {
                islands = parse_usize_flag(args, &mut i, "--islands")?;
            }
            "--workers" => {
                workers = parse_usize_flag(args, &mut i, "--workers")?;
            }
            "--oracle" => {
                i += 1;
                let bin = args
                    .get(i)
                    .ok_or_else(|| "missing path for --oracle".to_string())?;
                oracle_bin = Some(PathBuf::from(bin));
            }
            other => {
                return Err(format!("unknown argument for `wrela spatial`: {other:?}"));
            }
        }
        i += 1;
    }

    let cartridge = cartridge.ok_or_else(|| {
        "missing required `--check <cartridge.Wrela>` option".to_string()
    })?;
    if !(2..=4096).contains(&ticks) {
        return Err(format!("--ticks must be in 2..=4096, got {ticks}"));
    }
    if !(1..=1024).contains(&islands) {
        return Err(format!("--islands must be in 1..=1024, got {islands}"));
    }
    if !(1..=64).contains(&workers) {
        return Err(format!("--workers must be in 1..=64, got {workers}"));
    }

    Ok(Some(SpatialCliArgs {
        cartridge,
        ticks,
        islands,
        workers,
        oracle_bin,
    }))
}

fn discover_oracle_path(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    if let Some(env_p) = std::env::var_os("WRELA_ORACLE") {
        return Some(PathBuf::from(env_p));
    }
    let rel = PathBuf::from("spec/.lake/build/bin/wrela-oracle");
    if rel.exists() {
        return Some(rel);
    }
    None
}

fn run_spatial_check(cfg: &SpatialCliArgs) -> Result<serde_json::Value, String> {
    if !cfg.cartridge.is_file() {
        return Err(format!(
            "cartridge file does not exist: {}",
            cfg.cartridge.display()
        ));
    }

    let oracle_path = discover_oracle_path(cfg.oracle_bin.as_deref());
    let mut worker = OracleClient::discover(oracle_path.as_deref())
        .map_err(|e| format!("discover wrela-oracle: {e}"))?
        .spawn_worker()
        .map_err(|e| format!("spawn wrela-oracle worker: {e}"))?;

    // 1. Compile real `.Wrela` cartridge through `wrela-oracle` (`link -> abi -> par -> wasm`).
    let compiled = CompiledWrelaWorld::compile_from_file(&mut worker, &cfg.cartridge)
        .map_err(|e| format!("compile {}: {e}", cfg.cartridge.display()))?;

    // 2. Validate real Pi 5 hardware resource envelope against compiled sizes.
    let pi5_env = compiled.pi5_envelope(2 * 1024 * 1024);
    pi5_env
        .validate()
        .map_err(|e| format!("Pi5ResourceEnvelope validation failed: {e}"))?;

    // 3. Uninterrupted serial Wasmtime reference over `cfg.ticks`.
    let mut ref_vm = compiled
        .instantiate(&compiled.init_state_bytes)
        .map_err(|e| format!("instantiate reference VM: {e}"))?;
    for _ in 0..cfg.ticks {
        ref_vm
            .step_v2(FUEL_PER_TICK)
            .map_err(|e| format!("reference step_v2 failed: {e}"))?;
    }
    let ref_state = ref_vm.state().to_vec();
    let ref_state_hash = fnv1a_64(&ref_state);
    let ref_output_hash = fnv1a_64(ref_vm.output());

    // 4. Live `HomeWorldSession` + ACID `DualSuperblock` branching, return-home checkpoint,
    //    power-loss tear mid-write, cold `WrelaInstance` restore, and negative controls.
    let half = (cfg.ticks / 2).max(1);
    let rem = cfg.ticks - half;
    let mut live = LiveWrelaSpatialSession::new(compiled.clone(), FUEL_PER_TICK)
        .map_err(|e| format!("init LiveWrelaSpatialSession: {e}"))?;
    live.step_ticks(half as u64)
        .map_err(|e| format!("spatial session step half: {e}"))?;
    let half_state_hash = live.active_state_hash();

    live.branch_live("spatial_cli_what_if")
        .map_err(|e| format!("branch_live: {e}"))?;
    live.step_ticks(2)
        .map_err(|e| format!("step child branch: {e}"))?;
    let branch_gen = live
        .active_superblock_gen()
        .map_err(|e| format!("active_superblock_gen: {e}"))?;
    let home_receipt = live
        .return_home_live()
        .map_err(|e| format!("return_home_live: {e}"))?;
    if !home_receipt.child_paused_delta_tau_zero {
        return Err("return_home_live did not pause child with PAUSED (Δτ = 0)".into());
    }
    let home_gen = live
        .active_superblock_gen()
        .map_err(|e| format!("active_superblock_gen after return_home: {e}"))?;
    if home_gen != branch_gen + 1 {
        return Err(format!(
            "return_home_live did not commit monotonic superblock gen (expected {}, got {})",
            branch_gen + 1,
            home_gen
        ));
    }

    let tear = live
        .simulate_power_loss_tear_mid_write()
        .map_err(|e| format!("simulate_power_loss_tear_mid_write: {e}"))?;
    if live.durable_superblock.slots[tear.torn_slot_index].is_valid() {
        return Err("torn DualSuperblock slot unexpectedly passed checksum validation".into());
    }

    let (mut restored, restore_report) = LiveWrelaSpatialSession::cold_restore(
        compiled.clone(),
        &live.durable_superblock,
        &live.wal,
        Some(home_gen),
        FUEL_PER_TICK,
    )
    .map_err(|e| format!("cold_restore from torn superblock failed: {e}"))?;
    if restore_report.restored_branch != "home"
        || restore_report.restored_tick64 != Tick64::new(0, half as u32)
        || restore_report.restored_state_hash != half_state_hash
    {
        return Err("cold_restore state/tick/branch mismatch on Home checkpoint".into());
    }

    restored
        .step_ticks(rem as u64)
        .map_err(|e| format!("resumed step_ticks failed: {e}"))?;
    let torn_cold_restore_bit_exact = restored.active_vm.state() == ref_state.as_slice()
        && restored.active_state_hash() == ref_state_hash
        && restored.active_output_hash() == ref_output_hash;
    if !torn_cold_restore_bit_exact {
        return Err("cold-restored session diverged from uninterrupted serial Wasmtime".into());
    }

    let stale_epoch_rejected = matches!(
        LiveWrelaSpatialSession::cold_restore(
            compiled.clone(),
            &live.durable_superblock,
            &live.wal,
            Some(home_gen + 1),
            FUEL_PER_TICK,
        ),
        Err(SpatialRuntimeError::StaleEpochRejected { .. })
    );
    let mut bad_sb = live.durable_superblock.clone();
    bad_sb.slots[0].checksum ^= 0xDEAD;
    bad_sb.slots[1].checksum ^= 0xBEEF;
    let double_corrupt_rejected = matches!(
        LiveWrelaSpatialSession::cold_restore(
            compiled.clone(),
            &bad_sb,
            &live.wal,
            None,
            FUEL_PER_TICK,
        ),
        Err(SpatialRuntimeError::SpatialOs(
            SpatialOsError::SuperblockCorrupted(_)
        ))
    );
    if !stale_epoch_rejected || !double_corrupt_rejected {
        return Err("DualSuperblock negative controls failed to reject corruption/stale epoch".into());
    }

    // 5. Live `Archipelago` CoW over `cfg.islands` isolated `.Wrela` islands.
    let page_words = if compiled.init_state_bytes.len() <= 131_072 {
        64
    } else {
        256
    };
    let mut arch = LiveWrelaArchipelago::new(compiled.clone(), cfg.islands, page_words, FUEL_PER_TICK)
        .map_err(|e| format!("init LiveWrelaArchipelago: {e}"))?;
    let arch_step_ticks = cfg.ticks.min(4) as u64;
    let active_islands: Vec<usize> = if cfg.islands == 1 {
        vec![0]
    } else {
        let count = (cfg.islands / 4).clamp(1, 8).min(cfg.islands - 1);
        (1..=count).collect()
    };
    for &id in &active_islands {
        arch.step_island(id, arch_step_ticks, None)
            .map_err(|e| format!("archipelago step_island({id}): {e}"))?;
    }
    let zero_bleed_verified = if cfg.islands >= 2 {
        arch.islands[0].overlay.private_page_count() == 0
            && arch
                .materialize_island_state(0)
                .map_err(|e| format!("materialize island 0: {e}"))?
                == compiled.init_state_bytes
    } else {
        true
    };
    if !zero_bleed_verified {
        return Err("Archipelago CoW zero-bleed check failed on untouched island 0".into());
    }
    let sample_id = active_islands[0];
    let mut sample_ref_vm = compiled
        .instantiate(&compiled.init_state_bytes)
        .map_err(|e| format!("instantiate archipelago sample ref VM: {e}"))?;
    for _ in 0..arch_step_ticks {
        sample_ref_vm
            .step_v2(FUEL_PER_TICK)
            .map_err(|e| format!("archipelago sample ref step_v2: {e}"))?;
    }
    let standalone_parity_bit_exact = arch
        .materialize_island_state(sample_id)
        .map_err(|e| format!("materialize active island {sample_id}: {e}"))?
        == sample_ref_vm.state();
    if !standalone_parity_bit_exact {
        return Err("Archipelago CoW island diverged from standalone WrelaInstance".into());
    }
    let cow_rep = arch.memory_report();

    // 6. Live Pre-Compiled Multi-Core `Parareal` + Forced Hash-Collision Control.
    let inputs: Vec<WrelaTickInput> = (0..cfg.ticks)
        .map(|t| WrelaTickInput {
            tick_index: t,
            channel_push: None,
        })
        .collect();
    let warm_pred = LiveWrelaPararealSystem::record_warm_baseline(&compiled, &inputs, FUEL_PER_TICK)
        .map_err(|e| format!("record_warm_baseline: {e}"))?;
    let par_sys = LiveWrelaPararealSystem::new_with_workers(
        compiled.clone(),
        cfg.workers,
        FUEL_PER_TICK,
        warm_pred,
    )
    .map_err(|e| format!("init LiveWrelaPararealSystem: {e}"))?;
    let target_windows = (cfg.workers * 2).min(cfg.ticks).max(1);
    let window_size = (cfg.ticks / target_windows).max(1);
    let max_windows = cfg.ticks.div_ceil(window_size);
    let par_cfg = PararealConfig {
        window_size,
        max_windows,
        max_iterations: (max_windows as u32 + 4).max(8),
        num_threads: cfg.workers,
        adaptive_backoff: false,
        disable_serial_fallback: true,
        force_hash_collision: false,
    };
    let par_rep = run_live_wrela_parareal(&par_sys, &inputs, par_cfg)
        .map_err(|e| format!("run_live_wrela_parareal: {e}"))?;
    let parareal_bit_exact = par_rep.bit_exact_state
        && par_rep.bit_exact_events
        && par_rep.bit_exact_stop
        && par_rep.final_state_hash == ref_state_hash;
    if !parareal_bit_exact || par_rep.runtime_jit_compiles != 0 {
        return Err(format!(
            "Parareal check failed (bit_exact={parareal_bit_exact}, runtime_jit_compiles={})",
            par_rep.runtime_jit_compiles
        ));
    }

    // Forced hash-collision negative control over a short multi-window prefix using naive predictor.
    let coll_ticks = cfg.ticks.min(8).max(2);
    let coll_inputs = &inputs[..coll_ticks];
    let coll_sys = LiveWrelaPararealSystem::new_with_workers(
        compiled.clone(),
        cfg.workers.min(2),
        FUEL_PER_TICK,
        WrelaCoarsePredictor::ClockAdvanceOnly,
    )
    .map_err(|e| format!("init collision-control Parareal system: {e}"))?;
    let coll_cfg = PararealConfig {
        window_size: (coll_ticks / 2).max(1),
        max_windows: 2,
        max_iterations: 4,
        num_threads: cfg.workers.min(2),
        adaptive_backoff: false,
        disable_serial_fallback: true,
        force_hash_collision: true,
    };
    let coll_rep = run_live_wrela_parareal(&coll_sys, coll_inputs, coll_cfg)
        .map_err(|e| format!("run collision-control Parareal: {e}"))?;
    if !coll_rep.bit_exact_state || coll_rep.metrics.hash_collisions_caught == 0 {
        return Err(
            "Parareal forced-hash-collision control failed to reject structural mismatch".into(),
        );
    }

    // 7. Seal real `wrela-flash::experiment_ledger::DurableAuditCheckpoint` + tamper check.
    let manifest = ExperimentManifest {
        manifest_id: format!("spatial-cli-{}-t{}-i{}-w{}", compiled.world_name, cfg.ticks, cfg.islands, cfg.workers),
        claim: "Real compiled .Wrela Spatial OS, Archipelago CoW, and Parareal bit-exactness check".into(),
        phase: "Phase44-M7".into(),
        arm: "wrela_spatial_cli".into(),
        prior_tag: "a67223e".into(),
        source_commit_digest: compiled.world_fingerprint().max(1),
        config_digest: ref_state_hash ^ cow_rep.host_report.compression_ratio_x100,
        world_family: compiled.world_name.clone(),
        lineage_ids: vec![1, cfg.islands as u64, cfg.workers as u64],
        intervention_tick: half as u64,
        partition: CustodyPartition::DevelopmentPilot,
        scorer_version: 1,
        hidden_task_digest: par_rep.final_state_hash.max(1),
        primary_outcome: "spatial_cow_parareal_bit_exact".into(),
        direction_higher_is_better: true,
        min_effect_delta_q16: 65_536,
        absolute_floor_q16: 65_536,
        outcome_range_q16: 65_536,
        budget_mj_per_arm: 500_000,
        budget_usd_cents: 500,
        timeout_horizon_ticks: (cfg.ticks as u64).max(1),
        multiplicity_m: 1,
        alarm_consecutive_limit: E5_CONSECUTIVE_TRIGGER,
    };
    let mut audit_ckpt = DurableAuditCheckpoint::new(manifest)
        .map_err(|e| format!("DurableAuditCheckpoint::new: {e}"))?;
    let mut costs = ResourceCostLedger::default();
    costs
        .charge_arm(true, (cfg.ticks as u64) * 100, 100, 1, &audit_ckpt.manifest)
        .map_err(|e| format!("ResourceCostLedger::charge_arm: {e}"))?;
    audit_ckpt.costs = costs;
    audit_ckpt
        .verify_integrity()
        .map_err(|e| format!("DurableAuditCheckpoint::verify_integrity: {e}"))?;
    let ledger_bytes = audit_ckpt
        .to_bytes()
        .map_err(|e| format!("DurableAuditCheckpoint::to_bytes: {e}"))?;
    let restored_ckpt = DurableAuditCheckpoint::from_bytes(&ledger_bytes)
        .map_err(|e| format!("DurableAuditCheckpoint::from_bytes: {e}"))?;
    let roundtrip_verified = restored_ckpt == audit_ckpt;
    if !roundtrip_verified {
        return Err("DurableAuditCheckpoint binary roundtrip mismatch".into());
    }
    let mut tampered = ledger_bytes.clone();
    let flip_idx = tampered.len() - 1;
    tampered[flip_idx] ^= 0x01;
    let tamper_rejected = matches!(
        DurableAuditCheckpoint::from_bytes(&tampered),
        Err(LedgerError::CorruptLedger(_))
    );
    if !tamper_rejected {
        return Err("DurableAuditCheckpoint failed to reject 1-bit checksum tamper".into());
    }

    Ok(serde_json::json!({
        "status": "ok",
        "deterministic_receipt": {
            "world": compiled.world_name,
            "state_bytes": compiled.init_state_bytes.len(),
            "wasm_bytes": compiled.wasm_bytes.len(),
            "parir_verified": compiled.parir_verified,
            "ticks": cfg.ticks,
            "islands": cfg.islands,
            "workers": cfg.workers,
            "pi5_envelope": {
                "active_ram_bytes": pi5_env.total_active_ram_bytes(),
                "seed_bundle_bytes": pi5_env.seed_bundle_bytes,
                "valid": true
            },
            "spatial_os": {
                "home_gen": home_gen,
                "torn_slot_index": tear.torn_slot_index,
                "restored_branch": restore_report.restored_branch,
                "torn_cold_restore_bit_exact": torn_cold_restore_bit_exact,
                "final_state_hash": format!("{ref_state_hash:#018x}"),
                "stale_epoch_rejected": stale_epoch_rejected,
                "double_corrupt_rejected": double_corrupt_rejected
            },
            "archipelago_cow": {
                "num_islands": cow_rep.host_report.num_islands,
                "active_islands_stepped": active_islands.len(),
                "zero_bleed_verified": zero_bleed_verified,
                "standalone_parity_bit_exact": standalone_parity_bit_exact,
                "dense_bytes": cow_rep.host_report.unshared_dense_bytes,
                "actual_bytes": cow_rep.host_report.total_actual_bytes,
                "shared_base_bytes": cow_rep.host_report.shared_base_bytes,
                "private_cow_bytes": cow_rep.host_report.total_private_cow_bytes,
                "index_overhead_bytes": cow_rep.host_report.total_index_overhead_bytes,
                "compression_ratio_x100": cow_rep.host_report.compression_ratio_x100,
                "shared_pages": cow_rep.total_shared_pages,
                "private_pages": cow_rep.total_private_pages
            },
            "parareal": {
                "window_size": par_rep.window_size,
                "workers": par_rep.num_threads,
                "cold_jit_compiles": par_rep.cold_jit_compiles,
                "runtime_jit_compiles": par_rep.runtime_jit_compiles,
                "iterations": par_rep.metrics.iterations,
                "fine_steps_executed": par_rep.metrics.fine_steps_executed,
                "speculative_windows_accepted": par_rep.metrics.speculative_windows_accepted,
                "speculative_windows_rolled_back": par_rep.metrics.speculative_windows_rolled_back,
                "bit_exact": parareal_bit_exact,
                "final_state_hash": format!("{:#018x}", par_rep.final_state_hash),
                "forced_hash_collisions_caught": coll_rep.metrics.hash_collisions_caught
            },
            "experiment_ledger": {
                "manifest_commitment_hash": format!("{:#018x}", audit_ckpt.manifest_commitment),
                "checkpoint_bytes": ledger_bytes.len(),
                "roundtrip_verified": roundtrip_verified,
                "tamper_rejected": tamper_rejected
            }
        },
        "timing_telemetry": {
            "cold_pool_init_us": par_rep.cold_pool_init_us,
            "cold_serial_compile_us": par_rep.cold_serial_compile_us,
            "serial_us": par_rep.serial_us,
            "raw_wasm_serial_us": par_rep.raw_wasm_serial_us,
            "parareal_us": par_rep.parareal_us,
            "warm_speedup": (par_rep.speedup * 100.0).round() / 100.0,
            "warm_speedup_vs_raw_wasm": (par_rep.speedup_vs_raw_wasm * 100.0).round() / 100.0,
            "cold_speedup": (par_rep.cold_speedup * 100.0).round() / 100.0,
            "cold_speedup_vs_raw_wasm": (par_rep.cold_speedup_vs_raw_wasm * 100.0).round() / 100.0
        }
    }))
}

pub fn run_spatial_cli(args: &[String]) -> ExitCode {
    let parsed = match parse_args(args) {
        Ok(Some(cfg)) => cfg,
        Ok(None) => return ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            spatial_usage();
            return ExitCode::from(2);
        }
    };

    match run_spatial_check(&parsed) {
        Ok(json) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json).expect("serialize spatial check JSON")
            );
            ExitCode::SUCCESS
        }
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(1)
        }
    }
}
