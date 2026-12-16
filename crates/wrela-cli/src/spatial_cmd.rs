//! Live `wrela spatial` CLI subcommand (Phase 44 M7/M9):
//! Runs real compiled `.Wrela` worlds through `wrela-oracle` -> `ParIR` -> `Wasmtime`
//! exercising `HomeWorldSession` + ACID `DualSuperblock` power-loss tear/restore,
//! `Archipelago` CoW page sharing, persistent-pool multi-core `Parareal`,
//! `Pi5ResourceEnvelope` validation, `wrela-flash::chunk_pager` (6-mineral paged crust
//! + S6 cold slab), `wrela-flash::gutenberg_pack` (`WaveScroll`/`ShelfBrick` + bounded-RAM
//! `LibraryPager` + E4 Zone 15 isolation), and `wrela-flash::experiment_ledger`
//! (`DurableAuditCheckpoint`) atomic verification + tamper rejection.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use wrela_cli::spatial_runtime::{
    run_live_wrela_bitslice_breach_control, run_live_wrela_bitslice_column_scan,
    run_live_wrela_parareal, CompiledWrelaWorld, LiveWrelaArchipelago, LiveWrelaPararealSystem,
    LiveWrelaSpatialSession, SpatialRuntimeError, WrelaCoarsePredictor, WrelaTickInput,
};
use wrela_flash::chunk_pager::{
    morton3d_decode, ChunkCoord, ChunkPager, ChunkPagerError, CrustChunk, Mineral,
};
use wrela_flash::experiment_ledger::{
    CustodyPartition, DurableAuditCheckpoint, ExperimentManifest, LedgerError, ResourceCostLedger,
    E5_CONSECUTIVE_TRIGGER,
};
use wrela_flash::gutenberg_pack::{
    content_hash_to_glyph8d, pack_library_to_cold_bank, CopyrightLicense, GutenbergCatalog,
    GutenbergError, LibraryAccessPolicy, LibraryPager, ShelfAddress, SourceVolume,
    SEALED_EVAL_ZONE,
};
use wrela_flash::{NvmeSlabStore, FLASH_SLAB_MIN_BYTES};
use wrela_host::bitslice_exec::{BitSliceError, TritPlane64};
use wrela_host::fnv1a_64;
use wrela_host::parareal_sched::PararealConfig;
use wrela_host::spatial_os::SpatialOsError;
use wrela_host::time_schedule::Tick64;
use wrela_tune::oracle::OracleClient;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, String> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "wrela_spatial_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("create temp dir {}: {e}", dir.display()))?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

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

    // 7. Live `wrela-flash::chunk_pager`: 6-mineral paged crust extraction + S6 cold slab
    //    round-trip + 1-bit tamper rejection anchored to compiled world fingerprint.
    let crust_seed = compiled.world_fingerprint().max(1);
    let crust_tick = cfg.ticks as u64;
    let crust_coord = ChunkCoord::new(0, 0, 0, 0);
    let mut chunk_pager = ChunkPager::new(crust_seed, 64);
    chunk_pager.current_tick = crust_tick;
    let (
        crust_mined_mineral,
        crust_digest,
        crust_summary,
        crust_slab_bytes,
        crust_roundtrip_ok,
        crust_tamper_rejected,
    ) = {
        let chunk = chunk_pager
            .ensure_resident(crust_coord)
            .map_err(|e| format!("chunk_pager ensure_resident: {e}"))?;
        let mut target = None;
        for m in 0..4096u16 {
            let v = chunk.get_morton(m);
            if v.mineral.is_solid() && v.mineral != Mineral::Bedrock {
                let (lx, ly, lz) = morton3d_decode(m);
                target = Some((lx, ly, lz, v.mineral));
                break;
            }
        }
        let (mx, my, mz, mined_mineral) = target
            .ok_or_else(|| "chunk_pager crust contained no extractable solid voxel".to_string())?;
        let mine_out = chunk
            .mine_voxel(mx, my, mz, crust_tick)
            .map_err(|e| format!("chunk_pager mine_voxel: {e}"))?;
        if mine_out.mined_mineral != mined_mineral || chunk.fragments.is_empty() {
            return Err("chunk_pager mine_voxel did not conserve extracted mineral mass".into());
        }
        let water_q = ((ref_state_hash & 0x1F) as u16).max(4);
        let bio_q = (((ref_state_hash >> 8) & 0x1F) as u16).max(4);
        chunk
            .add_water(0, 15, 0, water_q, crust_tick)
            .map_err(|e| format!("chunk_pager add_water: {e}"))?;
        chunk
            .add_biomass(0, 15, 0, bio_q, crust_tick)
            .map_err(|e| format!("chunk_pager add_biomass: {e}"))?;
        let _ = chunk.run_support_passes(16, crust_tick);
        chunk.next_active_tick = crust_tick + 64;
        let summary = chunk.restrict();
        let digest = chunk.canonical_digest();

        let sleep_cert = chunk_pager
            .sleep_chunk(crust_coord)
            .map_err(|e| format!("chunk_pager sleep_chunk: {e}"))?;
        if chunk_pager.is_resident(crust_coord) || !chunk_pager.is_sleeping(crust_coord) {
            return Err("chunk_pager sleep_chunk did not transition chunk to cold slab".into());
        }
        let slab = chunk_pager
            .cold_bank
            .get(&crust_coord)
            .ok_or_else(|| "chunk_pager missing cold slab after sleep_chunk".to_string())?
            .slab
            .clone();
        let (reloaded_chunk, reloaded_cert) = CrustChunk::decode_cold_slab(&slab)
            .map_err(|e| format!("CrustChunk::decode_cold_slab: {e}"))?;
        let roundtrip_ok = reloaded_cert.state_digest == sleep_cert.state_digest
            && reloaded_chunk.canonical_digest() == digest
            && reloaded_chunk.restrict() == summary;
        if !roundtrip_ok {
            return Err("chunk_pager cold slab roundtrip digest/mass mismatch".into());
        }
        let mut bad_slab = slab.clone();
        bad_slab[16] ^= 0x80;
        let tamper_rejected = matches!(
            CrustChunk::decode_cold_slab(&bad_slab),
            Err(ChunkPagerError::ChecksumMismatch { .. }) | Err(ChunkPagerError::CorruptSlab(_))
        );
        if !tamper_rejected {
            return Err("chunk_pager failed to reject 1-bit cold slab tamper".into());
        }
        (
            format!("{mined_mineral:?}"),
            digest,
            summary,
            slab.len(),
            roundtrip_ok,
            tamper_rejected,
        )
    };

    // 8. Live `wrela-flash::gutenberg_pack`: physical `WaveScroll`/`ShelfBrick` inscription
    //    + bounded-RAM `LibraryPager` + E4 Zone 15 isolation + 1-bit tamper rejection.
    let lib_dir = TempDirGuard::new("gutenberg")?;
    let scroll_text = format!(
        "wrela spatial archive {} ticks{} hash{:016x} mineral{} water{} bio{}",
        compiled.world_name,
        cfg.ticks,
        ref_state_hash,
        crust_mined_mineral,
        crust_summary.water_mass,
        crust_summary.biomass
    );
    let volumes = vec![
        SourceVolume {
            volume_id: 0,
            title: format!("{} Spatial Archive WaveScroll", compiled.world_name),
            license: CopyrightLicense::PublicDomainGutenberg,
            address: ShelfAddress {
                zone: 0,
                aisle: 0,
                shelf: 0,
                slot: 0,
            },
            representative_full_work: true,
            pages: vec![
                scroll_text.clone(),
                "euclid conservation hydrology spatial os checkpoint ledger".into(),
            ],
        },
        SourceVolume {
            volume_id: 9600,
            title: "Sealed Zone 15 Evaluation Fixture".into(),
            license: CopyrightLicense::PublicDomainGutenberg,
            address: ShelfAddress {
                zone: SEALED_EVAL_ZONE,
                aisle: 0,
                shelf: 0,
                slot: 0,
            },
            representative_full_work: false,
            pages: vec!["sealedzonefifteen isolatedconfirm tokenalpha tokenbeta tokengamma".into()],
        },
    ];
    let mut slab_store = NvmeSlabStore::open(lib_dir.path())
        .map_err(|e| format!("NvmeSlabStore::open: {e}"))?;
    let catalog = pack_library_to_cold_bank(&volumes, &mut slab_store, FLASH_SLAB_MIN_BYTES)
        .map_err(|e| format!("pack_library_to_cold_bank: {e}"))?;
    if catalog.e4_receipt.intersecting_windows != 0 {
        return Err("gutenberg_pack E4 contamination detected between Zone 0 and Zone 15".into());
    }
    let vol0 = catalog
        .find(0)
        .ok_or_else(|| "gutenberg_pack missing volume 0".to_string())?;
    if vol0.glyph_word != content_hash_to_glyph8d(vol0.content_hash) {
        return Err("gutenberg_pack ShelfBrick glyph_word diverged from content_hash".into());
    }
    let vol0_glyph_word = vol0.glyph_word;
    let vol0_content_hash = vol0.content_hash;
    let cat_bytes = catalog
        .to_bytes()
        .map_err(|e| format!("GutenbergCatalog::to_bytes: {e}"))?;
    let reloaded_cat = GutenbergCatalog::from_bytes(&cat_bytes)
        .map_err(|e| format!("GutenbergCatalog::from_bytes: {e}"))?;
    let cat_roundtrip_ok = reloaded_cat.find(0).map(|e| e.content_hash) == Some(vol0_content_hash)
        && reloaded_cat.e4_receipt.intersecting_windows == 0;
    if !cat_roundtrip_ok {
        return Err("gutenberg_pack catalog binary roundtrip mismatch".into());
    }
    let mut bad_cat = cat_bytes.clone();
    let cat_flip = bad_cat.len() / 2;
    bad_cat[cat_flip] ^= 0x01;
    let cat_tamper_rejected = GutenbergCatalog::from_bytes(&bad_cat).is_err();
    if !cat_tamper_rejected {
        return Err("gutenberg_pack failed to reject 1-bit catalog tamper".into());
    }

    let ram_cap = 128 * 1024usize;
    let mut lib_pager = LibraryPager::new(
        reloaded_cat,
        LibraryAccessPolicy {
            allow_sealed_zone15: false,
            max_open_volumes: 4,
            ram_cap_bytes: ram_cap,
        },
    )
    .map_err(|e| format!("LibraryPager::new: {e}"))?;
    let read_open = lib_pager
        .read_page(0, 0, &slab_store)
        .map_err(|e| format!("LibraryPager::read_page(0, 0): {e}"))?;
    let open_read_verified = read_open == scroll_text;
    let resident_ram_bytes = lib_pager.resident_bytes();
    let ram_bounded = resident_ram_bytes <= ram_cap;
    let zone15_isolated = matches!(
        lib_pager.read_page(9600, 0, &slab_store),
        Err(GutenbergError::SealedZoneDenied {
            volume_id: 9600,
            zone: 15
        })
    );
    if !open_read_verified || !ram_bounded || !zone15_isolated {
        return Err("gutenberg_pack LibraryPager read/RAM-cap/Zone-15 check failed".into());
    }

    // 9. Live `wrela_host::bitslice_exec`: exact 64-lane `BitSlice64<32>` + `TritPlane64`
    //    scan on real compiled `.Wrela` state column + 1-cell breach & corrupted-plane controls.
    let (bs_col_name, _, bs_card) = compiled
        .largest_state_i32_column()
        .map_err(|e| format!("largest_state_i32_column: {e}"))?;
    let bs_rep = run_live_wrela_bitslice_column_scan(
        &compiled,
        &ref_state,
        &bs_col_name,
        0,
        1,
        64,
    )
    .map_err(|e| format!("run_live_wrela_bitslice_column_scan: {e}"))?;
    if !bs_rep.exact_zero_lsb_parity || !bs_rep.trit_plane_invariant_valid {
        return Err("BitSlice64<32> scan diverged from scalar per-cell scan".into());
    }
    let breach_target = (bs_card / 2).min(bs_card.saturating_sub(1));
    let (breach_detected, breach_cell) =
        run_live_wrela_bitslice_breach_control(&compiled, &ref_state, &bs_col_name, breach_target)
            .map_err(|e| format!("run_live_wrela_bitslice_breach_control: {e}"))?;
    if !breach_detected || breach_cell != Some(breach_target) {
        return Err("BitSlice64<32> 1-cell threshold-breach control failed".into());
    }
    let corrupt_trit_rejected = matches!(
        TritPlane64::from_raw(0b11, 0b10),
        Err(BitSliceError::CorruptedTritPlane { overlap_mask: 0b10 })
    );
    if !corrupt_trit_rejected {
        return Err("TritPlane64 failed to reject corrupted overlapping bitplanes".into());
    }

    // 10. Seal real `wrela-flash::experiment_ledger::DurableAuditCheckpoint` + tamper check.
    let manifest = ExperimentManifest {
        manifest_id: format!("spatial-cli-{}-t{}-i{}-w{}", compiled.world_name, cfg.ticks, cfg.islands, cfg.workers),
        claim: "Real compiled .Wrela Spatial OS, Archipelago CoW, Parareal, BitSlice64, ChunkPager, and GutenbergPack bit-exactness check".into(),
        phase: "Phase44-M10".into(),
        arm: "wrela_spatial_cli".into(),
        prior_tag: "251ddda".into(),
        source_commit_digest: compiled.world_fingerprint().max(1),
        config_digest: ref_state_hash ^ cow_rep.host_report.compression_ratio_x100 ^ crust_digest ^ vol0_content_hash ^ bs_rep.mask_digest,
        world_family: compiled.world_name.clone(),
        lineage_ids: vec![1, cfg.islands as u64, cfg.workers as u64],
        intervention_tick: half as u64,
        partition: CustodyPartition::DevelopmentPilot,
        scorer_version: 1,
        hidden_task_digest: par_rep.final_state_hash.max(1),
        primary_outcome: "spatial_cow_parareal_flash_bit_exact".into(),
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
            "chunk_pager": {
                "mined_mineral": crust_mined_mineral,
                "fragment_mass": crust_summary.fragment_mass,
                "water_mass": crust_summary.water_mass,
                "biomass": crust_summary.biomass,
                "cold_slab_bytes": crust_slab_bytes,
                "canonical_digest": format!("{crust_digest:#018x}"),
                "sleep_roundtrip_verified": crust_roundtrip_ok,
                "tamper_rejected": crust_tamper_rejected
            },
            "gutenberg_pack": {
                "volume0_glyph_word": format!("{vol0_glyph_word:#010x}"),
                "volume0_content_hash": format!("{vol0_content_hash:#018x}"),
                "catalog_bytes": cat_bytes.len(),
                "e4_intersecting_windows": catalog.e4_receipt.intersecting_windows,
                "resident_ram_bytes": resident_ram_bytes,
                "ram_bounded": ram_bounded,
                "open_read_verified": open_read_verified,
                "zone15_isolated": zone15_isolated,
                "catalog_roundtrip_verified": cat_roundtrip_ok,
                "tamper_rejected": cat_tamper_rejected
            },
            "bitslice_exec": {
                "column": bs_rep.column_name,
                "card": bs_rep.card,
                "num_tiles": bs_rep.num_tiles,
                "min": bs_rep.bs_min,
                "max": bs_rep.bs_max,
                "high_trigger_count": bs_rep.high_trigger_count,
                "low_quiescent_count": bs_rep.low_quiescent_count,
                "zero_lsb_exact": bs_rep.exact_zero_lsb_parity,
                "breach_control_pinpointed": breach_detected,
                "breach_cell": breach_target,
                "corrupt_trit_rejected": corrupt_trit_rejected,
                "mask_digest": format!("{:#018x}", bs_rep.mask_digest)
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
            "cold_speedup_vs_raw_wasm": (par_rep.cold_speedup_vs_raw_wasm * 100.0).round() / 100.0,
            "bitslice_transpose_ns": bs_rep.transpose_ns,
            "bitslice_cold_single_speedup": (bs_rep.cold_single_speedup * 100.0).round() / 100.0,
            "bitslice_amortized_64q_speedup": (bs_rep.amortized_multi_speedup * 100.0).round() / 100.0,
            "bitslice_warm_64q_speedup": (bs_rep.warm_resident_multi_speedup * 100.0).round() / 100.0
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
