//! Phase 39.5 Step 7: Empirical `R1–R9` Resource Profiler & First-Obstruction
//! Detector measuring REAL compiled Frontier cartridges (`wrela-oracle` ABI/SRAM/
//! Wasm/WGSL), cold-bank paging (`gutenberg_pack`), durable receipts, and
//! Blackwell 1-hour / 1-minute century feasibility envelopes.
use std::path::{Path, PathBuf};
use std::time::Instant;
use wrela_flash::experiment_ledger::{
    CustodyPartition, DurableAuditCheckpoint, E5_CONSECUTIVE_TRIGGER, ExperimentManifest,
};
use wrela_flash::gutenberg_pack::{
    CopyrightLicense, LibraryAccessPolicy, LibraryPager, SEALED_EVAL_ZONE, ShelfAddress,
    SourceVolume, WAVE_CANVAS_MAX_BYTES, WaveCanvasKind, WaveCanvasSlab,
    pack_library_to_cold_bank,
};
use wrela_flash::{FLASH_SLAB_MIN_BYTES, MOBILE_SAFARI_RAM_CAP_BYTES, OpfsMemorySlabStore};
use wrela_host::{CartridgeManifest, WrelaHost};
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};

const R3_PORTABLE_SRAM_CAP_BYTES: u64 = 16_384;
const S1_ADDRESS_SPACE_LIMIT_BYTES: u64 = 1 << 30;
const R5_SEED_BUNDLE_LIMIT_BYTES: u64 = 2_000_000;
const R9_CENTURY_TICKS: u64 = 63_072_000_000;
const R9_BLACKWELL_BW_BYTES_PER_SEC: u128 = 1_597_000_000_000; // 1,597 GB/s

fn worker() -> OracleWorker {
    let worker =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    OracleClient::discover(Some(&worker))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[derive(Debug)]
struct CompiledProfile {
    name: &'static str,
    state_bytes: u64,
    input_bytes: u64,
    output_bytes: u64,
    max_sram_shared_bytes: u64,
    wasm_bytes: usize,
    wgsl_bytes: usize,
}

fn profile_cartridge(w: &mut OracleWorker, rel: &'static str) -> CompiledProfile {
    let path = root().join(rel);
    let src = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let linked = w.link_file(&path, &src).unwrap();
    assert!(linked.accepted, "link {rel} failed: {}", linked.metadata);

    let abi = w.request(Operation::Inspect, &linked.artifact, "abi").unwrap();
    assert!(abi.accepted, "abi {rel} failed: {}", abi.metadata);
    let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
    let layout = manifest.layout();

    let wasm = w.request(Operation::Inspect, &linked.artifact, "wasm").unwrap();
    assert!(wasm.accepted, "wasm {rel} failed: {}", wasm.metadata);
    let wgsl = w.request(Operation::Inspect, &linked.artifact, "wgsl").unwrap();
    assert!(wgsl.accepted, "wgsl {rel} failed: {}", wgsl.metadata);
    let sram = w.request(Operation::Inspect, &linked.artifact, "sram").unwrap();
    let max_sram_shared_bytes = if sram.accepted {
        sram.metadata["passes"]
            .as_array()
            .map(|ps| {
                ps.iter()
                    .filter_map(|p| p["sharedBytes"].as_u64())
                    .max()
                    .unwrap_or(0)
            })
            .unwrap_or(0)
    } else {
        0
    };

    CompiledProfile {
        name: rel,
        state_bytes: layout.state_bytes as u64,
        input_bytes: layout.input_bytes as u64,
        output_bytes: layout.output_bytes as u64,
        max_sram_shared_bytes,
        wasm_bytes: wasm.artifact.len(),
        wgsl_bytes: wgsl.artifact.len(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum R9Obstruction {
    SramOverflow { required: u64, cap: u64 },
    BandwidthOverflow { bytes_per_tick: u64, allowed_bytes_per_tick: u64 },
    SerialStallOverflow { stall_secs: u64, wall_budget_secs: u64 },
    AmdahlCeiling { min_secs: u64, wall_budget_secs: u64 },
}

#[derive(Debug, Clone, Copy)]
struct R9CandidateEnvelope {
    sram_bytes: u64,
    device_bytes_per_tick: u64,
    global_stall_count: u64,
    stall_us_each: u64,
    baseline_tick_us: u64,
    /// Eligible fraction in ppm (1_000_000 = 100%).
    eligible_ppm: u64,
    wall_budget_secs: u64,
}

fn first_r9_obstruction(env: &R9CandidateEnvelope) -> Option<R9Obstruction> {
    if env.sram_bytes > R3_PORTABLE_SRAM_CAP_BYTES {
        return Some(R9Obstruction::SramOverflow {
            required: env.sram_bytes,
            cap: R3_PORTABLE_SRAM_CAP_BYTES,
        });
    }
    let allowed_bytes_per_tick = ((R9_BLACKWELL_BW_BYTES_PER_SEC * u128::from(env.wall_budget_secs))
        / u128::from(R9_CENTURY_TICKS)) as u64;
    if env.device_bytes_per_tick > allowed_bytes_per_tick {
        return Some(R9Obstruction::BandwidthOverflow {
            bytes_per_tick: env.device_bytes_per_tick,
            allowed_bytes_per_tick,
        });
    }
    let stall_secs = (u128::from(env.global_stall_count) * u128::from(env.stall_us_each)) / 1_000_000;
    if stall_secs >= u128::from(env.wall_budget_secs) {
        return Some(R9Obstruction::SerialStallOverflow {
            stall_secs: stall_secs as u64,
            wall_budget_secs: env.wall_budget_secs,
        });
    }
    // Amdahl lower bound from unaccelerated serial remainder `(1 - f) * T * baseline_tick_us`:
    let unaccel_ppm = 1_000_000u64.saturating_sub(env.eligible_ppm);
    let min_secs = (u128::from(R9_CENTURY_TICKS)
        * u128::from(env.baseline_tick_us)
        * u128::from(unaccel_ppm))
        / 1_000_000_000_000u128;
    if min_secs >= u128::from(env.wall_budget_secs) {
        return Some(R9Obstruction::AmdahlCeiling {
            min_secs: min_secs as u64,
            wall_budget_secs: env.wall_budget_secs,
        });
    }
    None
}

#[test]
fn r2_r3_compiled_frontier_cartridge_layouts_sram_and_sensor_packets() {
    let mut w = worker();
    let targets = [
        "cartridges/bench_v2/phase40_simulacrum.Wrela",
        "cartridges/bench_v2/phase41_arc_booth.Wrela",
        "cartridges/bench_v2/phase40_calorimeter.Wrela",
        "cartridges/showcase/EmbodiedWorld.Wrela",
    ];
    for rel in targets {
        let p = profile_cartridge(&mut w, rel);
        eprintln!(
            "[R2/R3 PROFILE] {}: state={} B, in={} B, out={} B, sram={} B, wasm={} B, wgsl={} B",
            p.name, p.state_bytes, p.input_bytes, p.output_bytes, p.max_sram_shared_bytes, p.wasm_bytes, p.wgsl_bytes
        );
        assert!(p.state_bytes > 0 && p.state_bytes < S1_ADDRESS_SPACE_LIMIT_BYTES);
        assert!(
            p.max_sram_shared_bytes > 0 && p.max_sram_shared_bytes <= R3_PORTABLE_SRAM_CAP_BYTES,
            "{} SRAM {} B must be in 1..={}",
            p.name,
            p.max_sram_shared_bytes,
            R3_PORTABLE_SRAM_CAP_BYTES
        );
        assert!(p.wasm_bytes > 0 && p.wgsl_bytes > 0);
    }

    // Verify exact 48-byte leech24 sensorium packet stride on EmbodiedWorld.Wrela (R3)
    // and measure real compiled mutable learning state per agent on phase41_arc_booth.Wrela (R2).
    let ew_path = root().join("cartridges/showcase/EmbodiedWorld.Wrela");
    let ew_src = std::fs::read(&ew_path).unwrap();
    let ew_link = w.link_file(&ew_path, &ew_src).unwrap();
    let ew_abi = w.request(Operation::Inspect, &ew_link.artifact, "abi").unwrap();
    let ew_manifest = CartridgeManifest::parse(&ew_abi.metadata).unwrap();
    let zero_state = vec![0u8; ew_manifest.layout().state_bytes];
    let sens_row = ew_manifest
        .field_row(&zero_state, "Sense__sensorium", 0)
        .unwrap();
    let sens_bytes: usize = sens_row.values().map(Vec::len).sum();
    assert_eq!(sens_bytes, 48, "leech24 sensorium packet must be exact 48 bytes");

    let arc_path = root().join("cartridges/bench_v2/phase41_arc_booth.Wrela");
    let arc_src = std::fs::read(&arc_path).unwrap();
    let arc_link = w.link_file(&arc_path, &arc_src).unwrap();
    let arc_abi = w.request(Operation::Inspect, &arc_link.artifact, "abi").unwrap();
    let arc_manifest = CartridgeManifest::parse(&arc_abi.metadata).unwrap();
    let arc_zero = vec![0u8; arc_manifest.layout().state_bytes];
    let mind_row = arc_manifest.field_row(&arc_zero, "Mind__", 0).unwrap();
    let mind_bytes: usize = mind_row.values().map(Vec::len).sum();
    eprintln!(
        "[R2/R3 AGENT STATE] EmbodiedWorld Sense__sensorium={} B/agent, ArcBooth Mind__*={} B/agent",
        sens_bytes, mind_bytes
    );
    assert_eq!(mind_bytes, 60, "residual_law private mind state must be 32 B fiber8 + 7*4 B scalars = 60 B");

    // R2/R3 dense 16^3 chunk check: 4096 * (16 B inventory + 4 B heat) = 81,920 B > 16,384 B SRAM!
    let dense_chunk_bytes: u64 = 16 * 16 * 16 * (16 + 4);
    assert_eq!(dense_chunk_bytes, 81_920);
    assert!(dense_chunk_bytes > R3_PORTABLE_SRAM_CAP_BYTES);
    // R3 3D stencil double-buffered tile (b=8, K=2, r=1, w=4): 2 * 4 * 12^3 = 13,824 B <= 16,384 B
    let tiled_stencil_bytes: u64 = 2 * 4 * 12 * 12 * 12;
    assert_eq!(tiled_stencil_bytes, 13_824);
    assert!(tiled_stencil_bytes <= R3_PORTABLE_SRAM_CAP_BYTES);
}

#[test]
fn r2_r5_r7_cold_paging_seed_bundle_halo_and_replica_sharing_bounds() {
    // 1) R2 Cold Library RAM cap (<= 128 MB) + WaveCanvas <= 4 KB
    let mut store = OpfsMemorySlabStore::default();
    let vols: Vec<SourceVolume> = (0..512u32)
        .map(|id| {
            let zone = if id < 480 { (id % 15) as u8 } else { SEALED_EVAL_ZONE };
            let tag = if zone == SEALED_EVAL_ZONE { "sealedr2" } else { "openr2" };
            SourceVolume {
                volume_id: id,
                title: format!("R2 Vol {id}"),
                license: CopyrightLicense::PublicDomainGutenberg,
                address: ShelfAddress { zone, aisle: 0, shelf: 0, slot: 0 },
                representative_full_work: false,
                pages: vec![format!("{tag} v{id} t0_{id} t1_{id} t2_{id} t3_{id} t4_{id} t5_{id} t6_{id} t7_{id}")],
            }
        })
        .collect();
    let cat = pack_library_to_cold_bank(&vols, &mut store, FLASH_SLAB_MIN_BYTES).unwrap();
    let mut pager = LibraryPager::new(
        cat,
        LibraryAccessPolicy {
            allow_sealed_zone15: false,
            max_open_volumes: 16,
            ram_cap_bytes: 128 * 1024,
        },
    )
    .unwrap();
    for id in [0u32, 100, 250, 479] {
        let _ = pager.read_page(id, 0, &store).unwrap();
    }
    assert!(pager.peak_resident_bytes <= 128 * 1024);
    assert!(pager.peak_resident_bytes <= MOBILE_SAFARI_RAM_CAP_BYTES);

    let canvas = WaveCanvasSlab::fit_from_pixels(
        1,
        WaveCanvasKind::DrawableSlate,
        CopyrightLicense::SyntheticProcedural,
        None,
        16,
        &vec![64i32; 256],
        16,
    )
    .unwrap();
    assert!(canvas.to_bytes().len() <= WAVE_CANVAS_MAX_BYTES);

    // 2) R5 Portable SeedBundle footprint check (compiled Wasm + ABI + manifest + receipt <= 2,000,000 B!)
    let mut w = worker();
    let p_sim = profile_cartridge(&mut w, "cartridges/bench_v2/phase40_simulacrum.Wrela");
    let p_arc = profile_cartridge(&mut w, "cartridges/bench_v2/phase41_arc_booth.Wrela");
    let receipt = DurableAuditCheckpoint::new(ExperimentManifest {
        manifest_id: "r5-seed-bundle-check".into(),
        claim: "portable seed bundle fits <= 2 MB".into(),
        phase: "39.5".into(),
        arm: "portable".into(),
        prior_tag: "none".into(),
        source_commit_digest: 0x1111,
        config_digest: 0x2222,
        world_family: "fold_valley".into(),
        lineage_ids: vec![1],
        intervention_tick: 1,
        partition: CustodyPartition::DevelopmentPilot,
        scorer_version: 1,
        hidden_task_digest: 0x3333,
        primary_outcome: "bytes".into(),
        direction_higher_is_better: false,
        min_effect_delta_q16: 0,
        absolute_floor_q16: 0,
        outcome_range_q16: 65536,
        budget_mj_per_arm: 1000,
        budget_usd_cents: 100,
        timeout_horizon_ticks: 1000,
        multiplicity_m: 1,
        alarm_consecutive_limit: E5_CONSECUTIVE_TRIGGER,
    })
    .unwrap()
    .to_bytes()
    .unwrap();
    let total_raw_seed_bundle = (p_sim.wasm_bytes + p_arc.wasm_bytes + receipt.len()) as u64;
    eprintln!(
        "[R5 SEED BUNDLE] raw combined wasm+receipt = {} B (limit {} B)",
        total_raw_seed_bundle, R5_SEED_BUNDLE_LIMIT_BYTES
    );
    assert!(total_raw_seed_bundle <= R5_SEED_BUNDLE_LIMIT_BYTES);

    // 3) R7 Halo overhead (66^3 - 64^3 = 25,352) & 86-bit extensive mass (> u64::MAX)
    let halo_cells: u64 = 66 * 66 * 66 - 64 * 64 * 64;
    assert_eq!(halo_cells, 25_352);
    let coarse_vol_m3: u128 = 1u128 << 38;
    let max_grams_per_vol: u128 = coarse_vol_m3 * 10_000_000u128; // 10,000 kg/m^3
    let total_continental_grams: u128 = max_grams_per_vol * (1u128 << 24); // 1024^2 * 16 strata
    assert!(total_continental_grams > u128::from(u64::MAX), "R7 extensive mass exceeds 64 bits");
    assert!(128 - total_continental_grams.leading_zeros() >= 86);

    // 4) R2 Replica sharing ceiling: ratio = M / (p + M*(1-p)) in Q16 fixed-point
    let replica_sharing_q16 = |replicas: u64, shared_ppm: u64| -> u64 {
        let p = u128::from(shared_ppm);
        let unshared = 1_000_000u128.saturating_sub(p);
        let denom = p + u128::from(replicas) * unshared;
        ((u128::from(replicas) * 1_000_000u128 * 65_536u128) / denom) as u64
    };
    // 16 replicas can NEVER reach 36x even at 100% sharing (exact ceiling = 16.0x)
    assert_eq!(replica_sharing_q16(16, 1_000_000), 16 * 65_536);
    assert!(replica_sharing_q16(16, 1_000_000) < 36 * 65_536);
    // At 90% sharing, 16 replicas yield 16 / (0.9 + 1.6) = 6.4x (floor(6.4 * 65536) = 419,430)
    assert_eq!(replica_sharing_q16(16, 900_000), 419_430);
    // Crossing 36x requires both M >= 36 and high sharing (e.g. M=64 at 99% -> 39.26x >= 36x)
    assert!(replica_sharing_q16(64, 990_000) >= 36 * 65_536);
    assert!(replica_sharing_q16(64, 950_000) < 36 * 65_536);
}

#[test]
fn r1_r4_r8_r9_measured_cold_warm_throughput_and_first_obstruction_detector() {
    // 1) Measure ACTUAL cold compile+instantiate vs warm tick execution on phase41_arc_booth.Wrela
    let mut w = worker();
    let path = root().join("cartridges/bench_v2/phase41_arc_booth.Wrela");
    let src = std::fs::read(&path).unwrap();

    let t_cold = Instant::now();
    let linked = w.link_file(&path, &src).unwrap();
    let abi = w.request(Operation::Inspect, &linked.artifact, "abi").unwrap();
    let wasm = w.request(Operation::Inspect, &linked.artifact, "wasm").unwrap();
    let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
    let host = WrelaHost::with_layout(manifest.layout().into()).unwrap();
    let mut vm = host
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest)
        .unwrap();
    let cold_us = t_cold.elapsed().as_micros();

    let warm_ticks = 256u32;
    let t_warm = Instant::now();
    for _ in 0..warm_ticks {
        vm.step_v2(u64::MAX).unwrap();
    }
    let warm_us = t_warm.elapsed().as_micros();
    eprintln!(
        "[R4 TIMING] phase41_arc_booth Wasmtime: cold_setup={} us, warm_{}_ticks={} us ({:.2} us/tick)",
        cold_us,
        warm_ticks,
        warm_us,
        (warm_us as f64) / (warm_ticks as f64)
    );
    assert!(warm_us > 0 || cold_us > 0);

    // 2) R9 First-Obstruction Detector on real Blackwell 1-hour (3600s) & 1-minute (60s) profiles:
    // (a) 10-lane packed 548 B SSM triple-buffer = 16,440 B > 16,384 B -> SramOverflow!
    let sram_fail = R9CandidateEnvelope {
        sram_bytes: 16_440,
        device_bytes_per_tick: 1_000,
        global_stall_count: 100,
        stall_us_each: 100,
        baseline_tick_us: 5,
        eligible_ppm: 999_900,
        wall_budget_secs: 3_600,
    };
    assert!(matches!(
        first_r9_obstruction(&sram_fail),
        Some(R9Obstruction::SramOverflow { required: 16_440, cap: 16_384 })
    ));

    // (b) Streaming 2 GiB/tick uncompacted interiors exceeds 91,152 B/tick (floor of 91,152.97) 1h Blackwell ceiling!
    let bw_fail = R9CandidateEnvelope {
        sram_bytes: 14_796, // 9-lane packed SSM fits!
        device_bytes_per_tick: 2u64 << 30,
        global_stall_count: 100,
        stall_us_each: 100,
        baseline_tick_us: 5,
        eligible_ppm: 999_900,
        wall_budget_secs: 3_600,
    };
    assert!(matches!(
        first_r9_obstruction(&bw_fail),
        Some(R9Obstruction::BandwidthOverflow { allowed_bytes_per_tick: 91_152, .. })
    ));

    // (b2) 1-minute (60s) Blackwell ceiling is 1,519 B/tick: 1,520 B/tick MUST trip BandwidthOverflow!
    let bw_fail_1m = R9CandidateEnvelope {
        sram_bytes: 14_796,
        device_bytes_per_tick: 1_520,
        global_stall_count: 1_000,
        stall_us_each: 50,
        baseline_tick_us: 5,
        eligible_ppm: 999_900,
        wall_budget_secs: 60,
    };
    assert!(matches!(
        first_r9_obstruction(&bw_fail_1m),
        Some(R9Obstruction::BandwidthOverflow { bytes_per_tick: 1_520, allowed_bytes_per_tick: 1_519 })
    ));

    // (c) 3,600,000 global stalls of 1 ms each consume the entire 1-hour budget!
    let stall_fail = R9CandidateEnvelope {
        sram_bytes: 14_796,
        device_bytes_per_tick: 10_000,
        global_stall_count: 3_600_000,
        stall_us_each: 1_000,
        baseline_tick_us: 5,
        eligible_ppm: 999_900,
        wall_budget_secs: 3_600,
    };
    assert!(matches!(
        first_r9_obstruction(&stall_fail),
        Some(R9Obstruction::SerialStallOverflow { stall_secs: 3_600, wall_budget_secs: 3_600 })
    ));

    // (d) 95% Amdahl eligibility on 5 us baseline leaves 4.38 h (15,768 s) > 3,600 s!
    let amdahl_fail = R9CandidateEnvelope {
        sram_bytes: 14_796,
        device_bytes_per_tick: 10_000,
        global_stall_count: 1_000,
        stall_us_each: 100,
        baseline_tick_us: 5,
        eligible_ppm: 950_000,
        wall_budget_secs: 3_600,
    };
    assert!(matches!(
        first_r9_obstruction(&amdahl_fail),
        Some(R9Obstruction::AmdahlCeiling { min_secs: 15_768, wall_budget_secs: 3_600 })
    ));

    // (e) Concrete compacted AC8 1-minute (60s) candidate (allowed_bw = 1,519 B/tick) passes all envelopes!
    let ac8_feasible = R9CandidateEnvelope {
        sram_bytes: 14_796,
        device_bytes_per_tick: 1_200,
        global_stall_count: 1_000,
        stall_us_each: 50,
        baseline_tick_us: 5,
        eligible_ppm: 999_900, // 0.01% serial -> 31 s < 60 s
        wall_budget_secs: 60,
    };
    assert_eq!(first_r9_obstruction(&ac8_feasible), None);
}
