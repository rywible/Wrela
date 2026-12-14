//! Phase 14 end-to-end verification tests:
//! 1. `wrela tune --strict-prod` on `phase14_speculative_bench.Wrela`:
//!    verifies CEGIS speculative candidate extraction (`speculative_fast_path`),
//!    Lean kernel certification (`mode == "optimized"`), `>= 2.5x` wall-clock and
//!    fuel speedup on typical inputs, and bit-exact parity.
//! 2. 100,000-seed `--strict-prod` DST (`test_phase14_speculative_dst`) plus
//!    512 explicit adversarial overflow bursts (`INT_MIN`, `INT_MAX`, `-1`,
//!    `32768`, `65536`, `i8x16` overflow patterns) asserting 100% bit-exact
//!    `stateHash`, `output`, and return-value parity between `compileDev` and
//!    `compileProd (--strict-prod)`.
//! 3. End-to-end STOKE MCMC speculative search + Lean oracle certification of
//!    synthesized `speculative_fast_path` traces.

use std::path::PathBuf;
use std::time::Instant;
use wrela_cli::{
    compile_via_oracle, fill_seed_input, run_test_spray, BuildOptions, TestSprayOptions,
};
use wrela_host::{HostConfig, WrelaHost, INPUT_SIZE, STATE_SIZE};
use wrela_tune::{
    speculative::{
        build_common_trace, synthesize_certified_syndrome, verify_spec_triple, SloppyFastCandidate,
        SpecKernelKind, SpecSyndrome,
    },
    superopt::{stoke_mcmc_superoptimize, StokeConfig},
    tune_source, CpuTarget, OracleClient, TraceFileJson, TuneConfig,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn oracle() -> OracleClient {
    OracleClient::discover(None).expect("wrela-oracle binary should be built")
}

#[test]
fn phase14_speculative_tune_and_strict_prod_speedup() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase14_speculative_bench.Wrela");
    let trace_file = TraceFileJson::default_dense_sparse(Some("spec_rns_step".to_string()));
    let cfg = TuneConfig {
        target: CpuTarget::AppleM4,
        entry_fn: Some("spec_rns_step".to_string()),
        top_k: 12,
        bench_repeats: 3,
        strict_prod: true,
        hot_kernels: vec!["spec_rns_step".to_string()],
        ..TuneConfig::internal_core_ir()
    };
    let report = tune_source(&client, &path, &trace_file, &cfg).expect("tune_source must succeed");
    assert!(report.bit_exact_verified, "winner must be bit-exact verified");
    assert_eq!(report.winner.stage_tag, "speculative_cegis");
    assert!(
        report.winner.trace.contains("speculative_fast_path"),
        "winning trace must use certified Tier2Rule.speculativeFastPath"
    );
    assert!(
        report.winner.fuel_speedup >= 10.0,
        "expected >= 10x fuel speedup, got {:.2}x",
        report.winner.fuel_speedup
    );
    assert!(
        report.winner.wall_speedup >= 2.5,
        "expected >= 2.5x wall-clock speedup, got {:.2}x",
        report.winner.wall_speedup
    );
}

#[test]
fn phase14_100k_seed_dst_and_adversarial_overflow_parity() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase14_speculative_bench.Wrela");

    let dev = compile_via_oracle(&client, &path, &BuildOptions::internal_core_ir()).unwrap();
    let prod = compile_via_oracle(
        &client,
        &path,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("spec_rns_step".to_string()),
            internal_core_ir: true,
                ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(prod.mode, "optimized");

    // 1. Run 100,000-seed `--strict-prod` DST across 8 threads (200,000 ticks).
    let spray = run_test_spray(
        &prod.wasm_bytes,
        &prod.mode,
        &TestSprayOptions {
            seeds: 100_000,
            seed_start: 1,
            ticks: 2,
            threads: 8,
            filter_fn: Some("test_phase14_speculative_dst".to_string()),
            ..TestSprayOptions::default()
        },
    )
    .expect("100k-seed strict-prod DST must succeed");
    assert!(spray.ok, "100k-seed DST reported failures: {:?}", spray.failures);
    assert_eq!(spray.compile_mode, "optimized");
    assert_eq!(spray.total_runs, 100_000);
    assert!(spray.failures.is_empty());

    // 2. Differential parity against `compileDev` on 512 explicit adversarial
    //    INT_MIN / INT_MAX / -1 / 32768 / i8x16 overflow bursts + typical ticks!

    let host = WrelaHost::new(HostConfig {
        max_instances: 4,
        ..HostConfig::default()
    })
    .unwrap();
    let dev_mod = host.compile(&dev.wasm_bytes).unwrap();
    let prod_mod = host.compile(&prod.wasm_bytes).unwrap();
    let mut dev_inst = dev_mod.instantiate().unwrap();
    let mut prod_inst = prod_mod.instantiate().unwrap();

    let adversarial_words: [i32; 16] = [
        i32::MIN,
        i32::MIN + 1,
        i32::MAX,
        i32::MAX - 1,
        -1,
        -251,
        -255,
        -32768,
        -65536,
        0,
        1,
        251,
        32767,
        32768,
        65535,
        0x7070_7070,
    ];

    for case in 0..512u64 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, 0x1414_dead_beef + case * 1013, 0);
        if case < 256 {
            // Force raw adversarial overflow burst (`(input[60] & 255) == 255`)!
            inp[60..64].copy_from_slice(&255i32.to_le_bytes());
            for slot in 0..12usize {
                let w = adversarial_words[((case as usize) + slot) % adversarial_words.len()];
                inp[slot * 4..slot * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            // Also force packed i8x16 positive/negative saturation bursts in input[0..16]
            if case % 2 == 0 {
                for b in &mut inp[0..16] {
                    *b = 0x70;
                }
            } else {
                for b in &mut inp[0..16] {
                    *b = 0x80;
                }
            }
        } else {
            // Typical fast-path case (`(input[60] & 255) == 0`)
            inp[60..64].copy_from_slice(&0i32.to_le_bytes());
        }

        dev_inst.input_mut().copy_from_slice(&inp);
        prod_inst.input_mut().copy_from_slice(&inp);

        let r_dev = dev_inst.call_zero_args("spec_rns_step", 2_000_000).unwrap();
        let r_prod = prod_inst.call_zero_args("spec_rns_step", 2_000_000).unwrap();
        assert_eq!(
            r_dev.return_val, r_prod.return_val,
            "return value mismatch on case {case}"
        );
        assert_eq!(
            r_dev.state_hash, r_prod.state_hash,
            "stateHash mismatch on case {case}"
        );
        assert_eq!(
            dev_inst.output(),
            prod_inst.output(),
            "output mismatch on case {case}"
        );
    }

    // 3. Measure isolated typical-input wall-clock & fuel speedup >= 2.5x!
    //    Warm up both Dev and Prod and interleave timing batches to avoid cache-order bias.
    let mut typical_inp = [0u8; INPUT_SIZE];
    fill_seed_input(&mut typical_inp, 0x1414_0000_1234, 0);
    typical_inp[60..64].copy_from_slice(&0i32.to_le_bytes());

    // Warmup both
    dev_inst.load_buffers(&[0u8; STATE_SIZE], &typical_inp).unwrap();
    prod_inst.load_buffers(&[0u8; STATE_SIZE], &typical_inp).unwrap();
    for _ in 0..20 {
        let _ = dev_inst.call_zero_args("spec_rns_step", 2_000_000).unwrap();
        let _ = prod_inst.call_zero_args("spec_rns_step", 2_000_000).unwrap();
    }

    dev_inst.load_buffers(&[0u8; STATE_SIZE], &typical_inp).unwrap();
    prod_inst.load_buffers(&[0u8; STATE_SIZE], &typical_inp).unwrap();
    let batches = 8usize;
    let per_batch = 50usize;
    let mut dev_fuel = 0u64;
    let mut prod_fuel = 0u64;
    let mut dev_ns = 0u128;
    let mut prod_ns = 0u128;
    let mut dev_last_hash = 0u64;
    let mut prod_last_hash = 0u64;
    for b in 0..batches {
        if b % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..per_batch {
                let r = prod_inst.call_zero_args("spec_rns_step", 2_000_000).unwrap();
                prod_fuel += r.fuel_used;
                prod_last_hash = r.state_hash;
            }
            prod_ns += t0.elapsed().as_nanos();
            let t1 = Instant::now();
            for _ in 0..per_batch {
                let r = dev_inst.call_zero_args("spec_rns_step", 2_000_000).unwrap();
                dev_fuel += r.fuel_used;
                dev_last_hash = r.state_hash;
            }
            dev_ns += t1.elapsed().as_nanos();
        } else {
            let t1 = Instant::now();
            for _ in 0..per_batch {
                let r = dev_inst.call_zero_args("spec_rns_step", 2_000_000).unwrap();
                dev_fuel += r.fuel_used;
                dev_last_hash = r.state_hash;
            }
            dev_ns += t1.elapsed().as_nanos();
            let t0 = Instant::now();
            for _ in 0..per_batch {
                let r = prod_inst.call_zero_args("spec_rns_step", 2_000_000).unwrap();
                prod_fuel += r.fuel_used;
                prod_last_hash = r.state_hash;
            }
            prod_ns += t0.elapsed().as_nanos();
        }
    }

    assert_eq!(dev_last_hash, prod_last_hash);
    let fuel_speedup = (dev_fuel as f64) / (prod_fuel as f64);
    let wall_speedup = (dev_ns.max(1) as f64) / (prod_ns.max(1) as f64);
    assert!(
        fuel_speedup >= 10.0,
        "typical-path fuel speedup {fuel_speedup:.2}x < 10.0x"
    );
    assert!(
        wall_speedup >= 2.5,
        "typical-path wall-clock speedup {wall_speedup:.2}x < 2.5x"
    );
}

#[test]
fn phase14_stoke_speculative_mcmc_certifies_in_lean() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase14_speculative_bench.Wrela");
    let source = std::fs::read(&path).unwrap();
    let catalog = client.export_rules().unwrap();
    assert!(catalog.has_tier2("speculative_fast_path"));

    let rvsdg = client.export_rvsdg_with_mode(&path, true).unwrap();
    let cands = stoke_mcmc_superoptimize(
        &rvsdg,
        &catalog,
        &StokeConfig {
            target: CpuTarget::AppleM4,
            iterations: 96,
            max_candidates: 4,
            ..StokeConfig::default()
        },
    );
    assert!(!cands.is_empty(), "STOKE MCMC must produce candidates");
    let spec_cand = cands
        .iter()
        .find(|c| c.trace.contains("speculative_fast_path"))
        .expect("STOKE MCMC must propose speculative_fast_path steps");

    let mut worker = client.spawn_worker().unwrap();
    let out = worker
        .compile_prod_with_mode(
            &source,
            Some(&spec_cand.trace),
            true,
            &["spec_rns_step".to_string()],
            true,
        )
        .expect("Lean CompileProd must certify STOKE speculative trace");
    assert_eq!(out.mode, "optimized");

    // Verify CEGIS accepts sloppy i8x16 SWAR and rejects leaky syndrome
    let trace_i8 = build_common_trace(SpecKernelKind::SatAddI8x16, 256);
    let res = synthesize_certified_syndrome(
        SpecKernelKind::SatAddI8x16,
        SloppyFastCandidate::SwarI8x16WrapAdd,
        &trace_i8,
        &[],
    );
    assert!(res.certified);
    assert!(verify_spec_triple(
        SpecKernelKind::SatAddI8x16,
        SloppyFastCandidate::SwarI8x16WrapAdd,
        SpecSyndrome::SwarI8x16SignChange {
            mask128: 0x4040_4040_4040_4040_4040_4040_4040_4000,
        },
    )
    .is_err());
}
