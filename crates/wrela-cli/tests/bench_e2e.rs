//! Phase 7 end-to-end verification tests for the three reference micro-kernels
//! (`e8_snap_bench.Wrela`, `sparse_dot_bench.Wrela`, `sdf_march_bench.Wrela`),
//! explicit Lean per-target `--strict-prod` schedules, application DST +
//! `@reversible` rewind, multi-core scaling, and 256 KB–2 MB state cloning.

use std::path::PathBuf;
use wrela_cli::{
    compile_via_oracle, fill_seed_input, run_scaling_bench, run_state_clone_sweep, run_test_replay,
    run_test_spray, BuildOptions, TestSprayOptions,
};
use wrela_host::{ReturnVal, WrelaHost, INPUT_SIZE, STATE_SIZE};
use wrela_tune::{tune_source, CpuTarget, OracleClient, TraceFileJson, TuneConfig};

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
fn phase7_all_three_microkernels_compile_strict_prod_from_lean_schedules() {
    let root = repo_root();
    let client = oracle();
    let kernels = [
        ("cartridges/bench/e8_snap_bench.Wrela", "e8_snap_step"),
        ("cartridges/bench/sparse_dot_bench.Wrela", "sparse_dot_step"),
        ("cartridges/bench/sdf_march_bench.Wrela", "sdf_march_step"),
    ];
    let targets = ["apple-m4", "rpi5", "generic-x86_64"];

    for (rel, kernel) in kernels {
        let path = root.join(rel);
        let dev = compile_via_oracle(&client, &path, &BuildOptions::default())
            .expect("Dev compile must succeed");

        let host = WrelaHost::new_default().unwrap();
        let dev_mod = host.compile(&dev.wasm_bytes).unwrap();
        let mut dev_inst = dev_mod.instantiate().unwrap();
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, 0xfeed_face, 0);
        dev_inst.load_buffers(&[0u8; STATE_SIZE], &inp).unwrap();
        let dev_res = dev_inst.call_zero_args(kernel, 50_000_000).unwrap();

        for target in targets {
            let opts = BuildOptions {
                strict_prod: true,
                target: Some(target.to_string()),
                kernel: Some(kernel.to_string()),
                ..BuildOptions::default()
            };
            let prod = compile_via_oracle(&client, &path, &opts)
                .unwrap_or_else(|e| panic!("strict-prod schedule failed for {kernel}/{target}: {e}"));
            assert_eq!(prod.mode, "optimized", "{kernel}/{target} must not fall back");
            assert!(
                prod.wasm_bytes.len() <= dev.wasm_bytes.len(),
                "{kernel}/{target} prod wasm should be compact"
            );

            let prod_mod = host.compile(&prod.wasm_bytes).unwrap();
            let mut prod_inst = prod_mod.instantiate().unwrap();
            prod_inst.load_buffers(&[0u8; STATE_SIZE], &inp).unwrap();
            let prod_res = prod_inst.call_zero_args(kernel, 50_000_000).unwrap();

            assert_eq!(
                prod_res.return_val, dev_res.return_val,
                "return value mismatch for {kernel}/{target}"
            );
            assert_eq!(
                prod_res.state_hash, dev_res.state_hash,
                "state_hash mismatch for {kernel}/{target}"
            );
            assert_eq!(
                prod_inst.output(),
                dev_inst.output(),
                "output segment mismatch for {kernel}/{target}"
            );
            assert!(
                prod_res.fuel_used < dev_res.fuel_used,
                "{kernel}/{target} prod fuel ({}) must beat dev fuel ({})",
                prod_res.fuel_used,
                dev_res.fuel_used
            );
        }
    }
}

#[test]
fn phase7_e8_snap_has_baked_2kb_lut_and_passes_strict_prod_dst() {
    let root = repo_root();
    let client = oracle();
    let src = root.join("cartridges/bench/e8_snap_bench.Wrela");
    let built = compile_via_oracle(
        &client,
        &src,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("e8_snap_step".to_string()),
            ..BuildOptions::default()
        },
    )
    .unwrap();
    assert_eq!(built.mode, "optimized");

    let host = WrelaHost::new_default().unwrap();
    let module = host.compile(&built.wasm_bytes).unwrap();
    let inst = module.instantiate().unwrap();
    let table = inst.table();
    let nonzero_2kb = table[..2048].iter().filter(|&&b| b != 0).count();
    let nonzero_upper = table[2048..4096].iter().filter(|&&b| b != 0).count();
    assert!(
        nonzero_2kb >= 1900,
        "expected baked 2 KB E8P table in table[0..2048], got only {nonzero_2kb} nonzero bytes"
    );
    assert_eq!(nonzero_upper, 0, "upper table[2048..4096] should remain zero");

    let spray = run_test_spray(
        &built.wasm_bytes,
        &built.mode,
        &TestSprayOptions {
            seeds: 256,
            ticks: 4,
            threads: 4,
            ..TestSprayOptions::default()
        },
    )
    .unwrap();
    assert!(spray.ok, "e8_snap DST failed: {:?}", spray.failures);
    assert_eq!(spray.eval_state_hash_mutations, 0);
}

#[test]
fn phase7_sparse_dot_skips_zeros_and_passes_strict_prod_dst() {
    let root = repo_root();
    let client = oracle();
    let src = root.join("cartridges/bench/sparse_dot_bench.Wrela");
    let built = compile_via_oracle(
        &client,
        &src,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("sparse_dot_step".to_string()),
            ..BuildOptions::default()
        },
    )
    .unwrap();
    assert_eq!(built.mode, "optimized");

    // Verify 90%-sparse input uses substantially less fuel than dense input
    let host = WrelaHost::new_default().unwrap();
    let module = host.compile(&built.wasm_bytes).unwrap();
    let mut dense_inst = module.instantiate().unwrap();
    let mut sparse_inst = module.instantiate().unwrap();

    let mut dense_inp = [0u8; INPUT_SIZE];
    fill_seed_input(&mut dense_inp, 0x1111_2222, 0);
    let mut sparse_inp = [0u8; INPUT_SIZE];
    for i in 0..64 {
        if i % 10 == 0 {
            let off = i * 4;
            sparse_inp[off..off + 4].copy_from_slice(&dense_inp[off..off + 4]);
        }
        let off2 = 256 + i * 4;
        sparse_inp[off2..off2 + 4].copy_from_slice(&dense_inp[off2..off2 + 4]);
    }
    dense_inst.load_buffers(&[0u8; STATE_SIZE], &dense_inp).unwrap();
    sparse_inst.load_buffers(&[0u8; STATE_SIZE], &sparse_inp).unwrap();
    let d_res = dense_inst.call_zero_args("sparse_dot_step", 50_000_000).unwrap();
    let s_res = sparse_inst.call_zero_args("sparse_dot_step", 50_000_000).unwrap();
    assert!(
        s_res.fuel_used * 2 < d_res.fuel_used,
        "90%-sparse fuel ({}) should be < 50% of dense fuel ({})",
        s_res.fuel_used,
        d_res.fuel_used
    );

    let spray = run_test_spray(
        &built.wasm_bytes,
        &built.mode,
        &TestSprayOptions {
            seeds: 256,
            ticks: 4,
            threads: 4,
            ..TestSprayOptions::default()
        },
    )
    .unwrap();
    assert!(spray.ok, "sparse_dot DST failed: {:?}", spray.failures);
    assert_eq!(spray.eval_state_hash_mutations, 0);
}

#[test]
fn phase7_sdf_march_bounds_fn_and_reversible_rewind_pass_strict_prod() {
    let root = repo_root();
    let client = oracle();
    let src = root.join("cartridges/bench/sdf_march_bench.Wrela");
    let built = compile_via_oracle(
        &client,
        &src,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("sdf_march_step".to_string()),
            ..BuildOptions::default()
        },
    )
    .unwrap();
    assert_eq!(built.mode, "optimized");

    // Exhaustively test `@pure @bounds_fn fn sdf_step_bounds(dist: fix16) -> fix16`
    let host = WrelaHost::new_default().unwrap();
    let module = host.compile(&built.wasm_bytes).unwrap();
    let mut inst = module.instantiate().unwrap();
    for d in [-32768i32, -256, -1, 0, 1, 256, 512, 1024, 1025, 20000, 32767] {
        let res = inst
            .call_args("sdf_step_bounds", &[ReturnVal::I32((d as u16) as u32)], 1_000_000)
            .unwrap();
        let got = match res.return_val {
            Some(ReturnVal::I32(v)) => (v as u16) as i16 as i32,
            other => panic!("unexpected return {other:?}"),
        };
        let expected = d.clamp(0, 1024);
        assert_eq!(got, expected, "sdf_step_bounds({d}) = {got}, expected {expected}");
    }

    // Verify @reversible forward + inverse rewind on strict-prod binary
    let replay = run_test_replay(
        &built.wasm_bytes,
        &built.mode,
        42,
        7,
        2,
        50_000_000,
        None,
    )
    .unwrap();
    assert!(replay.ok, "sdf replay/rewind failed: {replay:?}");
    let r0 = &replay.results[0];
    assert!(r0.snapshot_rewind_verified);
    assert_eq!(r0.reversible_rewind_verified, Some(true));
    assert_eq!(r0.eval_state_hash_mutations, 0);
}

#[test]
fn phase7_live_tune_strict_prod_and_scaling_and_256kb_to_2mb_state_clones() {
    let root = repo_root();
    let client = oracle();
    let src = root.join("cartridges/bench/sparse_dot_bench.Wrela");

    // Live wrela-tune strict-prod check on sparse_dot_bench
    let cfg = TuneConfig {
        target: CpuTarget::AppleM4,
        entry_fn: Some("sparse_dot_step".to_string()),
        hot_kernels: vec!["sparse_dot_step".to_string()],
        top_k: 4,
        bench_repeats: 5,
        strict_prod: true,
        ..TuneConfig::default()
    };
    let traces = TraceFileJson::default_dense_sparse(Some("sparse_dot_step".to_string()));
    let tuned = tune_source(&client, &src, &traces, &cfg).expect("live tune must succeed");
    assert!(tuned.bit_exact_verified);
    assert!(tuned.winner.fuel_speedup > 1.2);
    assert_eq!(tuned.candidates_rejected_by_bench, 0);

    // Multi-core scaling + 256 KB to 2 MB state buffer cloning sweep
    let scaling = run_scaling_bench(
        &tuned.winner_wasm,
        "optimized",
        Some("sparse_dot_step"),
        128,
        128,
        50_000_000,
    )
    .expect("scaling bench must succeed");
    assert!(scaling.ok);
    assert!(!scaling.multi_core_scaling.is_empty());
    assert_eq!(scaling.state_clone_sweep.len(), 4);
    let expected_sizes = [256 * 1024, 512 * 1024, 1024 * 1024, 2 * 1024 * 1024];
    for (pt, &sz) in scaling.state_clone_sweep.iter().zip(expected_sizes.iter()) {
        assert_eq!(pt.state_bytes, sz);
        assert!(pt.roundtrip_hash_verified);
        assert!(pt.clone_gb_per_sec > 0.1);
        assert!(pt.restore_gb_per_sec > 0.1);
    }

    // Direct standalone sweep sanity check
    let sweep = run_state_clone_sweep(64).unwrap();
    assert_eq!(sweep.len(), 4);
    assert!(sweep.iter().all(|p| p.roundtrip_hash_verified));
}
