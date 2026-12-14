//! Phase 7 end-to-end verification tests for the three reference micro-kernels
//! (`e8_snap_bench.Wrela`, `sparse_dot_bench.Wrela`, `sdf_march_bench.Wrela`),
//! explicit Lean per-target `--strict-prod` schedules, application DST +
//! `@reversible` rewind, anti-vacuity kernel sabotage checks, multi-core
//! scaling, and 256 KB–2 MB state cloning.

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

/// Build 16 diverse input vectors covering dense seeds, 90%-sparse, all-zero,
/// all-0xFF, alternating, and boundary patterns.
fn diverse_inputs() -> Vec<[u8; INPUT_SIZE]> {
    let mut vecs = Vec::with_capacity(16);
    // 0: all-zero
    vecs.push([0u8; INPUT_SIZE]);
    // 1: all-0xFF
    vecs.push([0xffu8; INPUT_SIZE]);
    // 2: alternating 0xAA / 0x55
    let mut alt = [0u8; INPUT_SIZE];
    for (i, b) in alt.iter_mut().enumerate() {
        *b = if i % 2 == 0 { 0xaa } else { 0x55 };
    }
    vecs.push(alt);
    // 3: 90%-sparse
    let mut sparse = [0u8; INPUT_SIZE];
    let mut dense = [0u8; INPUT_SIZE];
    fill_seed_input(&mut dense, 0x1111_2222, 0);
    for i in 0..64 {
        if i % 10 == 0 {
            let off = i * 4;
            sparse[off..off + 4].copy_from_slice(&dense[off..off + 4]);
            let off2 = 256 + i * 4;
            sparse[off2..off2 + 4].copy_from_slice(&dense[off2..off2 + 4]);
        }
    }
    vecs.push(sparse);
    // 4..16: 12 distinct seeded inputs across ticks
    for s in 0..12u64 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, 0xfeed_face_0000 + s * 7919, (s % 4) as u32);
        vecs.push(inp);
    }
    vecs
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
    let inputs = diverse_inputs();

    for (rel, kernel) in kernels {
        let path = root.join(rel);
        let dev = compile_via_oracle(&client, &path, &BuildOptions::internal_core_ir())
            .expect("Dev compile must succeed");

        let host = WrelaHost::new_default().unwrap();
        let dev_mod = host.compile(&dev.wasm_bytes).unwrap();
        let mut dev_inst = dev_mod.instantiate().unwrap();
        let mut dev_runs = Vec::with_capacity(inputs.len());
        for inp in &inputs {
            dev_inst.load_buffers(&[0u8; STATE_SIZE], inp).unwrap();
            let res = dev_inst.call_zero_args(kernel, 50_000_000).unwrap();
            dev_runs.push((res, dev_inst.output().to_vec()));
        }

        let mut target_wasms: Vec<(&str, Vec<u8>)> = Vec::new();
        for target in targets {
            let opts = BuildOptions {
                strict_prod: true,
                target: Some(target.to_string()),
                kernel: Some(kernel.to_string()),
                ..BuildOptions::internal_core_ir()
            };
            let prod = compile_via_oracle(&client, &path, &opts)
                .unwrap_or_else(|e| panic!("strict-prod schedule failed for {kernel}/{target}: {e}"));
            assert_eq!(prod.mode, "optimized", "{kernel}/{target} must not fall back");
            assert!(
                prod.wasm_bytes.len() <= dev.wasm_bytes.len(),
                "{kernel}/{target} prod wasm ({}) should not exceed dev ({})",
                prod.wasm_bytes.len(),
                dev.wasm_bytes.len()
            );

            let prod_mod = host.compile(&prod.wasm_bytes).unwrap();
            let mut prod_inst = prod_mod.instantiate().unwrap();
            for (idx, inp) in inputs.iter().enumerate() {
                let (dev_res, dev_out) = &dev_runs[idx];
                prod_inst.load_buffers(&[0u8; STATE_SIZE], inp).unwrap();
                let prod_res = prod_inst.call_zero_args(kernel, 50_000_000).unwrap();

                assert_eq!(
                    prod_res.return_val, dev_res.return_val,
                    "return value mismatch for {kernel}/{target} input #{idx}"
                );
                assert_eq!(
                    prod_res.state_hash, dev_res.state_hash,
                    "state_hash mismatch for {kernel}/{target} input #{idx}"
                );
                assert_eq!(
                    prod_inst.output(),
                    dev_out.as_slice(),
                    "output segment mismatch for {kernel}/{target} input #{idx}"
                );
                assert!(
                    prod_res.fuel_used < dev_res.fuel_used,
                    "{kernel}/{target} input #{idx} prod fuel ({}) must beat dev fuel ({})",
                    prod_res.fuel_used,
                    dev_res.fuel_used
                );
            }
            target_wasms.push((target, prod.wasm_bytes));
        }

        // Verify Apple M4 and Raspberry Pi 5 schedules genuinely produce distinct Wasm binaries
        assert_ne!(
            target_wasms[0].1, target_wasms[1].1,
            "{kernel}: apple-m4 and rpi5 explicit Lean schedules must emit distinct binaries"
        );
    }
}

#[test]
fn phase7_e8_snap_has_valid_2kb_e8_codebook_and_passes_strict_prod_dst() {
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
            ..BuildOptions::internal_core_ir()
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
    assert_eq!(
        nonzero_2kb, 2048,
        "all 2048 bytes of the baked 2 KB E8P codebook in table[0..2048] must be non-zero"
    );
    assert_eq!(nonzero_upper, 0, "upper table[2048..4096] should remain zero");

    // Mathematically verify ALL 256 codebook rows are valid scaled 2*E8 lattice points:
    // each byte b encodes coordinate c = (b as i32) - 8; rows 0..128 in D8 (all even),
    // rows 128..256 in D8+1 (all odd), and every row has sum(c_i) ≡ 0 (mod 4).
    for row in 0..256usize {
        let slice = &table[row * 8..row * 8 + 8];
        let expected_parity = if row < 128 { 0 } else { 1 };
        let mut sum = 0i32;
        for (j, &b) in slice.iter().enumerate() {
            let c = (b as i32) - 8;
            assert_eq!(
                c.rem_euclid(2),
                expected_parity,
                "E8 row {row} coord {j} (byte {b}, c={c}) violated coset parity {expected_parity}"
            );
            sum += c;
        }
        assert_eq!(
            sum.rem_euclid(4),
            0,
            "E8 row {row} failed sum ≡ 0 (mod 4): sum={sum}, bytes={slice:?}"
        );
    }

    let spray = run_test_spray(
        &built.wasm_bytes,
        &built.mode,
        &TestSprayOptions {
            seeds: 2048,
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
            ..BuildOptions::internal_core_ir()
        },
    )
    .unwrap();
    assert_eq!(built.mode, "optimized");

    // Verify 90%-sparse input (both operands sparse, matching real sparse activations/weights)
    // uses substantially less fuel than dense input while remaining bit-exact.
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
            let off2 = 256 + i * 4;
            sparse_inp[off2..off2 + 4].copy_from_slice(&dense_inp[off2..off2 + 4]);
        }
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
            seeds: 2048,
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
fn phase7_sdf_march_bounds_fn_exhaustive_morton_lut_and_reversible_rewind() {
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
            ..BuildOptions::internal_core_ir()
        },
    )
    .unwrap();
    assert_eq!(built.mode, "optimized");

    // Verify baked 2 KB Morton-indexed 3D coarse SDF brick LUT in table[0..2048]
    let host = WrelaHost::new_default().unwrap();
    let module = host.compile(&built.wasm_bytes).unwrap();
    let mut inst = module.instantiate().unwrap();
    let table = inst.table();
    let nonzero_2kb = table[..2048].iter().filter(|&&b| b != 0).count();
    let nonzero_upper = table[2048..4096].iter().filter(|&&b| b != 0).count();
    assert_eq!(nonzero_2kb, 2048, "all 2048 bytes of Morton brick LUT must be populated");
    assert_eq!(nonzero_upper, 0, "upper table[2048..4096] should remain zero");
    for code in 0..512usize {
        let base = code * 4;
        let dist = table[base];
        let gx = table[base + 1];
        let gy = table[base + 2];
        let gz = table[base + 3];
        assert!((1..=4).contains(&dist), "brick {code} coarse dist {dist} out of [1,4]");
        // Compact 3D Morton code (9 bits: 3 bits each for x, y, z)
        let ex = ((code & 1) | ((code >> 2) & 2) | ((code >> 4) & 4)) as u8 + 1;
        let ey = (((code >> 1) & 1) | ((code >> 3) & 2) | ((code >> 5) & 4)) as u8 + 1;
        let ez = (((code >> 2) & 1) | ((code >> 4) & 2) | ((code >> 6) & 4)) as u8 + 1;
        assert_eq!(
            (gx, gy, gz),
            (ex, ey, ez),
            "Morton brick {code} encoded wrong 3D coords"
        );
    }

    // Exhaustively test `@pure @bounds_fn fn sdf_step_bounds(dist: fix16) -> fix16`
    // across ALL 65,536 possible i16/fix16 inputs (-32768..=32767)!
    for d in -32768i32..=32767i32 {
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

    // Verify 2,048-seed DST + @reversible forward/inverse rewind on strict-prod binary
    let spray = run_test_spray(
        &built.wasm_bytes,
        &built.mode,
        &TestSprayOptions {
            seeds: 2048,
            ticks: 4,
            threads: 4,
            ..TestSprayOptions::default()
        },
    )
    .unwrap();
    assert!(spray.ok, "sdf_march DST failed: {:?}", spray.failures);
    assert_eq!(spray.eval_state_hash_mutations, 0);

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
fn phase7_anti_vacuity_sabotaged_kernels_fail_dst() {
    let root = repo_root();
    let client = oracle();
    let cases = [
        (
            "cartridges/bench/e8_snap_bench.Wrela",
            "@step fn e8_snap_step() -> i32 {",
            "@step fn test_e8_snap",
            "@step fn e8_snap_step() -> i32 {\n    let z: i32 = input[0] & table[0];\n    scratch[0] = z;\n    state[0] = z;\n    output[0] = 0;\n    return 0;\n}\n\n",
        ),
        (
            "cartridges/bench/sparse_dot_bench.Wrela",
            "@step fn sparse_dot_step() -> i32 {",
            "@step fn test_sparse_dot_equivalence",
            "@step fn sparse_dot_step() -> i32 {\n    let z: i32 = input[0];\n    state[0] = 0;\n    output[0] = z & 0;\n    return 0;\n}\n\n",
        ),
        (
            "cartridges/bench/sdf_march_bench.Wrela",
            "@step @morton fn sdf_march_step() -> i32 {",
            "@step @reversible fn test_sdf_reversible_march",
            "@step @morton fn sdf_march_step() -> i32 {\n    let z: i32 = input[0] & table[0];\n    state[0] = z;\n    output[0] = 0;\n    return 0;\n}\n\n",
        ),
    ];

    let tmp_dir = std::env::temp_dir().join(format!("wrela_p7_sabotage_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    for (idx, (rel, start_marker, end_marker, replacement)) in cases.iter().enumerate() {
        let orig = std::fs::read_to_string(root.join(rel)).unwrap();
        let s = orig.find(start_marker).expect("start marker");
        let e = orig.find(end_marker).expect("end marker");
        let sabotaged = format!("{}{}{}", &orig[..s], replacement, &orig[e..]);
        let sab_path = tmp_dir.join(format!("sabotaged_{idx}.Wrela"));
        std::fs::write(&sab_path, sabotaged).unwrap();

        let built = compile_via_oracle(&client, &sab_path, &BuildOptions::internal_core_ir())
            .unwrap_or_else(|err| panic!("sabotaged {rel} should still compile: {err}"));
        let spray = run_test_spray(
            &built.wasm_bytes,
            &built.mode,
            &TestSprayOptions {
                seeds: 32,
                ticks: 2,
                threads: 2,
                ..TestSprayOptions::default()
            },
        )
        .unwrap();
        assert!(
            !spray.ok && !spray.failures.is_empty(),
            "ANTI-VACUITY VIOLATION: sabotaged {rel} still passed DST!"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn phase7_live_tune_strict_prod_and_scaling_and_256kb_to_2mb_state_clones() {
    let root = repo_root();
    let client = oracle();
    let src = root.join("cartridges/bench/sparse_dot_bench.Wrela");

    // Live wrela-tune strict-prod check on sparse_dot_bench (genuine optimization, zero planted no-ops)
    let cfg = TuneConfig {
        target: CpuTarget::AppleM4,
        entry_fn: Some("sparse_dot_step".to_string()),
        hot_kernels: vec!["sparse_dot_step".to_string()],
        top_k: 4,
        bench_repeats: 5,
        strict_prod: true,
        ..TuneConfig::internal_core_ir()
    };
    let traces = TraceFileJson::default_dense_sparse(Some("sparse_dot_step".to_string()));
    let tuned = tune_source(&client, &src, &traces, &cfg).expect("live tune must succeed");
    assert!(tuned.bit_exact_verified);
    assert!(
        tuned.winner.fuel_speedup > 1.05,
        "expected genuine > 1.05x fuel speedup on sparse_dot_step, got {:.4}x",
        tuned.winner.fuel_speedup
    );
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
    if scaling.host_threads_available >= 4 {
        assert!(
            scaling.best_scaling_vs_1t > 1.5,
            "expected real multi-core scaling > 1.5x on {}-thread host, got {:.2}x",
            scaling.host_threads_available,
            scaling.best_scaling_vs_1t
        );
    }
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
