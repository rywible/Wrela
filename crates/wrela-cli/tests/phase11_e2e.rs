//! Phase 11 end-to-end verification tests for Speculative `i8x16` Syndrome-Corrected
//! SIMD, Bitsliced 4x4 Transpose + CEGIS Hamming Parity, Hierarchical 2-Level
//! Sparsity Skip-Tree Dot Product, Re-Pair SLP DAG Compression, and ZDD Compressed
//! Weighted Evaluation (`phase11_synth_bench.Wrela`).

use std::path::PathBuf;
use wrela_cli::{
    compile_via_oracle, fill_seed_input, run_test_replay, run_test_spray, BuildOptions,
    TestSprayOptions,
};
use wrela_host::{WrelaHost, INPUT_SIZE, STATE_SIZE};
use wrela_tune::frontier_synth::{
    build_phase11_rom_bytes, repair_compress_slp, synthesize_min_bool_dag, SparsitySkipTree, Zdd,
};
use wrela_tune::OracleClient;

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

fn diverse_inputs() -> Vec<[u8; INPUT_SIZE]> {
    let mut vecs = Vec::with_capacity(16);
    vecs.push([0u8; INPUT_SIZE]);
    vecs.push([0xffu8; INPUT_SIZE]);
    // Explicitly include non-overflowing (fast-path) and overflowing (fallback) signed i8 lanes.
    let mut fast = [0u8; INPUT_SIZE];
    fast[16..20].copy_from_slice(&[10u8, 20, 30, 40]);
    fast[20..24].copy_from_slice(&[5u8, 15, 25, 35]);
    vecs.push(fast);
    let mut ovf = [0u8; INPUT_SIZE];
    ovf[16..20].copy_from_slice(&[100u8, 110, (-90i8) as u8, 120]);
    ovf[20..24].copy_from_slice(&[80u8, 70, (-80i8) as u8, 50]);
    vecs.push(ovf);
    for s in 0..12u64 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, 0x1111_beef_0000 + s * 65537, (s % 4) as u32);
        vecs.push(inp);
    }
    vecs
}

#[test]
fn phase11_strict_prod_schedules_bit_exact_and_speedup_with_distinct_targets() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase11_synth_bench.Wrela");
    let kernel = "phase11_synth_step";
    let inputs = diverse_inputs();

    let dev = compile_via_oracle(&client, &path, &BuildOptions::internal_core_ir())
        .expect("Dev compile must succeed");
    let host = WrelaHost::new_default().unwrap();
    let dev_mod = host.compile(&dev.wasm_bytes).unwrap();
    let mut dev_inst = dev_mod.instantiate().unwrap();

    // Verify the baked 128-byte ROM matches Rust frontier_synth generator byte-for-byte.
    let expected_rom = build_phase11_rom_bytes();
    assert_eq!(
        &dev_inst.table()[0..128],
        &expected_rom[..],
        "baked Phase 11 skip-tree + Re-Pair DAG + ZDD + parity LUT ROM mismatch"
    );

    let mut dev_runs = Vec::with_capacity(inputs.len());
    let mut dev_total_fuel = 0u64;
    for inp in &inputs {
        dev_inst.load_buffers(&[0u8; STATE_SIZE], inp).unwrap();
        let res = dev_inst.call_zero_args(kernel, 50_000_000).unwrap();
        dev_total_fuel += res.fuel_used;
        dev_runs.push((res.return_val, res.state_hash, dev_inst.output().to_vec()));
    }
    dev_inst.load_buffers(&[0u8; STATE_SIZE], &inputs[4]).unwrap();
    let _ = dev_inst.bench_zero_args(kernel, 50_000_000, 10).unwrap();
    let (dev_ns, _) = dev_inst.bench_zero_args(kernel, 50_000_000, 100).unwrap();

    let mut target_wasms: Vec<(&str, Vec<u8>)> = Vec::new();
    for target in ["apple-m4", "rpi5", "generic-x86_64"] {
        let prod = compile_via_oracle(
            &client,
            &path,
            &BuildOptions {
                strict_prod: true,
                target: Some(target.to_string()),
                kernel: Some(kernel.to_string()),
                ..BuildOptions::internal_core_ir()
            },
        )
        .unwrap_or_else(|e| panic!("strict-prod compile failed for {target}: {e}"));
        assert_eq!(prod.mode, "optimized");
        assert!(
            prod.wasm_bytes.len() < dev.wasm_bytes.len(),
            "prod wasm ({}) should be smaller than dev ({}) on {target}",
            prod.wasm_bytes.len(),
            dev.wasm_bytes.len()
        );

        let prod_mod = host.compile(&prod.wasm_bytes).unwrap();
        let mut prod_inst = prod_mod.instantiate().unwrap();
        let mut prod_total_fuel = 0u64;
        for (idx, inp) in inputs.iter().enumerate() {
            prod_inst.load_buffers(&[0u8; STATE_SIZE], inp).unwrap();
            let res = prod_inst.call_zero_args(kernel, 50_000_000).unwrap();
            prod_total_fuel += res.fuel_used;
            let (dev_ret, dev_hash, ref dev_out) = dev_runs[idx];
            assert_eq!(res.return_val, dev_ret, "return mismatch on {target} #{idx}");
            assert_eq!(res.state_hash, dev_hash, "state_hash mismatch on {target} #{idx}");
            assert_eq!(
                prod_inst.output(),
                dev_out.as_slice(),
                "output mismatch on {target} #{idx}"
            );
        }
        prod_inst.load_buffers(&[0u8; STATE_SIZE], &inputs[4]).unwrap();
        let _ = prod_inst.bench_zero_args(kernel, 50_000_000, 10).unwrap();
        let (prod_ns_raw, _) = prod_inst.bench_zero_args(kernel, 50_000_000, 100).unwrap();
        let fuel_speedup = dev_total_fuel as f64 / prod_total_fuel as f64;
        let wall_speedup = dev_ns as f64 / prod_ns_raw.max(1) as f64;
        assert!(
            fuel_speedup >= 6.0,
            "expected >=6.0x fuel speedup on {target}, got {fuel_speedup:.2}x"
        );
        #[cfg(not(debug_assertions))]
        assert!(
            wall_speedup >= 4.0,
            "expected >=4.0x release wall speedup on {target}, got {wall_speedup:.2}x"
        );
        let _ = wall_speedup;
        target_wasms.push((target, prod.wasm_bytes));
    }

    assert_ne!(
        target_wasms[0].1, target_wasms[1].1,
        "apple-m4 and rpi5 explicit Phase 11 schedules should emit distinct Wasm binaries"
    );
}

#[test]
fn phase11_end_to_end_speculative_fast_and_overflow_paths_plus_compressed_eval_in_wasm() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase11_synth_bench.Wrela");
    let prod = compile_via_oracle(
        &client,
        &path,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("phase11_synth_step".to_string()),
            ..BuildOptions::internal_core_ir()
        },
    )
    .expect("strict-prod compile must succeed");

    let host = WrelaHost::new_default().unwrap();
    let prod_mod = host.compile(&prod.wasm_bytes).unwrap();
    let mut inst = prod_mod.instantiate().unwrap();

    // Case 1: Speculative fast path (syn == 0):
    // a = [40, -20, 15, -10], b = [50, -30, 12, 20] -> exact signed sum = 90 - 50 + 27 + 10 = 77.
    let mut inp = [0u8; INPUT_SIZE];
    inp[16..20].copy_from_slice(&[40u8, (-20i8) as u8, 15, (-10i8) as u8]);
    inp[20..24].copy_from_slice(&[50u8, (-30i8) as u8, 12, 20]);
    // Re-Pair multiplier: (input[12] & 7) + 1 = 4 -> stream sum = 36 * 4 = 144.
    inp[12..16].copy_from_slice(&3i32.to_le_bytes());
    // Sparse dot input vector at input[80 + s*4]: set every entry to raw 18 -> (18 & 31) - 16 = +2.
    // Non-zero ROM weights are [3, -2, 5, 7, -4, 2], sum = 11 -> expected sparse dot = 11 * 2 = 22.
    for s in 0..32usize {
        inp[80 + s * 4..84 + s * 4].copy_from_slice(&18i32.to_le_bytes());
    }
    // ZDD feature weights at input[208 + v*4]: w0 = +5 (raw 13), w1 = -3 (raw 5), w2 = +4 (raw 12).
    // ZDD family {{0,2}, {0,1}, {2}} -> weighted sum = 2*w0 + w1 + 2*w2 = 10 - 3 + 8 = 15.
    inp[208..212].copy_from_slice(&13i32.to_le_bytes());
    inp[212..216].copy_from_slice(&5i32.to_le_bytes());
    inp[216..220].copy_from_slice(&12i32.to_le_bytes());

    inst.load_buffers(&[0u8; STATE_SIZE], &inp).unwrap();
    let res_fast = inst
        .call_zero_args("phase11_synth_step", 50_000_000)
        .unwrap();
    let out = inst.output();
    assert_eq!(i32::from_le_bytes(out[0..4].try_into().unwrap()), 77);
    assert_eq!(i32::from_le_bytes(out[4..8].try_into().unwrap()), 22);
    assert_eq!(i32::from_le_bytes(out[8..12].try_into().unwrap()), 144);
    assert_eq!(i32::from_le_bytes(out[12..16].try_into().unwrap()), 15);

    // Case 2: Speculative overflow fallback path (syn != 0):
    // a = [100, -100, 120, -90], b = [80, -80, 60, -70]
    // Exact signed i32 sum = 180 - 180 + 180 - 160 = 20 (whereas raw saturating i8 would give 127 - 128 + 127 - 128 = -2!).
    inp[16..20].copy_from_slice(&[100u8, (-100i8) as u8, 120, (-90i8) as u8]);
    inp[20..24].copy_from_slice(&[80u8, (-80i8) as u8, 60, (-70i8) as u8]);
    inst.load_buffers(&[0u8; STATE_SIZE], &inp).unwrap();
    let res_ovf = inst
        .call_zero_args("phase11_synth_step", 50_000_000)
        .unwrap();
    let out2 = inst.output();
    assert_eq!(
        i32::from_le_bytes(out2[0..4].try_into().unwrap()),
        20,
        "overflow fallback must compute exact unwrapped i32 sum (20), not saturated (-2)"
    );
    assert!(
        res_ovf.fuel_used > res_fast.fuel_used,
        "overflow fallback ({}) should consume more fuel than syndrome==0 fast path ({})",
        res_ovf.fuel_used,
        res_fast.fuel_used
    );
}

#[test]
fn phase11_dst_reversible_rewind_and_anti_vacuity_sabotage() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase11_synth_bench.Wrela");

    let built = compile_via_oracle(
        &client,
        &path,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("phase11_synth_step".to_string()),
            ..BuildOptions::internal_core_ir()
        },
    )
    .expect("strict-prod compile must succeed");
    assert_eq!(built.mode, "optimized");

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
    .expect("strict-prod DST must run");
    assert!(spray.ok, "2048-seed DST failed: {:?}", spray.failures);
    assert_eq!(spray.compile_mode, "optimized");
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
    .expect("strict-prod replay+rewind must succeed");
    assert!(replay.ok);
    let r = &replay.results[0];
    assert!(r.snapshot_rewind_verified);
    assert_eq!(r.reversible_rewind_verified, Some(true));
    assert_eq!(
        r.reversible_rewound_hash.as_deref(),
        Some(r.snapshot_hash_at_rewind.as_str())
    );

    // Cross-check Rust offline synthesizers match deployed Phase 11 artifacts.
    let parity_tt = 0b0110_1001_1001_0110u16;
    let parity_dag = synthesize_min_bool_dag(4, parity_tt, 3).expect("3-gate 4-bit parity");
    for mask in 0..16usize {
        let inp_bits = [
            (mask & 1) != 0,
            ((mask >> 1) & 1) != 0,
            ((mask >> 2) & 1) != 0,
            ((mask >> 3) & 1) != 0,
        ];
        assert_eq!(parity_dag.eval(&inp_bits)[0], (mask.count_ones() & 1) == 1);
    }

    let weights: [i64; 32] = [
        3, 0, -2, 0, 0, 5, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 7, 0, 0, -4, 0, 0, 2,
        0, 0, 0, 0, 0, 0, 0, 0,
    ];
    let skip = SparsitySkipTree::build(&weights, 8);
    assert_eq!(skip.root_mask, 0b0101);
    assert!(skip.check(&weights));

    let stream = vec![3, -1, 2, 5, 3, -1, 2, 5, 3, -1, 2, 5, 3, -1, 2, 5];
    let slp = repair_compress_slp(&stream).expect("Re-Pair SLP");
    assert!(slp.check_acyclic());
    assert_eq!(slp.eval_sum(), 36);

    let mut zdd = Zdd::new();
    let n2 = zdd.mk(2, 0, 1);
    let n1 = zdd.mk(1, n2, 1);
    let root_zdd = zdd.mk(0, n2, n1);
    assert_eq!(zdd.count(root_zdd), 3);
    assert_eq!(zdd.weighted_sum(root_zdd, &[5, -3, 4]), 15);

    // Anti-vacuity: sabotaging the speculative syndrome check (forcing fast path even on overflow)
    // must immediately fail DST!
    let src = std::fs::read_to_string(&path).unwrap();
    let sabotaged = src.replace("if ((o0 | o1) == 0)", "if ((o0 | o1) == (o0 | o1))");
    assert_ne!(src, sabotaged);
    let tmp = std::env::temp_dir().join("phase11_sabotaged_test.Wrela");
    std::fs::write(&tmp, &sabotaged).unwrap();
    let sab_built = compile_via_oracle(&client, &tmp, &BuildOptions::internal_core_ir())
        .expect("sabotaged kernel compiles in dev");
    let _ = std::fs::remove_file(&tmp);
    let sab_res = run_test_spray(
        &sab_built.wasm_bytes,
        &sab_built.mode,
        &TestSprayOptions {
            seeds: 64,
            ticks: 2,
            threads: 2,
            ..TestSprayOptions::default()
        },
    )
    .expect("sabotaged spray runs");
    assert!(
        !sab_res.ok && !sab_res.failures.is_empty(),
        "anti-vacuity failed: sabotaged speculative i8x16 syndrome check unexpectedly passed DST!"
    );
}
