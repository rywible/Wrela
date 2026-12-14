//! Phase 8 end-to-end verification tests for 2-adic algebra, Granlund–Montgomery
//! magic division elimination (`magic_div_const`), demanded-bits mask folding
//! (`and_mask_fold`), Boyar–Peralta F2 linear SLPs, FWHT/M4R Gray tables, and
//! RNS (251, 253, 255) Garner CRT (`phase8_algebra_bench.Wrela`).

use std::path::PathBuf;
use wrela_cli::{
    compile_via_oracle, fill_seed_input, run_test_replay, run_test_spray, BuildOptions,
    TestSprayOptions,
};
use wrela_host::{WrelaHost, INPUT_SIZE, STATE_SIZE};
use wrela_tune::frontier_alg::{
    build_m4r_gray_table, check_rivest_poly, eval_poly_mod2w, fwht_butterfly_i64,
    hensel_lift_odd_inv, minimize_f2_slp_boyar_peralta, minimize_f2_slp_paar, rivest_inv_mod2w,
    synth_magic_div_general, synth_magic_div_i32, synth_rns_basis_3,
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
    let mut alt = [0u8; INPUT_SIZE];
    for (i, b) in alt.iter_mut().enumerate() {
        *b = if i % 2 == 0 { 0xaa } else { 0x55 };
    }
    vecs.push(alt);
    let mut max14 = [0u8; INPUT_SIZE];
    for i in 0..32 {
        max14[i * 4..i * 4 + 4].copy_from_slice(&16383i32.to_le_bytes());
    }
    vecs.push(max14);
    for s in 0..12u64 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, 0x8008_cafe_0000 + s * 7919, (s % 4) as u32);
        vecs.push(inp);
    }
    vecs
}

#[test]
fn phase8_strict_prod_schedules_bit_exact_and_massive_speedup() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase8_algebra_bench.Wrela");
    let kernel = "phase8_algebra_step";
    let inputs = diverse_inputs();

    let dev = compile_via_oracle(&client, &path, &BuildOptions::internal_core_ir())
        .expect("Dev compile must succeed");
    let host = WrelaHost::new_default().unwrap();
    let dev_mod = host.compile(&dev.wasm_bytes).unwrap();
    let mut dev_inst = dev_mod.instantiate().unwrap();

    let mut dev_runs = Vec::with_capacity(inputs.len());
    let mut dev_total_fuel = 0u64;
    for inp in &inputs {
        dev_inst.load_buffers(&[0u8; STATE_SIZE], inp).unwrap();
        let res = dev_inst.call_zero_args(kernel, 50_000_000).unwrap();
        dev_total_fuel += res.fuel_used;
        dev_runs.push((res.return_val, res.state_hash, dev_inst.output().to_vec()));
    }
    // Warm up and time pure Wasmtime execution via bench_zero_args
    dev_inst.load_buffers(&[0u8; STATE_SIZE], &inputs[4]).unwrap();
    let _ = dev_inst.bench_zero_args(kernel, 50_000_000, 10).unwrap();
    let (dev_ns, _) = dev_inst.bench_zero_args(kernel, 50_000_000, 100).unwrap();

    for target in ["apple-m4", "rpi5", "generic-x86_64"] {
        let prod_opts = BuildOptions {
            strict_prod: true,
            target: Some(target.to_string()),
            kernel: Some(kernel.to_string()),
            ..BuildOptions::internal_core_ir()
        };
        let prod = compile_via_oracle(&client, &path, &prod_opts)
            .unwrap_or_else(|e| panic!("strict-prod compile failed for {target}: {e}"));
        assert_eq!(prod.mode, "optimized");
        assert!(
            prod.wasm_bytes.len() < dev.wasm_bytes.len(),
            "prod wasm ({}) should be smaller than dev wasm ({}) on {target}",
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
            assert_eq!(
                res.return_val, dev_ret,
                "return mismatch on {target} input {idx}"
            );
            assert_eq!(
                res.state_hash, dev_hash,
                "state_hash mismatch on {target} input {idx}"
            );
            assert_eq!(
                prod_inst.output(),
                dev_out.as_slice(),
                "output mismatch on {target} input {idx}"
            );
        }
        prod_inst.load_buffers(&[0u8; STATE_SIZE], &inputs[4]).unwrap();
        let _ = prod_inst.bench_zero_args(kernel, 50_000_000, 10).unwrap();
        let (prod_ns_raw, _) = prod_inst.bench_zero_args(kernel, 50_000_000, 100).unwrap();
        let prod_ns = prod_ns_raw.max(1);
        let fuel_speedup = dev_total_fuel as f64 / prod_total_fuel as f64;
        let wall_speedup = dev_ns as f64 / prod_ns as f64;
        assert!(
            fuel_speedup >= 18.0,
            "expected >=18x fuel speedup from magic_div_const on {target}, got {fuel_speedup:.2}x"
        );
        #[cfg(not(debug_assertions))]
        assert!(
            wall_speedup >= 10.0,
            "expected >=10x release wall speedup from magic_div_const on {target}, got {wall_speedup:.2}x"
        );
        assert!(
            wall_speedup >= 2.0,
            "expected >=2x wall speedup from magic_div_const on {target}, got {wall_speedup:.2}x"
        );
    }
}

#[test]
fn phase8_dst_reversible_rewind_and_anti_vacuity_sabotage() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase8_algebra_bench.Wrela");

    let built = compile_via_oracle(
        &client,
        &path,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("phase8_algebra_step".to_string()),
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
    .expect("strict-prod DST must succeed");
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
    assert_eq!(replay.results.len(), 1);
    let r = &replay.results[0];
    assert!(r.snapshot_rewind_verified);
    assert_eq!(r.reversible_rewind_verified, Some(true));
    assert_eq!(
        r.reversible_rewound_hash.as_deref(),
        Some(r.snapshot_hash_at_rewind.as_str())
    );

    // Anti-vacuity: sabotaging `phase8_algebra_step` (breaking Garner CRT constant 63503 -> 63502)
    // MUST fail `test_phase8_algebra` in DST!
    let src = std::fs::read_to_string(&path).unwrap();
    let sabotaged = src.replace("return x12 + (63503 * t2);", "return x12 + (63502 * t2);");
    assert_ne!(src, sabotaged);
    let tmp = std::env::temp_dir().join("phase8_sabotaged_test.Wrela");
    std::fs::write(&tmp, &sabotaged).unwrap();
    let sab_built = compile_via_oracle(&client, &tmp, &BuildOptions::internal_core_ir())
        .expect("sabotaged kernel should still compile in dev mode");
    let _ = std::fs::remove_file(&tmp);
    let sab_res = run_test_spray(
        &sab_built.wasm_bytes,
        &sab_built.mode,
        &TestSprayOptions {
            seeds: 16,
            ticks: 2,
            threads: 2,
            ..TestSprayOptions::default()
        },
    )
    .expect("sabotaged spray should execute and report failure");
    assert!(
        !sab_res.ok && !sab_res.failures.is_empty(),
        "anti-vacuity check failed: sabotaged kernel unexpectedly passed DST!"
    );
}

#[test]
fn phase8_rust_offline_frontier_solvers_produce_valid_certificates() {
    // 1. Magic division certificates for all benchmark divisors
    for d in [3u64, 5, 7, 10, 13, 251, 253, 255] {
        let (m, s) = synth_magic_div_i32(16383, d).expect("magic div must synthesize");
        let cert = synth_magic_div_general(d, 16384).expect("general magic div");
        assert!(cert.check());
        for x in 0..=16383u64 {
            assert_eq!((x * m) >> s, x / d, "magic_div mismatch for x={x}, d={d}");
        }
    }
    // 2. 2-adic Hensel odd inverse
    for a in [3u64, 5, 7, 251, 253, 255, 0x9e37_79b9] {
        let cert = hensel_lift_odd_inv(a, 32).expect("odd inverse must exist");
        assert!(cert.check());
    }
    // 3. Rivest permutation polynomial mod 2^12
    let coeffs = [1u64, 3, 2];
    assert!(check_rivest_poly(&coeffs));
    for x in 0..4096u64 {
        let y = eval_poly_mod2w(&coeffs, 12, x);
        let x2 = rivest_inv_mod2w(&coeffs, 12, y).expect("bijection inverse must exist");
        assert_eq!(x2, x);
    }
    // 4. Boyar-Peralta and Paar F2 SLP minimization on Hamming [8,4,4] parity matrix
    let hamming_parity: Vec<u64> = vec![0b0111, 0b1011, 0b1101, 0b1110];
    let bp = minimize_f2_slp_boyar_peralta(4, &hamming_parity);
    let paar = minimize_f2_slp_paar(4, &hamming_parity);
    assert!(bp.check_basis_against_rows(&hamming_parity));
    assert!(paar.check_basis_against_rows(&hamming_parity));
    assert!(bp.gates.len() <= 6, "expected <=6 XOR gates, got {}", bp.gates.len());

    // 5. FWHT involutivity
    let v = vec![3i64, -7, 11, 5, -2, 19, 0, -4];
    let h = fwht_butterfly_i64(&v);
    let h2 = fwht_butterfly_i64(&h);
    for (orig, round) in v.iter().zip(h2.iter()) {
        assert_eq!(*round, orig * 8);
    }

    // 6. Method of Four Russians Gray table
    let basis = [0x1234u64, 0x5678, 0x9abc, 0xdef0];
    let table = build_m4r_gray_table(&basis);
    assert_eq!(table.len(), 16);
    for mask in 0..16usize {
        let mut expected = 0u64;
        for (i, &b) in basis.iter().enumerate() {
            if (mask >> i) & 1 == 1 {
                expected ^= b;
            }
        }
        assert_eq!(table[mask], expected);
    }

    // 7. RNS (251, 253, 255) Garner CRT
    let rns = synth_rns_basis_3(251, 253, 255).expect("coprime RNS basis");
    assert!(rns.check());
    assert_eq!(rns.inv12, 126);
    assert_eq!(rns.inv12_3, 32);
    for x in [0u64, 1, 250, 251, 63502, 63503, 524256, 16_193_264] {
        let r = rns.encode(x);
        assert_eq!(rns.decode_garner(r), x);
    }
}
