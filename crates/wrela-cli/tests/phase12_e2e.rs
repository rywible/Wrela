//! Phase 12 end-to-end verification tests for Exact Symplectic Stormer-Verlet
//! Reversible Integrators, Verified O(Delta) Incremental Dirty-Cell Stencils,
//! Ramanujan C_8(1,2) Spectral-Gap Expanders, Black-White Pebble-Game
//! Rematerialization, and STOKE-Style Stochastic MCMC Proof-Carrying
//! Superoptimization (`phase12_superopt_bench.Wrela`).

use std::path::PathBuf;
use wrela_cli::{
    compile_via_oracle, fill_seed_input, run_test_replay, run_test_spray, BuildOptions,
    TestSprayOptions,
};
use wrela_host::{WrelaHost, INPUT_SIZE, STATE_SIZE};
use wrela_tune::superopt::{
    build_circulant_adj, build_phase12_rom_bytes, check_pebble_schedule, eval_dag_memo,
    exec_pebble_schedule, stoke_mcmc_superoptimize, synthesize_pebble_schedule,
    synthesize_ramanujan_ldlt_cert, PebbleDagOp, StokeConfig,
};
use wrela_tune::{CpuTarget, OracleClient};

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
    for s in 0..14u64 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, 0x1212_fade_0000 + s * 31337, (s % 4) as u32);
        vecs.push(inp);
    }
    vecs
}

#[test]
fn phase12_strict_prod_schedules_bit_exact_and_speedup_with_distinct_targets() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase12_superopt_bench.Wrela");
    let kernel = "phase12_superopt_step";
    let inputs = diverse_inputs();

    let dev = compile_via_oracle(&client, &path, &BuildOptions::internal_core_ir())
        .expect("Dev compile must succeed");
    let host = WrelaHost::new_default().unwrap();
    let dev_mod = host.compile(&dev.wasm_bytes).unwrap();
    let mut dev_inst = dev_mod.instantiate().unwrap();

    // Verify baked 128-byte ROM matches Rust generator byte-for-byte.
    let expected_rom = build_phase12_rom_bytes();
    assert_eq!(
        &dev_inst.table()[0..128],
        &expected_rom[..],
        "baked Phase 12 Ramanujan C_8(1,2) + symplectic LUT + Yoneda LUT ROM mismatch"
    );

    let mut dev_runs = Vec::with_capacity(inputs.len());
    let mut dev_total_fuel = 0u64;
    for inp in &inputs {
        dev_inst.load_buffers(&[0u8; STATE_SIZE], inp).unwrap();
        let res = dev_inst.call_zero_args(kernel, 50_000_000).unwrap();
        dev_total_fuel += res.fuel_used;
        dev_runs.push((res.return_val, res.state_hash, dev_inst.output().to_vec()));
    }
    dev_inst.load_buffers(&[0u8; STATE_SIZE], &inputs[3]).unwrap();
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
        prod_inst.load_buffers(&[0u8; STATE_SIZE], &inputs[3]).unwrap();
        let _ = prod_inst.bench_zero_args(kernel, 50_000_000, 10).unwrap();
        let (prod_ns_raw, _) = prod_inst.bench_zero_args(kernel, 50_000_000, 100).unwrap();
        let fuel_speedup = dev_total_fuel as f64 / prod_total_fuel as f64;
        let wall_speedup = dev_ns as f64 / prod_ns_raw.max(1) as f64;
        assert!(
            fuel_speedup >= 4.0,
            "expected >=4.0x fuel speedup on {target}, got {fuel_speedup:.2}x"
        );
        #[cfg(not(debug_assertions))]
        assert!(
            wall_speedup >= 2.0,
            "expected >=2.0x release wall speedup on {target}, got {wall_speedup:.2}x"
        );
        let _ = wall_speedup;
        target_wasms.push((target, prod.wasm_bytes));
    }

    assert_ne!(
        target_wasms[0].1, target_wasms[1].1,
        "apple-m4 and rpi5 explicit Phase 12 schedules should emit distinct Wasm binaries"
    );
}

#[test]
fn phase12_end_to_end_symplectic_stencil_ramanujan_and_stoke_mcmc_certification() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase12_superopt_bench.Wrela");
    let kernel = "phase12_superopt_step";

    // 1. Concrete end-to-end semantic verification of symplectic leapfrog,
    //    incremental dirty-cell stencil, and sparse Ramanujan C_8(1,2) mixing.
    let prod = compile_via_oracle(
        &client,
        &path,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some(kernel.to_string()),
            ..BuildOptions::internal_core_ir()
        },
    )
    .expect("strict-prod compile must succeed");

    let host = WrelaHost::new_default().unwrap();
    let prod_mod = host.compile(&prod.wasm_bytes).unwrap();
    let mut inst = prod_mod.instantiate().unwrap();

    let mut inp = [0u8; INPUT_SIZE];
    // Symplectic initial state (q=100, p=250), biases bq=3, bp=5.
    inp[16..20].copy_from_slice(&100i32.to_le_bytes());
    inp[20..24].copy_from_slice(&250i32.to_le_bytes());
    inp[24..28].copy_from_slice(&3i32.to_le_bytes());
    inp[28..32].copy_from_slice(&5i32.to_le_bytes());
    // Stencil grid cells input[32..96]: set every raw value to 18 -> (18 & 31) - 16 = +2.
    for i in 0..16usize {
        inp[32 + i * 4..36 + i * 4].copy_from_slice(&18i32.to_le_bytes());
    }
    // Mutate cell dk = (2 & 7) + 4 = 6 to value (26 & 31) - 16 = +10 (delta = +8 -> stencil sum changes by +4*8 = +32).
    inp[96..100].copy_from_slice(&2i32.to_le_bytes());
    inp[100..104].copy_from_slice(&26i32.to_le_bytes());
    // Ramanujan zero-mean vector v = [3, -2, 5, -1, -3, 2, -5, 1]:
    // set input[104 + i*4] and input[120 + i*4] to produce [3, -2, 5, -1].
    let pairs: [(i32, i32); 4] = [(10, 7), (4, 6), (12, 7), (5, 6)];
    for (i, (a, b)) in pairs.iter().enumerate() {
        inp[104 + i * 4..108 + i * 4].copy_from_slice(&a.to_le_bytes());
        inp[120 + i * 4..124 + i * 4].copy_from_slice(&b.to_le_bytes());
    }

    inst.load_buffers(&[0u8; STATE_SIZE], &inp).unwrap();
    let _ = inst.call_zero_args(kernel, 50_000_000).unwrap();
    let out = inst.output();
    let got_q = i32::from_le_bytes(out[0..4].try_into().unwrap());
    let got_p = i32::from_le_bytes(out[4..8].try_into().unwrap());
    let got_st_sum = i32::from_le_bytes(out[8..12].try_into().unwrap());
    let got_norm_av = i32::from_le_bytes(out[12..16].try_into().unwrap());
    let got_norm_v = i32::from_le_bytes(out[16..20].try_into().unwrap());

    // Independently compute expected 8-step symplectic leapfrog trajectory.
    let rom = build_phase12_rom_bytes();
    let mut eq = 100i32;
    let mut ep = 250i32;
    for _ in 0..8 {
        eq = (eq + (rom[32 + (ep as usize & 31)] as i32) + 3) & 65535;
        ep = (ep + (rom[32 + (eq as usize & 31)] as i32) + 5) & 65535;
        eq = (eq + (rom[32 + (ep as usize & 31)] as i32) + 3) & 65535;
    }
    assert_eq!(got_q, eq, "exact 8-step symplectic q mismatch");
    assert_eq!(got_p, ep, "exact 8-step symplectic p mismatch");

    // Expected incremental 16-cell 3-tap stencil sum:
    // baseline: 2 boundary cells = 3*2 = 6 each, 14 interior cells = 4*2 = 8 each -> 12 + 112 = 124;
    // mutating interior cell 6 by +8 adds 4*8 = +32 -> 156!
    assert_eq!(got_st_sum, 156, "exact incremental dirty-cell stencil sum mismatch");

    // Expected Ramanujan C_8(1,2) norms on v = [3, -2, 5, -1, -3, 2, -5, 1]:
    let v = [3i64, -2, 5, -1, -3, 2, -5, 1];
    let adj = build_circulant_adj(8, &[1, 2]);
    let exp_norm_v: i64 = v.iter().map(|x| x * x).sum();
    let exp_norm_av: i64 = adj
        .iter()
        .map(|row| {
            let s: i64 = row.iter().zip(v.iter()).map(|(a, x)| a * x).sum();
            s * s
        })
        .sum();
    assert_eq!(got_norm_v as i64, exp_norm_v);
    assert_eq!(got_norm_av as i64, exp_norm_av);
    assert!(
        exp_norm_av <= 4 * exp_norm_v,
        "Ramanujan spectral gap violated: {exp_norm_av} > 4 * {exp_norm_v}"
    );

    // 2. Live STOKE-style Stochastic MCMC Superoptimization -> Lean Proof Certification -> Wasmtime!
    let catalog = client.export_rules().expect("export-rules must succeed");
    let rvsdg = client
        .export_rvsdg_with_mode(&path, true)
        .expect("export-rvsdg must succeed");
    let stoke_cands = stoke_mcmc_superoptimize(
        &rvsdg,
        &catalog,
        &StokeConfig {
            target: CpuTarget::AppleM4,
            iterations: 256,
            seed: 0x570c_1212_abcd,
            max_candidates: 4,
            ..StokeConfig::default()
        },
    );
    assert!(
        !stoke_cands.is_empty(),
        "STOKE MCMC superoptimizer must propose certified candidates"
    );
    let dev = compile_via_oracle(&client, &path, &BuildOptions::internal_core_ir()).unwrap();
    let dev_mod = host.compile(&dev.wasm_bytes).unwrap();
    let mut dev_inst = dev_mod.instantiate().unwrap();
    dev_inst.load_buffers(&[0u8; STATE_SIZE], &inp).unwrap();
    let dev_res = dev_inst.call_zero_args(kernel, 50_000_000).unwrap();

    // Certify the top STOKE MCMC trace via Lean CompileProd (strictProd = true)!
    let best_stoke = &stoke_cands[0];
    let mut worker = client.spawn_worker().expect("oracle worker must spawn");
    let src_bytes = std::fs::read(&path).unwrap();
    let stoke_cert = worker
        .compile_prod_with_mode(
            &src_bytes,
            Some(&best_stoke.trace),
            true,
            &[kernel.to_string()],
            true,
        )
        .unwrap_or_else(|e| panic!("Lean rejected STOKE MCMC trace '{}': {e}", best_stoke.trace));
    assert_eq!(stoke_cert.mode, "optimized");
    let stoke_mod = host.compile(&stoke_cert.wasm_bytes).unwrap();
    let mut stoke_inst = stoke_mod.instantiate().unwrap();
    stoke_inst.load_buffers(&[0u8; STATE_SIZE], &inp).unwrap();
    let stoke_res = stoke_inst.call_zero_args(kernel, 50_000_000).unwrap();
    assert_eq!(stoke_res.return_val, dev_res.return_val);
    assert_eq!(stoke_res.state_hash, dev_res.state_hash);
    assert_eq!(stoke_inst.output(), dev_inst.output());
    let stoke_speedup = dev_res.fuel_used as f64 / stoke_res.fuel_used as f64;
    assert!(
        stoke_speedup >= 4.0,
        "expected >=4.0x STOKE MCMC Lean-certified fuel speedup, got {stoke_speedup:.2}x (trace={})",
        best_stoke.trace
    );
}

#[test]
fn phase12_dst_symplectic_reversible_rewind_and_anti_vacuity_sabotage() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase12_superopt_bench.Wrela");

    let built = compile_via_oracle(
        &client,
        &path,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("phase12_superopt_step".to_string()),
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
    .expect("strict-prod symplectic replay+rewind must succeed");
    assert!(replay.ok);
    let r = &replay.results[0];
    assert!(r.snapshot_rewind_verified);
    assert_eq!(r.reversible_rewind_verified, Some(true));
    assert_eq!(
        r.reversible_rewound_hash.as_deref(),
        Some(r.snapshot_hash_at_rewind.as_str())
    );

    // Cross-check Rust offline solvers (Ramanujan LDL^T + Pebble-Game rematerialization).
    let adj = build_circulant_adj(8, &[1, 2]);
    let rcert = synthesize_ramanujan_ldlt_cert(&adj, 4, 4).expect("C_8(1,2) cert");
    assert!(rcert.check());
    assert!(synthesize_ramanujan_ldlt_cert(&adj, 4, 3).is_none());

    let dag_remat = vec![
        PebbleDagOp::Input(0),
        PebbleDagOp::Input(1),
        PebbleDagOp::Input(2),
        PebbleDagOp::Add(0, 1),
        PebbleDagOp::Add(1, 2),
        PebbleDagOp::Mul(3, 4),
        PebbleDagOp::Add(5, 0),
        PebbleDagOp::Mul(6, 2),
    ];
    let sched = synthesize_pebble_schedule(&dag_remat, 3, 7, 65536).expect("R=3 remat");
    assert!(check_pebble_schedule(&dag_remat, &sched, 3, 7));
    assert_eq!(
        exec_pebble_schedule(&dag_remat, &[4, -2, 3], &sched, 3, 7),
        eval_dag_memo(&dag_remat, &[4, -2, 3])[7]
    );

    // Anti-vacuity: sabotaging the incremental dirty-cell stencil range (omitting neighbor dk - 1)
    // MUST immediately fail DST!
    let src = std::fs::read_to_string(&path).unwrap();
    let sabotaged = src.replace("i = dk - 1;", "i = dk;");
    assert_ne!(src, sabotaged);
    let tmp = std::env::temp_dir().join(format!(
        "phase12_sabotaged_test_{}.Wrela",
        std::process::id()
    ));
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
        "anti-vacuity failed: sabotaged dirty-cell stencil unexpectedly passed DST!"
    );
}
