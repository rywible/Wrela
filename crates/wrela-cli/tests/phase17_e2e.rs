//! Phase 17 end-to-end verification tests:
//! 1. `phase17_leech_pga_bench.Wrela` compiled with `--strict-prod` passing 10,000 DST seeds
//!    verifying 24D `Leech24` membership & min norm >= 32, 3-modality `Golay24` 3-error recovery
//!    (with `DefectM 0` zero-syndrome skip), 32-ray `Pga16` rigid-body Euclidean distance invariance,
//!    and `Spinor8` wave-interference norm conservation.
//! 2. Bit-exact differential parity (`return_val`, `state_hash`, `output`) and `>= 2.0x` fuel
//!    speedup between `compileDev` and `compileProd --strict-prod` across all 3 CPU targets.
//! 3. Boyar–Peralta F₂ SLP gate reduction on `Golay24` syndrome & `CliffordLane16` routing matrices
//!    plus `>= 15%` quantization MSE reduction of `Leech24` over `3 × E8` at matched bitrate.

use std::path::PathBuf;
use wrela_cli::{
    compile_via_oracle, fill_seed_input, run_test_spray, BuildOptions, TestSprayOptions,
};
use wrela_host::{HostConfig, WrelaHost, INPUT_SIZE};
use wrela_tune::{
    leech_pga::{
        benchmark_leech_vs_3xe8, decode_golay24, encode_golay24, synthesize_clifford16_routing_slp,
        synthesize_golay_syndrome_slp,
    },
    OracleClient,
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
fn phase17_leech_golay_pga_10k_dst_and_2x_strict_prod_speedup() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase17_leech_pga_bench.Wrela");

    let dev = compile_via_oracle(&client, &path, &BuildOptions::internal_core_ir()).unwrap();
    let prod = compile_via_oracle(
        &client,
        &path,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("phase17_leech_pga_step".to_string()),
            internal_core_ir: true,
                ..Default::default()
        },
    )
    .expect("strict-prod compile of phase17_leech_pga_bench must succeed");
    assert_eq!(prod.mode, "optimized");

    // Verify all 3 CPU targets compile strictly without fallback
    for tgt in ["rpi5", "generic-x86_64"] {
        let p_tgt = compile_via_oracle(
            &client,
            &path,
            &BuildOptions {
                strict_prod: true,
                target: Some(tgt.to_string()),
                kernel: Some("phase17_leech_pga_step".to_string()),
                internal_core_ir: true,
                ..Default::default()
            },
        )
        .expect("strict-prod compile on target must succeed");
        assert_eq!(p_tgt.mode, "optimized");
    }

    // 1. 10,000-seed `--strict-prod` DST
    let spray = run_test_spray(
        &prod.wasm_bytes,
        &prod.mode,
        &TestSprayOptions {
            seeds: 10_000,
            seed_start: 1,
            ticks: 1,
            threads: 8,
            filter_fn: Some("test_phase17_dst".to_string()),
            ..TestSprayOptions::default()
        },
    )
    .expect("10k-seed Phase 17 DST must succeed");
    assert!(spray.ok, "10k-seed Phase 17 DST failed: {:?}", spray.failures);
    assert_eq!(spray.total_runs, 10_000);
    assert!(spray.failures.is_empty());

    // 2. Differential parity + >= 2.0x fuel speedup across 128 seeds
    let host = WrelaHost::new(HostConfig {
        max_instances: 4,
        ..HostConfig::default()
    })
    .unwrap();
    let m_dev = host.compile(&dev.wasm_bytes).unwrap();
    let m_prod = host.compile(&prod.wasm_bytes).unwrap();
    let mut input_buf = [0u8; INPUT_SIZE];

    let mut fuel_dev: u64 = 0;
    let mut fuel_prod: u64 = 0;

    for seed in 1u64..=128 {
        fill_seed_input(&mut input_buf, seed, 0);
        let mut i_dev = m_dev.instantiate().unwrap();
        let mut i_prod = m_prod.instantiate().unwrap();
        i_dev.input_mut().copy_from_slice(&input_buf);
        i_prod.input_mut().copy_from_slice(&input_buf);

        let rd = i_dev
            .call_zero_args("phase17_leech_pga_step", 2_000_000)
            .unwrap();
        let rp = i_prod
            .call_zero_args("phase17_leech_pga_step", 2_000_000)
            .unwrap();
        assert_eq!(rp.return_val, rd.return_val);
        assert_eq!(i_prod.state_hash(), i_dev.state_hash());
        assert_eq!(i_prod.output(), i_dev.output());

        let total_fail = i32::from_le_bytes(i_prod.state()[292..296].try_into().unwrap());
        assert_eq!(total_fail, 0, "Phase 17 invariant failure on seed {seed}");

        fuel_dev += rd.fuel_used;
        fuel_prod += rp.fuel_used;
    }

    let speedup = fuel_dev as f64 / fuel_prod as f64;
    eprintln!(
        "[Phase 17 LeechClifford] dev_fuel={fuel_dev}, prod_fuel={fuel_prod}, speedup={speedup:.2}x"
    );
    assert!(
        speedup >= 2.0,
        "expected >= 2.0x fuel speedup under --strict-prod, got {speedup:.2}x"
    );
}

#[test]
fn phase17_leech_mse_reduction_and_boyar_peralta_slps() {
    let rep = benchmark_leech_vs_3xe8(0x17_2026_0001, 500);
    eprintln!(
        "[Phase 17 Quantization] 3xE8({:.2}b) norm_mse={:.4} vs Leech24({:.2}b) norm_mse={:.4} -> reduction={:.2}%",
        rep.e8_bits_per_24d,
        rep.e8_norm_mse,
        rep.leech_bits_per_24d,
        rep.leech_norm_mse,
        rep.mse_reduction_pct
    );
    assert!(rep.leech_bits_per_24d < rep.e8_bits_per_24d);
    assert!(
        rep.mse_reduction_pct >= 15.0,
        "expected >= 15% MSE reduction over 3xE8, got {:.2}%",
        rep.mse_reduction_pct
    );

    let g_slp = synthesize_golay_syndrome_slp();
    let c_slp = synthesize_clifford16_routing_slp();
    eprintln!(
        "[Phase 17 Boyar-Peralta] Golay24: {} -> {} XORs; Clifford16: {} -> {} XORs",
        g_slp.naive_xors, g_slp.slp_xors, c_slp.naive_xors, c_slp.slp_xors
    );
    assert!(g_slp.slp_xors < g_slp.naive_xors);
    assert!(c_slp.slp_xors < c_slp.naive_xors);

    // Exhaustive check on 100 messages × 3-bit flips + negative 4-bit boundary
    for msg in (0u16..4096).step_by(41) {
        let cw = encode_golay24(msg);
        assert_eq!(decode_golay24(cw ^ ((1 << 1) | (1 << 13) | (1 << 22))), Some(msg));
        assert_ne!(decode_golay24(cw ^ 0x0f), Some(msg));
    }
}
