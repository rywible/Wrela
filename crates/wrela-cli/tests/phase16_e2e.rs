//! Phase 16 end-to-end verification tests:
//! 1. 16-layer reversible Octonion–Ramanujan stack (`phase16_verified_net_bench.Wrela`)
//!    running forward 16 layers and reconstructing ALL 16 activations backward with
//!    ZERO activation tape (`O(1)` buffer space) across 10,000 `--strict-prod` DST seeds,
//!    verifying 0 mismatches and 100% (`>= 99%`) E8 robustness ball invariance.
//! 2. Bit-exact parity and `>= 1.8x` fuel speedup between `compileDev` and
//!    `compileProd --strict-prod` across targets.
//! 3. End-to-end Rust certificate synthesis (`build_certified_16layer_stack`,
//!    `synthesize_robustness_cert`) with 10,000-perturbation ball invariance and
//!    negative overclaimed-radius rejection.

use std::path::PathBuf;
use wrela_cli::{
    compile_via_oracle, fill_seed_input, run_test_spray, BuildOptions, TestSprayOptions,
};
use wrela_host::{HostConfig, WrelaHost, INPUT_SIZE};
use wrela_tune::{
    net_cert::{
        build_certified_16layer_stack, is_in_2e8, isqrt_floor, norm_sq_vec8, snap_e8_codebook,
        synthesize_robustness_cert, Vec8,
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
fn phase16_16layer_reversible_o1_credit_10k_dst_and_ball_invariance() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase16_verified_net_bench.Wrela");

    let dev = compile_via_oracle(&client, &path, &BuildOptions::internal_core_ir()).unwrap();
    let prod = compile_via_oracle(
        &client,
        &path,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("phase16_verified_net_step".to_string()),
            internal_core_ir: true,
                ..Default::default()
        },
    )
    .expect("strict-prod compile of phase16_verified_net_bench must succeed");
    assert_eq!(prod.mode, "optimized");

    // 1. 10,000-seed `--strict-prod` DST verifying all 16 backward recovered activations
    //    match forward activations bit-for-bit with zero tape + 16/16 (100% >= 99%) ball invariance!
    let spray = run_test_spray(
        &prod.wasm_bytes,
        &prod.mode,
        &TestSprayOptions {
            seeds: 10_000,
            seed_start: 1,
            ticks: 1,
            threads: 8,
            filter_fn: Some("test_phase16_dst".to_string()),
            ..TestSprayOptions::default()
        },
    )
    .expect("10k-seed Phase 16 DST must succeed");
    assert!(spray.ok, "10k-seed Phase 16 DST failed: {:?}", spray.failures);
    assert_eq!(spray.total_runs, 10_000);
    assert!(spray.failures.is_empty());

    // 2. Differential parity + fuel speedup check across 128 seeds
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
    let mut total_ball_hits: u64 = 0;
    let mut total_ball_checks: u64 = 0;

    for seed in 1u64..=128 {
        fill_seed_input(&mut input_buf, seed, 0);
        let mut i_dev = m_dev.instantiate().unwrap();
        let mut i_prod = m_prod.instantiate().unwrap();
        i_dev.input_mut().copy_from_slice(&input_buf);
        i_prod.input_mut().copy_from_slice(&input_buf);

        let rd = i_dev
            .call_zero_args("phase16_verified_net_step", 2_000_000)
            .unwrap();
        let rp = i_prod
            .call_zero_args("phase16_verified_net_step", 2_000_000)
            .unwrap();
        assert_eq!(rp.return_val, rd.return_val);
        assert_eq!(i_prod.state_hash(), i_dev.state_hash());
        assert_eq!(i_prod.output(), i_dev.output());

        let mismatch = i32::from_le_bytes(i_prod.state()[132..136].try_into().unwrap());
        let hits = i32::from_le_bytes(i_prod.state()[136..140].try_into().unwrap());
        assert_eq!(mismatch, 0, "16-layer O(1) backward mismatch on seed {seed}");
        assert_eq!(hits, 16, "E8 ball invariance miss on seed {seed}");
        total_ball_hits += hits as u64;
        total_ball_checks += 16;

        fuel_dev += rd.fuel_used;
        fuel_prod += rp.fuel_used;
    }

    let speedup = fuel_dev as f64 / fuel_prod as f64;
    let invariance_pct = (total_ball_hits as f64 / total_ball_checks as f64) * 100.0;
    eprintln!(
        "[Phase 16 VerifiedNet] dev_fuel={fuel_dev}, prod_fuel={fuel_prod}, speedup={speedup:.2}x, ball_invariance={invariance_pct:.2}%"
    );
    assert!(speedup >= 1.8, "expected >= 1.8x fuel speedup, got {speedup:.2}x");
    assert!(invariance_pct >= 99.0);
}

#[test]
fn phase16_rust_net_cert_and_10k_perturbation_invariance() {
    let (layers, ram_cert) =
        build_certified_16layer_stack(0x1616_0001).expect("certified 16-layer stack");
    assert_eq!(layers.len(), 16);
    assert!(ram_cert.check());

    let codebook: Vec<Vec8> = vec![
        [0, 0, 0, 0, 0, 0, 0, 0],
        [20, 20, 0, 0, 0, 0, 0, 0],
        [0, 0, 20, 20, 0, 0, 0, 0],
    ];
    assert!(codebook.iter().all(is_in_2e8));
    let center_in: Vec8 = [1, 0, 0, 0, 0, 0, 0, 0];
    let f = |v: &Vec8| -> Vec8 { core::array::from_fn(|i| 2 * v[i]) };
    let cert = synthesize_robustness_cert(codebook.clone(), center_in, f(&center_in), 2)
        .expect("robustness cert");
    assert!(cert.check());

    let mut bad = cert.clone();
    bad.eps_radius += 1;
    assert!(!bad.check(), "overclaimed radius must be rejected");

    let mut rng: u64 = 0x1616_beef_cafe;
    let r2 = (cert.eps_radius as i128) * (cert.eps_radius as i128);
    let mut hits = 0usize;
    for _ in 0..10_000 {
        let mut d = [0i64; 8];
        let mut rem = r2;
        for i in 0..8 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let mc = isqrt_floor(rem) as i64;
            if mc > 0 {
                let v = -mc + (rng % ((2 * mc + 1) as u64)) as i64;
                d[i] = v;
                rem -= (v as i128) * (v as i128);
            }
        }
        assert!(norm_sq_vec8(&d) <= r2);
        let p: Vec8 = core::array::from_fn(|i| center_in[i] + d[i]);
        if snap_e8_codebook(&codebook, &f(&p)) == cert.center_codeword {
            hits += 1;
        }
    }
    assert_eq!(hits, 10_000);
}
