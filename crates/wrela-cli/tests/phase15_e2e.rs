//! Phase 15 end-to-end verification tests:
//! 1. Relativistic Light-Cone Async Simulation on 64-room sparse 3D Morton world:
//!    verifies `>= 8.0x` fuel speedup of `world_lightcone_async` over
//!    `world_lockstep_ref` with 100% bit-exact `stateHash` and full 1024-byte `state` parity.
//! 2. Exact Zero-Loss Distillation on 64-primitive 3D CSG + 3-layer ReLU tropical tree:
//!    verifies `>= 3.0x` fuel speedup of `tropical_distilled_step` over
//!    `tropical_full_ref` with 100% bit-exact `stateHash` and full 1024-byte `state` parity.
//! 3. Embedded `--strict-prod` schedule (`phase15_lightcone_distill_step`) across targets,
//!    plus 10,000-seed `--strict-prod` DST (`test_phase15_dst`, 0 failures) and Rust solver
//!    certificate round-trip + negative mutant rejection checks.

use std::path::PathBuf;
use wrela_cli::{
    compile_via_oracle, fill_seed_input, run_test_spray, BuildOptions, TestSprayOptions,
};
use wrela_host::{HostConfig, WrelaHost, INPUT_SIZE};
use wrela_tune::{
    defect_cascade::{
        synth_levin_cascade, verify_cascade_samples, warp_ballot_or, CascadeCandidate,
    },
    distill::{
        count_tropical_terms, distill_exact, eval_compressed, eval_tropical_net,
        verify_distill_cert, DistillTreeCert, PruneStepCert, TropicalNet,
    },
    frontier_geom::AffTerm,
    lightcone::{build_lightcone_schedule, check_lightcone_cert},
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
fn phase15_lightcone_and_distill_fuel_speedups_and_bit_exact_hash() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase15_lightcone_distill_bench.Wrela");

    let prod = compile_via_oracle(
        &client,
        &path,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("phase15_lightcone_distill_step".to_string()),
            internal_core_ir: true,
                ..Default::default()
        },
    )
    .expect("strict-prod compile of phase15_lightcone_distill_bench must succeed");
    assert_eq!(prod.mode, "optimized");

    let host = WrelaHost::new(HostConfig {
        max_instances: 8,
        ..HostConfig::default()
    })
    .unwrap();
    let module = host.compile(&prod.wasm_bytes).unwrap();

    // Part A: 64-room sparse 3D Morton world — lockstep vs certified light-cone async
    let mut total_fuel_lockstep: u64 = 0;
    let mut total_fuel_async: u64 = 0;
    let mut input_buf = [0u8; INPUT_SIZE];

    for seed in 1u64..=256 {
        fill_seed_input(&mut input_buf, seed, 0);

        let mut inst_ref = module.instantiate().unwrap();
        inst_ref.input_mut().copy_from_slice(&input_buf);
        let r_ref = inst_ref
            .call_zero_args("world_lockstep_ref", 2_000_000)
            .unwrap();
        let hash_ref = inst_ref.state_hash();
        let state_ref = inst_ref.state().to_vec();

        let mut inst_async = module.instantiate().unwrap();
        inst_async.input_mut().copy_from_slice(&input_buf);
        let r_async = inst_async
            .call_zero_args("world_lightcone_async", 2_000_000)
            .unwrap();
        let hash_async = inst_async.state_hash();
        let state_async = inst_async.state().to_vec();

        assert_eq!(r_async.return_val, r_ref.return_val, "return mismatch on seed {seed}");
        assert_eq!(hash_async, hash_ref, "stateHash mismatch on seed {seed}");
        assert_eq!(state_async, state_ref, "state bytes mismatch on seed {seed}");

        total_fuel_lockstep += r_ref.fuel_used;
        total_fuel_async += r_async.fuel_used;
    }

    let lightcone_speedup = total_fuel_lockstep as f64 / total_fuel_async as f64;
    eprintln!(
        "[Phase 15 LightCone] lockstep_fuel={total_fuel_lockstep}, async_fuel={total_fuel_async}, speedup={lightcone_speedup:.2}x"
    );
    assert!(
        lightcone_speedup >= 8.0,
        "expected >= 8.0x fuel speedup on 64-room sparse world, got {lightcone_speedup:.2}x"
    );

    // Part B: 64-primitive 3D CSG + 3-layer ReLU tropical net — full vs distilled
    let mut total_fuel_full: u64 = 0;
    let mut total_fuel_distilled: u64 = 0;

    for seed in 1u64..=256 {
        fill_seed_input(&mut input_buf, seed, 1);

        let mut inst_full = module.instantiate().unwrap();
        inst_full.input_mut().copy_from_slice(&input_buf);
        let r_full = inst_full
            .call_zero_args("tropical_full_ref", 2_000_000)
            .unwrap();
        let hash_full = inst_full.state_hash();
        let state_full = inst_full.state().to_vec();

        let mut inst_dist = module.instantiate().unwrap();
        inst_dist.input_mut().copy_from_slice(&input_buf);
        let r_dist = inst_dist
            .call_zero_args("tropical_distilled_step", 2_000_000)
            .unwrap();
        let hash_dist = inst_dist.state_hash();
        let state_dist = inst_dist.state().to_vec();

        assert_eq!(r_dist.return_val, r_full.return_val, "tropical ret mismatch on seed {seed}");
        assert_eq!(hash_dist, hash_full, "tropical stateHash mismatch on seed {seed}");
        assert_eq!(state_dist, state_full, "tropical state mismatch on seed {seed}");

        total_fuel_full += r_full.fuel_used;
        total_fuel_distilled += r_dist.fuel_used;
    }

    let distill_speedup = total_fuel_full as f64 / total_fuel_distilled as f64;
    eprintln!(
        "[Phase 15 ExactDistill] full_fuel={total_fuel_full}, distilled_fuel={total_fuel_distilled}, speedup={distill_speedup:.2}x"
    );
    assert!(
        distill_speedup >= 3.0,
        "expected >= 3.0x fuel speedup on distilled tropical net, got {distill_speedup:.2}x"
    );

    // Part C: DefectM 0 Ballistic Collision-Skip — stepped SDF march vs O(1) ballistic leap
    let mut total_fuel_march: u64 = 0;
    let mut total_fuel_ballistic: u64 = 0;

    for seed in 1u64..=256 {
        fill_seed_input(&mut input_buf, seed, 2);

        let mut inst_march = module.instantiate().unwrap();
        inst_march.input_mut().copy_from_slice(&input_buf);
        let r_march = inst_march
            .call_zero_args("ballistic_march_ref", 2_000_000)
            .unwrap();
        let hash_march = inst_march.state_hash();
        let state_march = inst_march.state().to_vec();

        let mut inst_bal = module.instantiate().unwrap();
        inst_bal.input_mut().copy_from_slice(&input_buf);
        let r_bal = inst_bal
            .call_zero_args("ballistic_skip_fast", 2_000_000)
            .unwrap();
        let hash_bal = inst_bal.state_hash();
        let state_bal = inst_bal.state().to_vec();

        assert_eq!(r_bal.return_val, r_march.return_val, "ballistic ret mismatch on seed {seed}");
        assert_eq!(hash_bal, hash_march, "ballistic stateHash mismatch on seed {seed}");
        assert_eq!(state_bal, state_march, "ballistic state mismatch on seed {seed}");

        total_fuel_march += r_march.fuel_used;
        total_fuel_ballistic += r_bal.fuel_used;
    }

    let ballistic_speedup = total_fuel_march as f64 / total_fuel_ballistic as f64;
    eprintln!(
        "[Phase 15 Ballistic DefectM] march_fuel={total_fuel_march}, skip_fuel={total_fuel_ballistic}, speedup={ballistic_speedup:.2}x"
    );
    assert!(
        ballistic_speedup >= 2.0,
        "expected >= 2.0x fuel speedup on ballistic skip, got {ballistic_speedup:.2}x"
    );
}

#[test]
fn phase15_strict_prod_10k_dst_and_dev_parity() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase15_lightcone_distill_bench.Wrela");

    let dev = compile_via_oracle(&client, &path, &BuildOptions::internal_core_ir()).unwrap();
    let prod = compile_via_oracle(
        &client,
        &path,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("phase15_lightcone_distill_step".to_string()),
            internal_core_ir: true,
                ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(prod.mode, "optimized");

    // 10,000-seed `--strict-prod` DST verifying both async light-cone and distilled tropical parity
    let spray = run_test_spray(
        &prod.wasm_bytes,
        &prod.mode,
        &TestSprayOptions {
            seeds: 10_000,
            seed_start: 1,
            ticks: 2,
            threads: 8,
            filter_fn: Some("test_phase15_dst".to_string()),
            ..TestSprayOptions::default()
        },
    )
    .expect("10k-seed Phase 15 DST must succeed");
    assert!(spray.ok, "10k-seed DST failed: {:?}", spray.failures);
    assert_eq!(spray.total_runs, 10_000);
    assert!(spray.failures.is_empty());

    // Differential parity between compileDev and strict-prod on phase15_lightcone_distill_step
    let host = WrelaHost::new(HostConfig {
        max_instances: 4,
        ..HostConfig::default()
    })
    .unwrap();
    let m_dev = host.compile(&dev.wasm_bytes).unwrap();
    let m_prod = host.compile(&prod.wasm_bytes).unwrap();
    let mut input_buf = [0u8; INPUT_SIZE];

    for seed in 1u64..=128 {
        fill_seed_input(&mut input_buf, seed, 0);
        let mut i_dev = m_dev.instantiate().unwrap();
        let mut i_prod = m_prod.instantiate().unwrap();
        i_dev.input_mut().copy_from_slice(&input_buf);
        i_prod.input_mut().copy_from_slice(&input_buf);

        let rd = i_dev
            .call_zero_args("phase15_lightcone_distill_step", 2_000_000)
            .unwrap();
        let rp = i_prod
            .call_zero_args("phase15_lightcone_distill_step", 2_000_000)
            .unwrap();
        assert_eq!(rp.return_val, rd.return_val);
        assert_eq!(i_prod.state_hash(), i_dev.state_hash());
        assert_eq!(i_prod.output(), i_dev.output());
    }
}

#[test]
fn phase15_rust_solvers_certify_and_reject_invalid_witnesses() {
    // 1. Light-cone scheduler on 64 rooms
    let mut active = Vec::new();
    let mut sleeping = Vec::new();
    for rx in 0..4u32 {
        for ry in 0..4u32 {
            for rz in 0..4u32 {
                let c = (rx * 16, ry * 16, rz * 16);
                if (rx == 0 && ry == 0 && rz == 0) || (rx == 3 && ry == 3 && rz == 3) {
                    active.push(c);
                } else {
                    sleeping.push(c);
                }
            }
        }
    }
    let sched = build_lightcone_schedule(&active, &sleeping, 1, 1, 8);
    assert_eq!(sched.active_clusters.len(), 2);
    assert_eq!(sched.skipped_sleeping_cells.len(), 62);
    assert_eq!(sched.safe_horizon, 8);
    assert!(sched.verify());

    // Negative light-cone horizon check
    let mut bad = sched.pairwise_certs[0].clone();
    bad.horizon = 25; // 2 * 1 * 25 = 50 >= dist 48
    assert!(!check_lightcone_cert(&bad));

    // 2. 4-stage exact distillation solver
    let domain = vec![(-8, 8), (-8, 8), (-8, 8)];
    let active_csg = vec![
        AffTerm::new(vec![2, 0, 0], -4),
        AffTerm::new(vec![-2, 0, 0], -4),
        AffTerm::new(vec![0, 2, 0], -4),
        AffTerm::new(vec![0, -2, 0], -4),
    ];
    let mut terms = Vec::new();
    for k in 0..10i64 {
        terms.push(AffTerm::new(vec![1, -1, 1], 60 + k * 2));
    }
    terms.push(AffTerm::new(vec![1, 1, 0], -2)); // exact Farkas convex combo of (2,0,0,-4) and (0,2,0,-4)
    terms.extend(active_csg);
    let orig = TropicalNet::LeafMin(terms);
    assert_eq!(count_tropical_terms(&orig), 15);

    let (kernel, cert) = distill_exact(&orig, &domain).unwrap();
    assert!(verify_distill_cert(&orig, &kernel, &cert));
    assert_eq!(kernel.num_syms, 4);
    for x in [-8, -3, 0, 5, 8] {
        for y in [-8, 1, 7] {
            let p = [x, y, 2];
            assert_eq!(eval_compressed(&kernel, &p), eval_tropical_net(&orig, &p));
        }
    }

    // Negative Farkas weight mutant rejected
    let mut neg_cert = cert.clone();
    if let DistillTreeCert::Leaf(ref mut steps) = neg_cert.tree_cert {
        for s in steps.iter_mut() {
            if let Some(PruneStepCert::Farkas(ref mut fc)) = s {
                fc.weights[0] = -1;
            }
        }
    }
    assert!(!verify_distill_cert(&orig, &kernel, &neg_cert));

    // 3. Levin Cascade synthesizer + leaky stage rejection + warp ballot
    let cands = vec![
        CascadeCandidate {
            name: "ballistic_leap".into(),
            fuel_cost: 15,
            miss_rate_ppm: 125_000,
            eps_bound: 0,
            syndrome_tag: "sdf_gt_vel_margin".into(),
        },
        CascadeCandidate {
            name: "narrow_flux_i8".into(),
            fuel_cost: 40,
            miss_rate_ppm: 20_000,
            eps_bound: 0,
            syndrome_tag: "i8_range".into(),
        },
    ];
    let cascade = synth_levin_cascade(&cands, 400, 0);
    assert_eq!(cascade.ordered_stages[0].name, "ballistic_leap");
    assert!(cascade.expected_fuel_cascade < 50);

    let dom: Vec<i64> = (-4..=4).collect();
    let leaky: Vec<(Box<dyn Fn(&i64) -> i64>, Box<dyn Fn(&i64) -> u32>)> = vec![(
        Box::new(|x: &i64| *x),
        Box::new(|x: &i64| if *x == 2 { 0 } else { 1 }),
    )];
    assert!(verify_cascade_samples(&leaky, |x| x * x, |a, b| u32::from(a != b), 0, &dom).is_err());
    assert_eq!(warp_ballot_or(&[0, 0, 0, 0]), 0);
    assert_ne!(warp_ballot_or(&[0, 0, 2, 0]), 0);
}
