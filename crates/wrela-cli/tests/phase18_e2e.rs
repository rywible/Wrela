//! Phase 18 end-to-end verification tests:
//! 1. `phase18_sheaf_mera_bench.Wrela` compiled with `--strict-prod` across all 3 CPU targets
//!    (`apple-m4`, `rpi5`, `generic-x86_64`), passing 10,000 DST seeds with 100% cyclic-lie
//!    detection (3-agent + 8-agent twisted-GL_8(F_2)), bit-exact depth-8 MERA causal-cone vs
//!    full-tree parity, and W(E8) gauge invariance.
//! 2. Depth-8 (256-leaf, 511-node) MERA `O(log N)` causal-cone query (`phase18_mera_cone_query`)
//!    vs `O(N)` full-tree contraction (`phase18_mera_full_query`): bit-exact `return_val`,
//!    `state_hash`, and `output` across all 256 leaves with `>= 5.0x` fuel reduction.
//! 3. Bit-exact differential parity (`compileDev` vs `compileProd --strict-prod`) and certified
//!    fuel reduction on `phase18_sheaf_mera_step`.
//! 4. Rust `sheaf_mera` Discrete Morse collapse + `F_2` Gaussian `H^1` certifier + depth-8
//!    3D Morton SDF `HoloTree` builder (including negative fake-`H^1` and non-isometric mutants).

use std::path::PathBuf;
use wrela_cli::{
    compile_via_oracle, fill_seed_input, run_test_spray, BuildOptions, TestSprayOptions,
};
use wrela_host::{HostConfig, WrelaHost, INPUT_SIZE};
use wrela_tune::{
    sheaf_mera::{
        build_cyclic_agent_sheaf, build_mera_holo_tree, check_holo_tree_isometric, coboundary0,
        eval_holo_causal_cone, eval_holo_full, gauge_transform_holo_tree, oct_mat_vec8,
        sample_morton3d_sdf_leaves, solve_sheaf_or_certify_h1, verify_h1_cert,
        verify_morse_collapse_seq, we8_gauge, HoloNode, HoloTree, SheafEdge, SheafSolveResult,
        mat_id_f2,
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
fn phase18_sheaf_mera_10k_dst_and_5x_causal_cone_speedup() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase18_sheaf_mera_bench.Wrela");

    let dev = compile_via_oracle(&client, &path, &BuildOptions::internal_core_ir()).unwrap();
    let prod = compile_via_oracle(
        &client,
        &path,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("phase18_sheaf_mera_step".to_string()),
            internal_core_ir: true,
                ..Default::default()
        },
    )
    .expect("strict-prod compile of phase18_sheaf_mera_bench must succeed");
    assert_eq!(prod.mode, "optimized");

    // Verify all 3 CPU targets compile strictly without fallback
    for tgt in ["rpi5", "generic-x86_64"] {
        let p_tgt = compile_via_oracle(
            &client,
            &path,
            &BuildOptions {
                strict_prod: true,
                target: Some(tgt.to_string()),
                kernel: Some("phase18_sheaf_mera_step".to_string()),
                internal_core_ir: true,
                ..Default::default()
            },
        )
        .expect("strict-prod compile on target must succeed");
        assert_eq!(p_tgt.mode, "optimized");
    }

    // 1. 10,000-seed `--strict-prod` DST (100% 3-agent & 8-agent cyclic-lie detection + MERA cone==full)
    let spray = run_test_spray(
        &prod.wasm_bytes,
        &prod.mode,
        &TestSprayOptions {
            seeds: 10_000,
            seed_start: 1,
            ticks: 1,
            threads: 8,
            filter_fn: Some("test_phase18_dst".to_string()),
            ..TestSprayOptions::default()
        },
    )
    .expect("10k-seed Phase 18 DST must succeed");
    assert!(spray.ok, "10k-seed Phase 18 DST failed: {:?}", spray.failures);
    assert_eq!(spray.total_runs, 10_000);
    assert!(spray.failures.is_empty());

    // 2. Depth-8 (256-leaf, 511-node) MERA O(log N) causal-cone vs O(N) full-tree fuel benchmark
    //    covering all 256 leaves with bit-exact return_val, state_hash, and output parity!
    let host = WrelaHost::new(HostConfig {
        max_instances: 4,
        ..HostConfig::default()
    })
    .unwrap();
    let m_dev = host.compile(&dev.wasm_bytes).unwrap();
    let m_prod = host.compile(&prod.wasm_bytes).unwrap();
    let mut input_buf = [0u8; INPUT_SIZE];

    let mut fuel_full: u64 = 0;
    let mut fuel_cone: u64 = 0;

    for leaf in 0u64..256 {
        fill_seed_input(&mut input_buf, leaf + 1, 0);
        // Pin input[0] to exact leaf index 0..255 so every single leaf of depth-8 tree is tested.
        input_buf[0] = leaf as u8;
        input_buf[1] = 0;
        input_buf[2] = 0;
        input_buf[3] = 0;

        let mut i_full = m_prod.instantiate().unwrap();
        let mut i_cone = m_prod.instantiate().unwrap();
        i_full.input_mut().copy_from_slice(&input_buf);
        i_cone.input_mut().copy_from_slice(&input_buf);

        let rf = i_full
            .call_zero_args("phase18_mera_full_query", 5_000_000)
            .unwrap();
        let rc = i_cone
            .call_zero_args("phase18_mera_cone_query", 5_000_000)
            .unwrap();
        assert_eq!(rc.return_val, rf.return_val, "leaf {leaf} return_val mismatch");
        assert_eq!(
            i_cone.state_hash(),
            i_full.state_hash(),
            "leaf {leaf} state_hash mismatch"
        );
        assert_eq!(i_cone.output(), i_full.output(), "leaf {leaf} output mismatch");
        fuel_full += rf.fuel_used;
        fuel_cone += rc.fuel_used;
    }

    let mera_speedup = (fuel_full as f64) / (fuel_cone as f64);
    eprintln!(
        "[phase18] Depth-8 MERA O(log N) causal-cone vs O(N) full-tree (256 leaves): full={} cone={} speedup={:.2}x",
        fuel_full, fuel_cone, mera_speedup
    );
    assert!(
        mera_speedup >= 5.0,
        "Expected >= 5.0x MERA causal-cone fuel reduction, got {:.2}x",
        mera_speedup
    );

    // 3. Differential Dev vs `--strict-prod` parity + fuel reduction on `phase18_sheaf_mera_step`
    let mut fuel_dev: u64 = 0;
    let mut fuel_prod: u64 = 0;

    for seed in 1u64..=128 {
        fill_seed_input(&mut input_buf, seed, 0);
        let mut i_dev = m_dev.instantiate().unwrap();
        let mut i_prod = m_prod.instantiate().unwrap();
        i_dev.input_mut().copy_from_slice(&input_buf);
        i_prod.input_mut().copy_from_slice(&input_buf);

        let rd = i_dev
            .call_zero_args("phase18_sheaf_mera_step", 5_000_000)
            .unwrap();
        let rp = i_prod
            .call_zero_args("phase18_sheaf_mera_step", 5_000_000)
            .unwrap();
        assert_eq!(rp.return_val, rd.return_val);
        assert_eq!(i_prod.state_hash(), i_dev.state_hash());
        assert_eq!(i_prod.output(), i_dev.output());
        // Check `total_fail == 0` in output[4..8] and cyclic-lie flags == 3 (both 3-agent & 8-agent detected)
        let fail_code = i32::from_le_bytes(i_prod.output()[4..8].try_into().unwrap());
        let lie_flags = i32::from_le_bytes(i_prod.output()[12..16].try_into().unwrap());
        assert_eq!(fail_code, 0, "seed {seed} reported fail_code {fail_code}");
        assert_eq!(lie_flags, 3, "seed {seed} failed to detect both 3-agent & 8-agent cyclic lies");
        fuel_dev += rd.fuel_used;
        fuel_prod += rp.fuel_used;
    }

    let prod_speedup = (fuel_dev as f64) / (fuel_prod as f64);
    eprintln!(
        "[phase18] phase18_sheaf_mera_step Dev vs Strict-Prod (128 seeds): dev={} prod={} speedup={:.2}x",
        fuel_dev, fuel_prod, prod_speedup
    );
    assert!(
        prod_speedup >= 1.5,
        "Expected >= 1.5x strict-prod fuel reduction on phase18_sheaf_mera_step, got {:.2}x",
        prod_speedup
    );
}

#[test]
fn phase18_rust_morse_h1_and_holo_tree_builder_e2e() {
    assert_eq!(std::mem::size_of::<HoloNode>(), 64);

    // 8-agent twisted cyclic sheaf + 4 dangling tree vertices collapsed via Discrete Morse
    let mut sh = build_cyclic_agent_sheaf(8, true);
    sh.num_verts = 12;
    for b in 0..4 {
        sh.edges.push(SheafEdge {
            src: b * 2,
            dst: 8 + b,
            rho_src: mat_id_f2(),
            rho_dst: mat_id_f2(),
        });
    }
    let mut c_lie = vec![0u8; 12];
    c_lie[7] = 0x10;
    c_lie[8] = 0x33;
    c_lie[9] = 0x7a;
    match solve_sheaf_or_certify_h1(&sh, &c_lie) {
        SheafSolveResult::H1Obstruction {
            cert,
            morse_steps,
            reduced_edges,
        } => {
            assert_eq!(morse_steps.len(), 4);
            assert_eq!(reduced_edges, 8);
            assert!(verify_morse_collapse_seq(&sh, &c_lie, &morse_steps).is_some());
            assert!(verify_h1_cert(&sh, &c_lie, &cert));
            // Negative check: consistent cocycle must reject this H^1 witness
            let s: Vec<u8> = (0..12).map(|i| ((i * 41 + 5) & 0xff) as u8).collect();
            let c_ok = coboundary0(&sh, &s);
            assert!(!verify_h1_cert(&sh, &c_ok, &cert));
            assert!(matches!(
                solve_sheaf_or_certify_h1(&sh, &c_ok),
                SheafSolveResult::GlobalSection { .. }
            ));
        }
        other => panic!("expected H1Obstruction, got {other:?}"),
    }

    // Depth-8 3D Morton SDF HoloTree (256 leaves, 511 nodes)
    let leaves = sample_morton3d_sdf_leaves(8);
    let tree = build_mera_holo_tree(8, &leaves);
    assert!(check_holo_tree_isometric(&tree));
    let state = [4, -1, 3, -2, 5, 0, -3, 2];
    let g = we8_gauge(2);
    let g_tree = gauge_transform_holo_tree(&g, &tree);
    let g_state = oct_mat_vec8(&g, &state);
    for idx in [0usize, 17, 73, 128, 211, 255] {
        let (vc, nc) = eval_holo_causal_cone(&tree, &state, idx);
        let (vf, nf) = eval_holo_full(&tree, &state, idx);
        let (vg, _) = eval_holo_causal_cone(&g_tree, &g_state, idx);
        assert_eq!(vc, vf);
        assert_eq!(vg, vc);
        assert_eq!(nc, 9);
        assert_eq!(nf, 511);
    }

    // Negative non-isometric mutant must fail check_holo_tree_isometric & break causal-cone exactness
    let mut bad = tree.clone();
    if let HoloTree::Node { right, .. } = &mut bad {
        if let HoloTree::Node { u, .. } = right.as_mut() {
            let mut scale2 = [[0i64; 8]; 8];
            for i in 0..8 {
                scale2[i][i] = 2;
            }
            *u = scale2;
        }
    }
    assert!(!check_holo_tree_isometric(&bad));
    assert_ne!(
        eval_holo_causal_cone(&bad, &state, 0).0,
        eval_holo_full(&bad, &state, 0).0
    );
}
