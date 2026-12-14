//! Phase 10 end-to-end verification tests for Tropical Geometry (Farkas
//! certificates), Positivstellensatz SOS curved-SDF bounds, Affine/Lipschitz
//! zero-tunneling SDFs, and Ultrametric 3D Morton XOR-LCA BVH traversal
//! (`phase10_geometry_bench.Wrela`).

use std::path::PathBuf;
use wrela_cli::{
    compile_via_oracle, fill_seed_input, run_test_replay, run_test_spray, BuildOptions,
    TestSprayOptions,
};
use wrela_host::{WrelaHost, INPUT_SIZE, STATE_SIZE};
use wrela_tune::frontier_geom::{
    build_phase10_rom_bytes, morton3d_encode, morton_lca_level, prune_tropical_max_terms,
    synthesize_sos_cell_cert, AffTerm,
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
    for s in 0..13u64 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, 0x1010_cafe_0000 + s * 7919, (s % 4) as u32);
        vecs.push(inp);
    }
    vecs
}

#[test]
fn phase10_strict_prod_schedules_bit_exact_and_speedup_with_distinct_targets() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase10_geometry_bench.Wrela");
    let kernel = "phase10_geometry_step";
    let inputs = diverse_inputs();

    let dev = compile_via_oracle(&client, &path, &BuildOptions::internal_core_ir())
        .expect("Dev compile must succeed");
    let host = WrelaHost::new_default().unwrap();
    let dev_mod = host.compile(&dev.wasm_bytes).unwrap();
    let mut dev_inst = dev_mod.instantiate().unwrap();

    // Verify the baked 128-byte sorted Morton BVH + spread LUT ROM matches Rust generator byte-for-byte.
    let expected_rom = build_phase10_rom_bytes();
    assert_eq!(
        &dev_inst.table()[0..128],
        &expected_rom[..],
        "baked Phase 10 Morton BVH + spread LUT ROM mismatch"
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
            fuel_speedup >= 5.0,
            "expected >=5.0x fuel speedup on {target}, got {fuel_speedup:.2}x"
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
        "apple-m4 and rpi5 explicit Phase 10 schedules should emit distinct Wasm binaries"
    );
}

#[test]
fn phase10_end_to_end_morton_lca_farkas_and_sos_exact_output_in_wasm() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase10_geometry_bench.Wrela");
    let prod = compile_via_oracle(
        &client,
        &path,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("phase10_geometry_step".to_string()),
            ..BuildOptions::internal_core_ir()
        },
    )
    .expect("strict-prod compile must succeed");

    let host = WrelaHost::new_default().unwrap();
    let prod_mod = host.compile(&prod.wasm_bytes).unwrap();
    let mut inst = prod_mod.instantiate().unwrap();

    // Craft exact query coordinates for the final iteration (k = 60):
    // qx = 12 (raw 28 -> 28 - 16 = 12 >= 5, inside SOS-certified sphere cell!),
    // qy = -3 (raw 13 -> -3, low 4 bits = 13), qz = 7 (raw 23 -> 7).
    let mut inp = [0u8; INPUT_SIZE];
    inp[60..64].copy_from_slice(&28i32.to_le_bytes()); // qx = 12
    inp[124..128].copy_from_slice(&13i32.to_le_bytes()); // qy = -3
    inp[188..192].copy_from_slice(&23i32.to_le_bytes()); // qz = 7

    inst.load_buffers(&[0u8; STATE_SIZE], &inp).unwrap();
    let _ = inst
        .call_zero_args("phase10_geometry_step", 50_000_000)
        .unwrap();
    let out = inst.output();
    let got_d = i32::from_le_bytes(out[0..4].try_into().unwrap());
    let got_qm = i32::from_le_bytes(out[4..8].try_into().unwrap()) as u32;
    let got_lca = i32::from_le_bytes(out[8..12].try_into().unwrap()) as u32;
    let got_st = i32::from_le_bytes(out[12..16].try_into().unwrap());

    // Exact expected Farkas-pruned 6-plane tropical CSG value at (12, -3, 7): 2*max(12,3,7) - 16 = 8.
    assert_eq!(got_d, 8, "exact Farkas-pruned tropical CSG mismatch");
    // Exact expected 12-bit 3D Morton code for (12 & 15, (-3) & 15 = 13, 7 & 15):
    let expected_qm = morton3d_encode(12, 13, 7, 4);
    assert_eq!(got_qm, expected_qm, "exact 3D Morton code mismatch");
    // Exact binary-search nearest key in baked ROM and ultrametric LCA level:
    let rom = build_phase10_rom_bytes();
    let mut lo = 0usize;
    let mut hi = 15usize;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        let km = u32::from_le_bytes(rom[mid * 4..mid * 4 + 4].try_into().unwrap()) & 0xffff;
        if km < expected_qm {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let nearest_m = u32::from_le_bytes(rom[lo * 4..lo * 4 + 4].try_into().unwrap()) & 0xffff;
    assert_eq!(
        got_lca,
        morton_lca_level(expected_qm, nearest_m),
        "exact ultrametric Morton XOR-LCA level mismatch"
    );
    // Exact directional Lipschitz zero-tunneling step: 8 / 3 = 2.
    assert_eq!(got_st, 2, "exact directional Lipschitz step mismatch");
}

#[test]
fn phase10_dst_reversible_rewind_and_anti_vacuity_sabotage() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase10_geometry_bench.Wrela");

    let built = compile_via_oracle(
        &client,
        &path,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("phase10_geometry_step".to_string()),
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

    // Anti-vacuity: verify offline Farkas + SOS synthesizers emit valid certificates
    // matching the deployed benchmark, and sabotaging csg6 bias (-16 -> -24) causes DST failure!
    let all_planes = vec![
        AffTerm::new(vec![2, 0, 0], -16),
        AffTerm::new(vec![-2, 0, 0], -16),
        AffTerm::new(vec![0, 2, 0], -16),
        AffTerm::new(vec![0, -2, 0], -16),
        AffTerm::new(vec![0, 0, 2], -16),
        AffTerm::new(vec![0, 0, -2], -16),
        AffTerm::new(vec![1, 1, 0], -18),
        AffTerm::new(vec![0, -1, 1], -20),
        AffTerm::new(vec![-1, 0, -1], -17),
    ];
    let (kept, certs) = prune_tropical_max_terms(&all_planes);
    assert_eq!(kept.len(), 6);
    assert_eq!(certs.len(), 3);
    assert!(certs.iter().all(|c| c.check_max(3)));

    let sdf_q = vec![
        vec![-16, 0, 0, 0],
        vec![0, 1, 0, 0],
        vec![0, 0, 1, 0],
        vec![0, 0, 0, 1],
    ];
    let g_x = vec![
        vec![-10, 1, 0, 0],
        vec![1, 0, 0, 0],
        vec![0, 0, 0, 0],
        vec![0, 0, 0, 0],
    ];
    let sos_cert = synthesize_sos_cell_cert(&sdf_q, 9, &[5], &[g_x]).expect("valid 3D SOS cert");
    assert!(sos_cert.check());

    let src = std::fs::read_to_string(&path).unwrap();
    let sabotaged = src.replace("return (2 * m) - 16;", "return (2 * m) - 24;");
    assert_ne!(src, sabotaged);
    let tmp = std::env::temp_dir().join("phase10_sabotaged_test.Wrela");
    std::fs::write(&tmp, &sabotaged).unwrap();
    let sab_built = compile_via_oracle(&client, &tmp, &BuildOptions::internal_core_ir())
        .expect("sabotaged kernel compiles in dev");
    let _ = std::fs::remove_file(&tmp);
    let sab_res = run_test_spray(
        &sab_built.wasm_bytes,
        &sab_built.mode,
        &TestSprayOptions {
            seeds: 32,
            ticks: 2,
            threads: 2,
            ..TestSprayOptions::default()
        },
    )
    .expect("sabotaged spray runs");
    assert!(
        !sab_res.ok && !sab_res.failures.is_empty(),
        "anti-vacuity failed: sabotaged Farkas-pruned CSG unexpectedly passed DST!"
    );
}
