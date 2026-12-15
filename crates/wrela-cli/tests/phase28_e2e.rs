//! Phase 28 End-to-End Verification Suite:
//! - Per-Block Programmatic Formula Compression (`FormulaBank`), `< 0.5 ms` 2D WHT fit
//!   per 64 KB block, `>= 10x` live compression over raw `0.375 b/w` E8 on structured
//!   cortical blocks, recursive `LobeMetaFormula` exact decode, 32-way GPU-parallel
//!   interleaved tANS + Elias-Fano `SparseResidual`, zero-SSD `DefectM` bypass,
//!   and `RobustnessCert`-certified awake-to-sleep distillation.
//! - Real Apple Metal `AuditWGSL` dual-space `O(N log N)` WHT & factored integer
//!   Tensor-Train shaders: `>= 5x` speedup over dense expansion + bit-exact parity.
//! - Declarative `cartridges/bench_v2/phase28_formula_bank_bench.Wrela` (`--strict-prod`,
//!   `--target both`, 10,000-seed `wrela test` DST, `AuditWasm == AuditWGSL` parity),
//!   plus `SimWorld.Wrela` optionally targeting `formula_slab`.

use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;
use wrela_flash::formula_codec::{
    check_sleep_distill_cert, decode_lobe_meta, eval_tt_factored, eval_wht_dual_into, expand_tt,
    expand_wht, fit_tt_int, fit_wht_topk, matmul_dense_int, sleep_distill_bank, unpack_lobe_wire,
    FormulaError, FormulaSlab, SparseEntry, WhtFormula, WhtTerm,
};
use wrela_gpu::formula_wgsl::{
    gpu_eval_dense_matmul, gpu_eval_tt_factored, gpu_eval_wht_dual, GpuSparseEntry, GpuWhtTerm,
};
use wrela_gpu::host::GpuContext;
use wrela_gpu::WrelaGpuHost;
use wrela_host::{HostConfig, MemoryLayout, WrelaHost, WASM_PAGE_BYTES};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn wrela_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_wrela"))
}

fn structured_cortical_block(n: usize, seed: u64, sparse_exceptions: usize) -> Vec<i32> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next = || -> u64 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        s >> 32
    };
    let shared_coords: [(u32, u32); 12] = [
        (0, 0), (1, 1), (2, 2), (3, 1), (4, 4), (5, 2),
        (8, 8), (12, 4), (16, 16), (24, 8), (32, 32), (48, 16),
    ];
    let terms: Vec<WhtTerm> = shared_coords
        .iter()
        .enumerate()
        .map(|(idx, &(u, v))| {
            let jitter = ((next() % 5) as i32) - 2;
            let base = if idx % 2 == 0 { 8 } else { -6 };
            WhtTerm {
                u: u % (n as u32),
                v: v % (n as u32),
                coeff: base + jitter,
            }
        })
        .collect();
    let f = WhtFormula {
        rows: n,
        cols: n,
        terms,
    };
    let mut mat = expand_wht(&f);
    for e_idx in 0..sparse_exceptions {
        let r = (next() as usize) % n;
        let c = (next() as usize) % n;
        // Mix small prunable exceptions (1..3) and large retained outliers (14..18)
        let delta = if e_idx % 3 == 0 {
            ((next() % 5) as i32) + 14
        } else {
            ((next() % 3) as i32) + 1
        };
        mat[r * n + c] = mat[r * n + c].wrapping_add(delta);
    }
    mat
}

#[test]
fn phase28_formula_bank_compression_speed_and_metal_parity() {
    let n = 256usize; // 256x256 = 65,536 weights (64 KB @ 1B/w; 3,072 B raw @ 0.375 b/w E8)
    let block_count = 16usize;
    let blocks: Vec<Vec<i32>> = (0..block_count)
        .map(|b| structured_cortical_block(n, 2800 + b as u64, if b % 2 == 0 { 0 } else { 12 }))
        .collect();

    // 1. Measure 2D WHT top-k fit time per 64 KB block (< 0.5 ms = 500 us gate)
    let _warm = fit_wht_topk(&blocks[0], n, 16).unwrap();
    let t_fit = Instant::now();
    for blk in &blocks {
        let _ = fit_wht_topk(blk, n, 16).unwrap();
    }
    let fit_us_per_block = t_fit.elapsed().as_micros() as u64 / (block_count as u64);
    println!("[Phase 28] 2D WHT fit_wht_topk (256x256 = 64 KB block): {fit_us_per_block} us/block");
    assert!(
        fit_us_per_block < 500,
        "expected fit_wht_topk < 500 us per 64 KB block, got {fit_us_per_block} us"
    );

    // 2. Unified awake-to-sleep distillation (WHT + RobustnessCert L1 pruning + LobeMeta + tANS32 + Elias-Fano)
    let bank = sleep_distill_bank(&blocks, n, n, 16, 0, 8, 64).unwrap();
    let ratio = bank.report.compression_ratio_x100 as f64 / 100.0;
    println!(
        "[Phase 28] FormulaBank lobe ({} blocks, {} weights): raw E8(0.375 b/w)={} B -> compressed={} B ({:.2}x), zero_ssd_bypass={}/{}",
        bank.report.block_count,
        bank.report.total_weights,
        bank.report.raw_e8_bytes,
        bank.report.compressed_bank_bytes,
        ratio,
        bank.report.zero_ssd_bypass_blocks,
        bank.report.block_count
    );
    assert!(
        bank.report.compression_ratio_x100 >= 1000,
        "expected >= 10x live compression over 0.375 b/w E8, got {ratio:.2}x"
    );
    assert!(
        bank.report.zero_ssd_bypass_blocks == block_count / 2,
        "expected exactly half ({}) zero-SSD bypassed and half retaining certified sparse residuals, got {}",
        block_count / 2,
        bank.report.zero_ssd_bypass_blocks
    );
    assert!(
        bank.report.total_residual_entries_after_prune > 0
            && bank.report.total_residual_entries_after_prune
                < bank.report.total_residual_entries_before_prune,
        "expected sleep pruning to drop sub-margin residuals while keeping large outliers"
    );

    // 3. Exact LobeMetaFormula wire decode + standalone FormulaSlab `.wfmb` wire round-trip + XOR lossless
    let (meta_u, deltas_u) = unpack_lobe_wire(&bank.lobe.wire_bytes).unwrap();
    for (i, slab) in bank.slabs.iter().enumerate() {
        let dec = decode_lobe_meta(&meta_u, &deltas_u[i]).unwrap();
        assert_eq!(expand_wht(&dec), expand_wht(&slab.wht));
        let wire = slab.to_wire_bytes();
        let rt = FormulaSlab::from_wire_bytes(&wire).unwrap();
        assert_eq!(rt, *slab);
    }

    // Exact lossless block with sparse residual: additive + bitwise-XOR + negative tamper rejection
    let x: Vec<i32> = (0..n).map(|j| ((j as i32 * 5) % 17) - 8).collect();
    let lossless_slab = FormulaSlab::fit_lossless(1, &blocks[1], n, n, 16, 0).unwrap();
    lossless_slab.verify_exact_on_input(&blocks[1], &x).unwrap();
    let xor_res = lossless_slab.fit_xor_residual(&blocks[1]).unwrap();
    assert_eq!(lossless_slab.reconstruct_xor(&xor_res).unwrap(), blocks[1]);

    // Negative check 1: tampered compressed residual bytes MUST be rejected
    let mut tampered = lossless_slab.clone();
    tampered.residual.indices.low_data[0] ^= 0x01;
    assert!(matches!(
        tampered.eval_dual(&x),
        Err(FormulaError::ChecksumMismatch { .. })
    ));

    // Negative check 2: mismatched residual (valid checksum, wrong content) MUST be rejected by exact verifier
    let mut wrong_slab = FormulaSlab::fit_lossless(2, &blocks[0], n, n, 16, 0).unwrap();
    let wrong_entries = vec![SparseEntry { row: 0, col: 0, val: 77 }];
    wrong_slab.residual = wrela_flash::formula_codec::CompressedResidual::encode(n, n, &wrong_entries).unwrap();
    wrong_slab.defect_mask = 1;
    wrong_slab.slab_checksum = wrong_slab.compute_checksum();
    assert!(matches!(
        wrong_slab.verify_exact_on_input(&blocks[0], &x),
        Err(FormulaError::ResidualMismatch { .. })
    ));

    // Negative check 3: oversized sleep pruning violating RobustnessCert L1 margin MUST be rejected
    let bad_drop = vec![SparseEntry { row: 3, col: 7, val: 12 }];
    assert!(matches!(
        check_sleep_distill_cert(n, &bad_drop, 8, 64),
        Err(FormulaError::SleepPruningMarginExceeded { .. })
    ));

    // 4. Zero-SSD bypass check on clean block (`defect_mask == 0`)
    let clean_slab = &bank.slabs[0];
    assert_eq!(clean_slab.defect_mask, 0);
    let (y_bypass, bypassed) = clean_slab.eval_dual(&x).unwrap();
    assert!(bypassed, "clean block with defect_mask == 0 MUST bypass SSD residual decode");
    let y_dense_clean = matmul_dense_int(&blocks[0], n, n, &x).unwrap();
    assert_eq!(y_bypass, y_dense_clean);

    // 5. CPU zero-alloc dual-space WHT vs dense expansion + matmul (exact bit-for-bit parity + >> 5x speedup)
    let iters = 2000usize;
    let mut xhat_buf = vec![0i64; n];
    let mut yhat_buf = vec![0i64; n];
    let t_cpu_dual = Instant::now();
    let mut cpu_dual_acc = 0i64;
    for _ in 0..iters {
        eval_wht_dual_into(&clean_slab.wht, &x, &mut xhat_buf, &mut yhat_buf).unwrap();
        cpu_dual_acc = cpu_dual_acc.wrapping_add(yhat_buf[0]);
    }
    let cpu_dual_us = t_cpu_dual.elapsed().as_micros() as u64;

    let t_cpu_dense = Instant::now();
    let mut cpu_dense_acc = 0i64;
    for _ in 0..iters {
        let y = matmul_dense_int(&blocks[0], n, n, &x).unwrap();
        cpu_dense_acc = cpu_dense_acc.wrapping_add(y[0]);
    }
    let cpu_dense_us = t_cpu_dense.elapsed().as_micros() as u64;
    assert_eq!(cpu_dual_acc, cpu_dense_acc);
    let cpu_speedup = cpu_dense_us as f64 / cpu_dual_us.max(1) as f64;
    println!(
        "[Phase 28] CPU zero-alloc dual-space WHT vs dense (256x256 x {iters}): dual={cpu_dual_us} us vs dense={cpu_dense_us} us ({cpu_speedup:.2}x)"
    );
    assert!(
        cpu_speedup >= 5.0,
        "expected >= 5x CPU dual-space WHT speedup, got {cpu_speedup:.2}x"
    );

    // 6. Real Apple M4 Metal WebGPU dual-space WHT + factored TT shaders vs dense matmul!
    let ctx = GpuContext::acquire().expect("real WebGPU Metal adapter required");
    let batch_size: u32 = 1024;
    let repeats: u32 = 16;
    let mut x_batch = vec![0i32; (batch_size as usize) * n];
    for b in 0..batch_size as usize {
        for j in 0..n {
            x_batch[b * n + j] = (((b * 13 + j * 5) % 17) as i32) - 8;
        }
    }

    let gpu_terms: Vec<GpuWhtTerm> = lossless_slab
        .wht
        .terms
        .iter()
        .map(|t| GpuWhtTerm {
            u: t.u,
            v: t.v,
            coeff: t.coeff,
            _pad: 0,
        })
        .collect();
    let decoded_res = lossless_slab.residual.decode().unwrap();
    let gpu_res: Vec<GpuSparseEntry> = decoded_res
        .iter()
        .map(|e| GpuSparseEntry {
            row: e.row as u32,
            col: e.col as u32,
            val: e.val,
            _pad: 0,
        })
        .collect();

    // Warm up GPU P-state, then take median of 3 runs so WHT dual and dense are compared at matched GPU clocks
    let _ = gpu_eval_dense_matmul(&ctx, n as u32, &blocks[1], &x_batch, batch_size, repeats).unwrap();
    let mut wht_times = [0u64; 3];
    let mut dense_times = [0u64; 3];
    let mut y_wht_gpu = Vec::new();
    let mut y_dense_gpu = Vec::new();
    for trial in 0..3 {
        let (yw, tw) = gpu_eval_wht_dual(
            &ctx,
            n as u32,
            &x_batch,
            batch_size,
            &gpu_terms,
            &gpu_res,
            1,
            repeats,
        )
        .unwrap();
        let (yd, td) =
            gpu_eval_dense_matmul(&ctx, n as u32, &blocks[1], &x_batch, batch_size, repeats)
                .unwrap();
        y_wht_gpu = yw;
        y_dense_gpu = yd;
        wht_times[trial] = tw;
        dense_times[trial] = td;
    }
    wht_times.sort_unstable();
    dense_times.sort_unstable();
    let gpu_wht_us = wht_times[1];
    let gpu_dense_us = dense_times[1];

    // Verify 3-way bit-exact parity: Metal WHT dual == Metal dense == CPU dual-space!
    assert_eq!(y_wht_gpu, y_dense_gpu);
    let (y_cpu0, _) = lossless_slab.eval_dual(&x_batch[0..n]).unwrap();
    let y_cpu0_i32: Vec<i32> = y_cpu0.iter().map(|&v| v as i32).collect();
    assert_eq!(&y_wht_gpu[0..n], &y_cpu0_i32[..]);

    let gpu_wht_speedup = gpu_dense_us as f64 / gpu_wht_us.max(1) as f64;
    println!(
        "[Phase 28] Metal {} ({}) dual-space WHT vs dense (256x256, batch={batch_size}x{repeats}): dual={gpu_wht_us} us vs dense={gpu_dense_us} us ({gpu_wht_speedup:.2}x)",
        ctx.info.name, ctx.info.backend
    );
    assert!(
        gpu_wht_speedup >= 5.0,
        "expected >= 5x Metal GPU dual-space WHT speedup, got {gpu_wht_speedup:.2}x"
    );

    // Also verify factored rank-4 Tensor-Train on Metal GPU bit-exact vs CPU & dense!
    let mut tt_mat = vec![0i32; n * n];
    for i in 0..n {
        for j in 0..n {
            let v0 = ((i as i32 % 5) - 2) * 2 * ((j as i32 % 7) - 3);
            let v1 = ((i as i32 % 3) - 1) * (-2) * ((j as i32 % 4) - 2);
            tt_mat[i * n + j] = v0 + v1;
        }
    }
    let tt = fit_tt_int(&tt_mat, n, n, 4).unwrap();
    let tt_exp = expand_tt(&tt);
    let (y_tt_gpu, gpu_tt_us) = gpu_eval_tt_factored(
        &ctx,
        n as u32,
        tt.rank1 as u32,
        tt.rank2 as u32,
        &tt.u_core,
        &tt.g_core,
        &tt.v_core,
        &x_batch,
        batch_size,
        repeats,
    )
    .unwrap();
    let (y_tt_dense_gpu, gpu_tt_dense_us) =
        gpu_eval_dense_matmul(&ctx, n as u32, &tt_exp, &x_batch, batch_size, repeats).unwrap();
    assert_eq!(y_tt_gpu, y_tt_dense_gpu);
    let y_tt_cpu0: Vec<i32> = eval_tt_factored(&tt, &x_batch[0..n])
        .unwrap()
        .into_iter()
        .map(|v| v as i32)
        .collect();
    assert_eq!(&y_tt_gpu[0..n], &y_tt_cpu0[..]);
    println!(
        "[Phase 28] Metal {} factored TT (rank={}) vs dense: tt={gpu_tt_us} us vs dense={gpu_tt_dense_us} us ({:.2}x)",
        ctx.info.name,
        tt.rank1,
        gpu_tt_dense_us as f64 / gpu_tt_us.max(1) as f64
    );
}

#[test]
fn phase28_declarative_cartridge_and_simworld_formula_slab() {
    let root = repo_root();
    let tmp_dir = std::env::temp_dir().join(format!(
        "wrela_phase28_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Helper: run `wrela tune --strict-prod`, then `wrela build --strict-prod --trace <tr> --target both`,
    // then verify bit-exact `AuditWasm == AuditWGSL` parity on real Apple M4 Metal across 4 ticks!
    let verify_strict_prod_and_metal = |label: &str, src_path: &std::path::Path| -> (u64, u64, usize, usize, u64) {
        let opt_wasm = tmp_dir.join(format!("{label}_opt.wasm"));
        let tune_out = Command::new(wrela_bin())
            .current_dir(&root)
            .args([
                "tune",
                src_path.to_str().unwrap(),
                "--strict-prod",
                "--out",
                opt_wasm.to_str().unwrap(),
            ])
            .output()
            .expect("run wrela tune --strict-prod");
        assert!(
            tune_out.status.success(),
            "wrela tune ({label}) failed: stdout={} stderr={}",
            String::from_utf8_lossy(&tune_out.stdout),
            String::from_utf8_lossy(&tune_out.stderr)
        );
        let tune_js: serde_json::Value = serde_json::from_slice(&tune_out.stdout).unwrap();
        assert_eq!(tune_js["bit_exact_verified"], true);
        let dev_fuel = tune_js["dev_baseline"]["total_fuel"].as_u64().unwrap();
        let opt_fuel = tune_js["winner"]["metrics"]["total_fuel"].as_u64().unwrap();
        let opt_trace = tune_js["winner"]["trace"].as_str().unwrap().to_string();
        assert!(
            opt_fuel < dev_fuel,
            "{label} --strict-prod must reduce fuel: dev={dev_fuel} opt={opt_fuel}"
        );

        let prod_wasm_path = tmp_dir.join(format!("{label}_prod.wasm"));
        let prod_wgsl_path = tmp_dir.join(format!("{label}_prod.wgsl"));
        let build_out = Command::new(wrela_bin())
            .current_dir(&root)
            .args([
                "build",
                src_path.to_str().unwrap(),
                "--strict-prod",
                "--trace",
                &opt_trace,
                "--target",
                "both",
                "--out",
                prod_wasm_path.to_str().unwrap(),
                "--wgsl-out",
                prod_wgsl_path.to_str().unwrap(),
            ])
            .output()
            .expect("run wrela build --strict-prod --target both");
        assert!(
            build_out.status.success(),
            "wrela build ({label}) failed: stdout={} stderr={}",
            String::from_utf8_lossy(&build_out.stdout),
            String::from_utf8_lossy(&build_out.stderr)
        );
        let build_js: serde_json::Value = serde_json::from_slice(&build_out.stdout).unwrap();
        assert_eq!(build_js["ok"], true);
        assert_eq!(build_js["mode"], "optimized");
        assert_eq!(build_js["zero_float_certified"], true);

        let lay = MemoryLayout {
            state_bytes: build_js["layout"]["stateBytes"].as_u64().unwrap() as usize,
            input_bytes: build_js["layout"]["inputBytes"].as_u64().unwrap() as usize,
            table_bytes: build_js["layout"]["tableBytes"].as_u64().unwrap() as usize,
            output_bytes: build_js["layout"]["outputBytes"].as_u64().unwrap() as usize,
            eval_bytes: build_js["layout"]["evalBytes"].as_u64().unwrap() as usize,
            scratch_bytes: build_js["layout"]["scratchBytes"].as_u64().unwrap() as usize,
            max_ast_nodes: 16384,
        };
        let prod_wasm = std::fs::read(&prod_wasm_path).unwrap();
        let prod_wgsl = std::fs::read_to_string(&prod_wgsl_path).unwrap();

        let host = WrelaHost::new(HostConfig {
            max_instances: 4,
            max_memory_bytes: (lay.wasm_pages() * WASM_PAGE_BYTES).max(WASM_PAGE_BYTES),
            ..HostConfig::default()
        })
        .unwrap();
        let module = host.compile(&prod_wasm).unwrap();
        let mut inst = module.instantiate_with_layout(lay).unwrap();
        inst.call_zero_args("init_world", 10_000_000).unwrap();
        let init_state = inst.state().to_vec();
        for _ in 0..4 {
            inst.call_zero_args("step_world", 10_000_000).unwrap();
        }
        let wasm_hash = inst.state_hash();

        let mut gpu_host = WrelaGpuHost::new(&prod_wgsl, lay, inst.table())
            .expect("Apple Metal WrelaGpuHost required");
        gpu_host.write_state(&init_state);
        let zero_in = vec![0u8; lay.input_bytes];
        let gpu_run = gpu_host.step_ticks(&zero_in, 4).unwrap();
        assert_eq!(
            wasm_hash, gpu_run.state_hash,
            "{label} MUST have bit-exact AuditWasm == AuditWGSL stateHash!"
        );
        println!(
            "[Phase 28] {label}: dev_fuel={dev_fuel} -> prod_fuel={opt_fuel} ({:.2}x), wasm={} B, wgsl={} B, stateHash={:016x} (Wasm == Metal exact)",
            dev_fuel as f64 / opt_fuel.max(1) as f64,
            prod_wasm.len(),
            prod_wgsl.len(),
            wasm_hash
        );
        (dev_fuel, opt_fuel, prod_wasm.len(), prod_wgsl.len(), wasm_hash)
    };

    // 1. Verify `phase28_formula_bank_bench.Wrela` under `--strict-prod --target both` + Metal parity
    let bench_path = root.join("cartridges/bench_v2/phase28_formula_bank_bench.Wrela");
    let _ = verify_strict_prod_and_metal("phase28_formula_bank_bench", &bench_path);

    // 2. Run 10,000-seed `wrela test` DST on `phase28_formula_bank_bench.Wrela`
    let dst_out = Command::new(wrela_bin())
        .current_dir(&root)
        .args([
            "test",
            "cartridges/bench_v2/phase28_formula_bank_bench.Wrela",
            "--seeds",
            "10000",
            "--ticks",
            "16",
        ])
        .output()
        .expect("run wrela test");
    assert!(
        dst_out.status.success(),
        "wrela test failed: stdout={} stderr={}",
        String::from_utf8_lossy(&dst_out.stdout),
        String::from_utf8_lossy(&dst_out.stderr)
    );
    let dst_stdout = String::from_utf8_lossy(&dst_out.stdout);
    println!("[Phase 28] 10k-seed DST: {}", dst_stdout.trim());
    let dst_js: serde_json::Value = serde_json::from_slice(&dst_out.stdout).unwrap();
    assert_eq!(dst_js["ok"], true);
    assert_eq!(dst_js["seeds"], 10000);
    assert_eq!(dst_js["failures"].as_array().unwrap().len(), 0);
    assert_eq!(dst_js["eval_state_hash_mutations"], 0);

    // 3. Verify `SimWorld.Wrela` optionally targeting `formula_slab` compiles `--strict-prod --target both` + Metal parity!
    let sim_src = std::fs::read_to_string(root.join("crates/wrela-cli/tests/fixtures/phase27/SimWorld.Wrela")).unwrap();
    let sim_formula_src = sim_src.replace(
        "cold_bank : flash_slab(64KB, lru: 128KB, delay: 16) @deep;",
        "cold_bank : formula_slab(basis: wht16_tt4, meta: lobe, lru: 8MB, delay: 16) @deep;",
    );
    assert_ne!(sim_src, sim_formula_src);
    let sim_formula_path = tmp_dir.join("SimWorld_formula_slab.Wrela");
    std::fs::write(&sim_formula_path, &sim_formula_src).unwrap();
    let _ = verify_strict_prod_and_metal("SimWorld_formula_slab", &sim_formula_path);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
