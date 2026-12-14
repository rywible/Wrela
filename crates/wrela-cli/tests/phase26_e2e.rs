//! Phase 26 End-to-End Verification Suite:
//! Declarative Browser `SeedBundle` Lowering (`lowerBundle`), Declarative Proof-Carrying
//! Gödel Machine (`godel_propose_decl_swap`), Declarative Standard Library (`cartridges/std/`),
//! and 8 Declarative Benchmark Cartridge Ports (`cartridges/bench_v2/`).
//!
//! Exit gates verified:
//! 1. All 5 declarative standard library modules (`geometry.Wrela`, `lattice.Wrela`,
//!    `cortex.Wrela`, `physics.Wrela`, `dst_v2.Wrela`) compile cleanly via
//!    `wrela build --target both` (emitting both `AuditWasm` and zero-float `AuditWGSL`).
//! 2. All 8 benchmark ports in `cartridges/bench_v2/` strictly use `<= 30%` of the
//!    lines of their imperative counterparts in `cartridges/bench/`, pass automatic
//!    `wrela tune --strict-prod` with genuine fuel reduction (7/8 with zero manual hints,
//!    plus `phase19_landauer_godel_v2` carrying a mutable `tune` block for Gödel swap tests),
//!    pass real Apple Metal WebGPU parity (`wrela bench --gpu`: `parity_exact == true`),
//!    and pass multi-core DST (`wrela test`, including 100,000 seeds on the flagship
//!    Phase 19 Gödel world and 10,000 seeds across every other ported benchmark with
//!    zero law failures and zero eval state mutations).
//! 3. Declarative browser `SeedBundle` (`wrela_web::build_declarative_seed_bundle`):
//!    builds a real `< 2 MB` gzipped `SeedBundle` with compiled `AuditWasm` + `AuditWGSL`
//!    and HyperNova IVC receipt verified by Lean's `wrela-oracle lower-bundle`, AND
//!    rejects an oversized bundle exceeding its declared compile-time budget.
//! 4. Live declarative Proof-Carrying Gödel Machine (`wrela_host::WrelaInstance::godel_propose_decl_swap`):
//!    accepts a certified live `step` + `tune` + RVSDG optimization swap with strict fuel
//!    reduction while preserving `MemoryLayout`, `law_energy_conserved`, and live `state_hash`
//!    verbatim across the atomic hot-swap — AND rejects a hostile mutation that weakens
//!    `law energy_conserved` while leaving live state 100% untouched!

use std::path::PathBuf;
use std::process::Command;
use wrela_host::{HostConfig, LayerAConfig, MemoryLayout, WrelaHost, WASM_PAGE_BYTES};
use wrela_ivc::{prove_ivc_lineage, wrela_step_hash_fn, wrela_step_state_fn, TickTransition};
use wrela_web::{
    build_declarative_seed_bundle, GenomeMotifsSection, PrimerScrollsSection, SdfRoomSpec,
    SeedBundle, SEED_BUNDLE_MAX_TOTAL_GZ_BYTES,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn oracle_bin() -> PathBuf {
    repo_root().join("spec/.lake/build/bin/wrela-oracle")
}

fn wrela_bin() -> &'static str {
    env!("CARGO_BIN_EXE_wrela")
}

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wrela_phase26_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn phase26_declarative_stdlib_modules_compile_dual_target() {
    let root = repo_root();
    let dir = tmp_dir("stdlib");
    let modules = [
        "cartridges/std/geometry.Wrela",
        "cartridges/std/lattice.Wrela",
        "cartridges/std/cortex.Wrela",
        "cartridges/std/physics.Wrela",
        "cartridges/std/dst_v2.Wrela",
    ];
    for (idx, rel) in modules.iter().enumerate() {
        let src = root.join(rel);
        let out_wasm = dir.join(format!("std_{idx}.wasm"));
        let out_wgsl = dir.join(format!("std_{idx}.wgsl"));
        let out = Command::new(wrela_bin())
            .args([
                "build",
                src.to_str().unwrap(),
                "--target",
                "both",
                "--out",
                out_wasm.to_str().unwrap(),
                "--wgsl-out",
                out_wgsl.to_str().unwrap(),
            ])
            .output()
            .expect("wrela build stdlib");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "stdlib {rel} build failed: stdout={stdout} stderr={stderr}"
        );
        let json: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap();
        assert_eq!(json["ok"], true, "{rel}: {json}");
        assert_eq!(json["zero_float_certified"], true, "{rel}: {json}");
        assert!(out_wasm.exists() && std::fs::metadata(&out_wasm).unwrap().len() > 32);
        assert!(out_wgsl.exists() && std::fs::metadata(&out_wgsl).unwrap().len() > 256);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase26_eight_declarative_benchmarks_loc_tune_gpu_parity_and_100k_dst() {
    let root = repo_root();
    let dir = tmp_dir("bench_v2");
    let pairs: &[(&str, &str, u64)] = &[
        (
            "cartridges/bench/sdf_march_bench.Wrela",
            "cartridges/bench_v2/sdf_march_v2.Wrela",
            10_000,
        ),
        (
            "cartridges/bench/e8_snap_bench.Wrela",
            "cartridges/bench_v2/e8_snap_v2.Wrela",
            10_000,
        ),
        (
            "cartridges/bench/sparse_dot_bench.Wrela",
            "cartridges/bench_v2/sparse_dot_v2.Wrela",
            10_000,
        ),
        (
            "cartridges/bench/tier_l_bench.Wrela",
            "cartridges/bench_v2/tier_l_v2.Wrela",
            10_000,
        ),
        (
            "cartridges/bench/phase10_geometry_bench.Wrela",
            "cartridges/bench_v2/phase10_geometry_v2.Wrela",
            10_000,
        ),
        (
            "cartridges/bench/phase15_lightcone_distill_bench.Wrela",
            "cartridges/bench_v2/phase15_lightcone_v2.Wrela",
            10_000,
        ),
        (
            "cartridges/bench/phase18_sheaf_mera_bench.Wrela",
            "cartridges/bench_v2/phase18_sheaf_mera_v2.Wrela",
            10_000,
        ),
        (
            "cartridges/bench/phase19_landauer_godel_bench.Wrela",
            "cartridges/bench_v2/phase19_landauer_godel_v2.Wrela",
            100_000,
        ),
    ];

    let mut total_imp_loc = 0usize;
    let mut total_decl_loc = 0usize;

    for (idx, (imp_rel, decl_rel, dst_seeds)) in pairs.iter().enumerate() {
        let imp_path = root.join(imp_rel);
        let decl_path = root.join(decl_rel);

        // 1. Strict <= 30% LOC reduction check.
        let imp_loc = std::fs::read_to_string(&imp_path).unwrap().lines().count();
        let decl_loc = std::fs::read_to_string(&decl_path).unwrap().lines().count();
        let pct = (decl_loc as f64) * 100.0 / (imp_loc as f64);
        assert!(
            pct <= 30.0,
            "{decl_rel} has {decl_loc}/{imp_loc} LOC ({pct:.1}%) > 30% cap!"
        );
        total_imp_loc += imp_loc;
        total_decl_loc += decl_loc;

        // 2. Automatic `wrela tune --strict-prod` (genuinely optimizes & reduces fuel).
        let out_wasm = dir.join(format!("b_{idx}_opt.wasm"));
        let tune_out = Command::new(wrela_bin())
            .args([
                "tune",
                decl_path.to_str().unwrap(),
                "--strict-prod",
                "--top-k",
                "16",
                "--repeats",
                "1",
                "--out",
                out_wasm.to_str().unwrap(),
            ])
            .output()
            .expect("wrela tune");
        let tune_stdout = String::from_utf8_lossy(&tune_out.stdout);
        let tune_stderr = String::from_utf8_lossy(&tune_out.stderr);
        assert!(
            tune_out.status.success(),
            "tune --strict-prod failed on {decl_rel}: stdout={tune_stdout} stderr={tune_stderr}"
        );
        let tune_json: serde_json::Value = serde_json::from_str(tune_stdout.trim()).unwrap();
        assert_eq!(tune_json["bit_exact_verified"], true, "{decl_rel}: {tune_json}");
        let base_fuel = tune_json["dev_baseline"]["total_fuel"].as_u64().unwrap();
        let opt_fuel = tune_json["winner"]["metrics"]["total_fuel"].as_u64().unwrap();
        assert!(
            opt_fuel < base_fuel,
            "{decl_rel} expected strict fuel win, got opt={opt_fuel} vs base={base_fuel}"
        );

        // 3. Real Apple Metal WebGPU parity (`wrela bench --gpu`: AuditWasm == AuditWGSL).
        let gpu_out = Command::new(wrela_bin())
            .args(["bench", decl_path.to_str().unwrap(), "--gpu"])
            .output()
            .expect("wrela bench --gpu");
        let gpu_stdout = String::from_utf8_lossy(&gpu_out.stdout);
        let gpu_stderr = String::from_utf8_lossy(&gpu_out.stderr);
        assert!(
            gpu_out.status.success(),
            "bench --gpu failed on {decl_rel}: stdout={gpu_stdout} stderr={gpu_stderr}"
        );
        let gpu_json: serde_json::Value = serde_json::from_str(gpu_stdout.trim()).unwrap();
        assert_eq!(gpu_json["ok"], true, "{decl_rel}: {gpu_json}");
        assert_eq!(gpu_json["parity_exact"], true, "{decl_rel}: {gpu_json}");

        // 4. Multi-core DST spray (`wrela test`) checking `law_*` invariants & non-interference.
        let test_out = Command::new(wrela_bin())
            .args([
                "test",
                decl_path.to_str().unwrap(),
                "--seeds",
                &dst_seeds.to_string(),
                "--ticks",
                "2",
            ])
            .output()
            .expect("wrela test");
        let test_stdout = String::from_utf8_lossy(&test_out.stdout);
        let test_stderr = String::from_utf8_lossy(&test_out.stderr);
        assert!(
            test_out.status.success(),
            "wrela test ({dst_seeds} seeds) failed on {decl_rel}: stdout={test_stdout} stderr={test_stderr}"
        );
        let test_json: serde_json::Value = serde_json::from_str(test_stdout.trim()).unwrap();
        assert_eq!(test_json["ok"], true, "{decl_rel}: {test_json}");
        assert_eq!(test_json["total_runs"], *dst_seeds, "{decl_rel}: {test_json}");
        assert_eq!(test_json["eval_state_hash_mutations"], 0, "{decl_rel}: {test_json}");
        assert!(
            test_json["eval_probes_executed"].as_u64().unwrap() >= *dst_seeds,
            "{decl_rel}: expected >= {dst_seeds} law probes, got {test_json}"
        );
    }

    let avg_pct = (total_decl_loc as f64) * 100.0 / (total_imp_loc as f64);
    assert!(
        avg_pct <= 20.0,
        "expected <= 20% average LOC across 8 benchmarks, got {total_decl_loc}/{total_imp_loc} ({avg_pct:.1}%)"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase26_declarative_seed_bundle_under_2mb_and_oversized_rejection() {
    let root = repo_root();
    let dir = tmp_dir("seed_bundle");
    let oracle = oracle_bin();
    let src = root.join("cartridges/bench_v2/phase19_landauer_godel_v2.Wrela");

    // 1. Positive test: real declarative SeedBundle with compiled AuditWasm + AuditWGSL + IVC receipt.
    let mut cur_st = 7u32;
    let mut cur_h = 11u32;
    let mut transitions = Vec::new();
    for tick in 0..8u32 {
        let inp = tick.wrapping_mul(17).wrapping_add(3);
        let next_st = wrela_step_state_fn(cur_st, inp);
        let next_h = wrela_step_hash_fn(cur_h, next_st);
        transitions.push(TickTransition {
            tick,
            prev_state: cur_st,
            input_word: inp,
            prev_hash: cur_h,
            next_state: next_st,
            next_hash: next_h,
        });
        cur_st = next_st;
        cur_h = next_h;
    }
    let ivc_receipt = prove_ivc_lineage(7, 11, &transitions).unwrap();

    let (bundle, manifest, size_report) = build_declarative_seed_bundle(
        &oracle,
        &src,
        None,
        false,
        SdfRoomSpec::default(),
        GenomeMotifsSection {
            genome_seed_bytes: (0..2048u32).map(|i| (i & 255) as u8).collect(),
            e8_motif_seeds: vec![[2, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]],
        },
        PrimerScrollsSection {
            primer_scrolls: vec![(0..1024u32).map(|i| i % 256).collect()],
        },
        "0123456789abcdef",
        Some(ivc_receipt),
    )
    .expect("declarative SeedBundle build must succeed");

    assert_eq!(manifest.bundle_name, "godel_seed");
    assert_eq!(manifest.world_name, "Phase19LandauerGodelV2");
    assert_eq!(manifest.budget_bytes, SEED_BUNDLE_MAX_TOTAL_GZ_BYTES);
    assert!(manifest.bundle_bytes <= manifest.budget_bytes);
    assert_eq!(manifest.bundle_bytes, size_report.total_bundle_gz_bytes);
    assert!(size_report.within_all_budgets);
    assert!(manifest.opfs_streams.iter().any(|s| s.name == "state.bin"));
    assert!(manifest.opfs_streams.iter().any(|s| s.name == "lineage.ivc"));
    assert!(bundle.runtime_and_sdf.runtime_wasm_bytes.starts_with(b"\0asm"));
    assert!(bundle.runtime_and_sdf.runtime_wgsl_source.contains("fn wrela_entry()"));

    let gz = bundle.to_gzip_bytes().unwrap();
    let roundtrip = SeedBundle::from_gzip_bytes(&gz).unwrap();
    assert_eq!(roundtrip, bundle);

    // 2. Negative test: declarative world with `budget: 1 KB;` whose real gzipped SeedBundle
    //    exceeds 1 KB MUST be rejected at compile time by Lean's `lowerBundle`!
    let tight_src = dir.join("tight_budget.Wrela");
    std::fs::write(
        &tight_src,
        r#"world TightBudgetWorld {
  index Cell = fin(4);
  clock tick = @1x;
  field heat[Cell] : i32 = 5;
  dynamics d @tick (locality: 0, rewind: landauer) {
    for c: Cell { shear heat[c] += 1; }
  }
  bundle tiny_seed {
    budget: 1 KB;
    grow: 10s @tick;
    primer: "primers/tiny.bin";
    lineage_proof: ivc_hypernova(every: 10);
    seed_url: hex16;
  }
}
"#,
    )
    .unwrap();
    let err = build_declarative_seed_bundle(
        &oracle,
        &tight_src,
        None,
        false,
        SdfRoomSpec::default(),
        GenomeMotifsSection {
            genome_seed_bytes: (0..4096u32).map(|i| ((i * 131 + 17) & 0xff) as u8).collect(),
            e8_motif_seeds: vec![],
        },
        PrimerScrollsSection {
            primer_scrolls: vec![],
        },
        "0123456789abcdef",
        None,
    )
    .expect_err("oversized declarative SeedBundle MUST be rejected at compile time by Lean lowerBundle");
    let err_msg = err.to_string();
    assert!(
        err_msg.contains("lower-bundle") || err_msg.contains("rejected"),
        "expected Lean lowerBundle rejection, got: {err_msg}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase26_live_declarative_godel_swap_accepts_certified_and_rejects_hostile_law() {
    let root = repo_root();
    let dir = tmp_dir("decl_godel");
    let oracle = oracle_bin();
    let cur_src = root.join("cartridges/bench_v2/phase19_landauer_godel_v2.Wrela");

    // 1. Compile current world (`dev` baseline) and instantiate live WrelaInstance.
    let base_wasm_path = dir.join("base.wasm");
    let base_wgsl_path = dir.join("base.wgsl");
    let build_out = Command::new(&oracle)
        .args([
            "compile",
            "--source",
            cur_src.to_str().unwrap(),
            "--target",
            "both",
            "--out",
            base_wasm_path.to_str().unwrap(),
            "--wgsl-out",
            base_wgsl_path.to_str().unwrap(),
        ])
        .output()
        .expect("oracle compile base");
    let build_stdout = String::from_utf8_lossy(&build_out.stdout);
    assert!(build_out.status.success(), "base compile failed: {build_stdout}");
    let bj: serde_json::Value = serde_json::from_str(build_stdout.trim()).unwrap();
    let lay = MemoryLayout {
        state_bytes: bj["layout"]["stateBytes"].as_u64().unwrap() as usize,
        input_bytes: bj["layout"]["inputBytes"].as_u64().unwrap() as usize,
        table_bytes: bj["layout"]["tableBytes"].as_u64().unwrap() as usize,
        output_bytes: bj["layout"]["outputBytes"].as_u64().unwrap() as usize,
        eval_bytes: bj["layout"]["evalBytes"].as_u64().unwrap() as usize,
        scratch_bytes: bj["layout"]["scratchBytes"].as_u64().unwrap() as usize,
        max_ast_nodes: 16384,
    };
    let base_wasm = std::fs::read(&base_wasm_path).unwrap();
    let host = WrelaHost::new(HostConfig {
        max_instances: 4,
        max_memory_bytes: (lay.wasm_pages() * WASM_PAGE_BYTES).max(WASM_PAGE_BYTES),
        ..HostConfig::default()
    })
    .unwrap();
    let module = host.compile(&base_wasm).unwrap();
    let mut inst = module.instantiate_with_layout(lay).unwrap();
    inst.call_zero_args("init_world", 1_000_000).unwrap();
    for _ in 0..4 {
        inst.call_zero_args("step_world", 1_000_000).unwrap();
    }
    let live_hash_before = inst.state_hash();
    let law_before = inst.call_zero_args("law_energy_conserved", 1_000_000).unwrap();
    assert_eq!(law_before.return_val, Some(wrela_host::ReturnVal::I32(1)));
    assert_eq!(inst.state_hash(), live_hash_before);

    // 2. Discover a certified RVSDG optimization trace via `wrela tune --strict-prod`
    //    for a live declarative candidate that updates `tune` (and preserves every `law`).
    let cand_ok_src = dir.join("cand_ok.Wrela");
    let cur_text = std::fs::read_to_string(&cur_src).unwrap();
    let cand_ok_text = cur_text.replace("stoke(32)", "stoke(64)");
    std::fs::write(&cand_ok_src, &cand_ok_text).unwrap();

    let tune_wasm = dir.join("tuned_tmp.wasm");
    let tune_out = Command::new(wrela_bin())
        .args([
            "tune",
            cand_ok_src.to_str().unwrap(),
            "--strict-prod",
            "--top-k",
            "16",
            "--repeats",
            "1",
            "--out",
            tune_wasm.to_str().unwrap(),
        ])
        .output()
        .expect("wrela tune cand_ok");
    let tune_stdout = String::from_utf8_lossy(&tune_out.stdout);
    assert!(tune_out.status.success(), "tune cand_ok failed: {tune_stdout}");
    let tj: serde_json::Value = serde_json::from_str(tune_stdout.trim()).unwrap();
    let certified_trace = tj["winner"]["trace"].as_str().unwrap().to_string();
    assert!(!certified_trace.is_empty(), "expected non-empty certified trace");

    let bench_inputs = vec![vec![0u8; lay.input_bytes], vec![7u8; lay.input_bytes]];
    let layer_a = LayerAConfig {
        floor_guard_fn: String::new(),
        entry_fn: "step_world".to_string(),
        energy_fn: String::new(),
        max_erased_bits: 0,
    };

    // 3. Negative test FIRST: hostile candidate attempting to weaken `law energy_conserved`
    //    MUST be rejected by Lean `declGodelSwitchCheck`, leaving live instance untouched!
    let cand_hostile_src = dir.join("cand_hostile_law.Wrela");
    let hostile_text = cur_text.replace(
        "reduce(+, 0, for c: Cell => energy[c]) == 64;",
        "1 == 1;",
    );
    assert_ne!(hostile_text, cur_text);
    std::fs::write(&cand_hostile_src, &hostile_text).unwrap();

    let hostile_res = inst.godel_propose_decl_swap(
        &oracle,
        &cur_src,
        &cand_hostile_src,
        Some(&certified_trace),
        true,
        &layer_a,
        "step_world",
        &["law_energy_conserved"],
        &bench_inputs,
        true,
        1_000_000,
    );
    assert!(
        hostile_res.is_err(),
        "hostile law mutation MUST be rejected by Lean declGodelSwitchCheck!"
    );
    assert_eq!(
        inst.state_hash(),
        live_hash_before,
        "rejected hostile Gödel swap must leave live state 100% untouched"
    );

    // 4. Positive test: certified live declarative Gödel swap with `--strict-prod` trace
    //    MUST succeed, strictly reduce fuel, preserve live `state_hash` verbatim, and keep
    //    `law_energy_conserved == 1` across subsequent ticks!
    let swap_rep = inst
        .godel_propose_decl_swap(
            &oracle,
            &cur_src,
            &cand_ok_src,
            Some(&certified_trace),
            true,
            &layer_a,
            "step_world",
            &["law_energy_conserved"],
            &bench_inputs,
            true,
            1_000_000,
        )
        .expect("certified declarative Gödel swap must succeed");

    assert!(swap_rep.swapped, "expected atomic swap commit: {swap_rep:?}");
    assert_eq!(swap_rep.mode, "optimized");
    assert!(swap_rep.layout_preserved);
    assert!(swap_rep.laws_preserved);
    assert!(swap_rep.tune_only_mutation);
    assert!(swap_rep.wgsl_zero_float_audit);
    assert!(
        swap_rep.new_total_fuel < swap_rep.old_total_fuel,
        "expected strict fuel reduction: {swap_rep:?}"
    );
    assert_eq!(swap_rep.live_state_hash, live_hash_before);
    assert_eq!(inst.state_hash(), live_hash_before);

    // Execute post-swap live ticks and verify `law_energy_conserved` still holds with zero interference!
    for _ in 0..4 {
        inst.call_zero_args("step_world", 1_000_000).unwrap();
    }
    let post_hash = inst.state_hash();
    let law_after = inst.call_zero_args("law_energy_conserved", 1_000_000).unwrap();
    assert_eq!(law_after.return_val, Some(wrela_host::ReturnVal::I32(1)));
    assert_eq!(inst.state_hash(), post_hash);

    // 5. Second live Gödel self-modification: mutate a `step` body (`policy_score`: remove
    //    redundant ops directly in declarative source -> `tune_only_mutation == false`)
    //    while STILL preserving `MemoryLayout`, `law_energy_conserved`, and `state_hash`!
    let cand_step_src = dir.join("cand_step_mut.Wrela");
    let cand_step_text = cur_text.replace("(((x & 255) + 0) ^ 0)", "(x & 127)");
    assert_ne!(cand_step_text, cur_text);
    std::fs::write(&cand_step_src, &cand_step_text).unwrap();

    // Reset a fresh live baseline instance so the `step` mutation has strict fuel win over dev baseline.
    let mut inst2 = module.instantiate_with_layout(lay).unwrap();
    inst2.call_zero_args("init_world", 1_000_000).unwrap();
    for _ in 0..3 {
        inst2.call_zero_args("step_world", 1_000_000).unwrap();
    }
    let hash2_before = inst2.state_hash();
    let step_swap = inst2
        .godel_propose_decl_swap(
            &oracle,
            &cur_src,
            &cand_step_src,
            None,
            false,
            &layer_a,
            "step_world",
            &["law_energy_conserved"],
            &bench_inputs,
            false,
            1_000_000,
        )
        .expect("live declarative `step` mutation Gödel swap must succeed");
    assert!(step_swap.swapped, "expected step-mutation swap commit: {step_swap:?}");
    assert!(!step_swap.tune_only_mutation, "step mutation must report tune_only_mutation=false");
    assert!(step_swap.layout_preserved && step_swap.laws_preserved && step_swap.wgsl_zero_float_audit);
    assert!(step_swap.new_total_fuel < step_swap.old_total_fuel);
    assert_eq!(step_swap.live_state_hash, hash2_before);
    assert_eq!(inst2.state_hash(), hash2_before);
    inst2.call_zero_args("step_world", 1_000_000).unwrap();
    let law2_after = inst2.call_zero_args("law_energy_conserved", 1_000_000).unwrap();
    assert_eq!(law2_after.return_val, Some(wrela_host::ReturnVal::I32(1)));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase26_cortex_table_rom_survival_and_layer_a_guard_and_transitive_law_protection() {
    let dir = tmp_dir("cortex_guard_law");
    let oracle = oracle_bin();

    // Part A (Major #3): Cortex mutation (`weights: int4(32)` -> `int4(64)`) updates the Wasm
    // ROM `table` segment; verify `godel_propose_decl_swap` preserves the NEW `table` ROM bytes
    // (NOT clobbered by old instance's stale table) while preserving live `state_hash` verbatim!
    let cortex_cur = dir.join("cortex_cur.Wrela");
    let cortex_cand = dir.join("cortex_cand.Wrela");
    std::fs::write(
        &cortex_cur,
        r#"world CortexSwapWorld {
  index Lane = fin(4);
  clock fast = @1x;
  field act[Lane] : i32 = 3;
  field accum[Lane] : i32 = 0;
  cortex net[active: 1 .. 4] {
    hot_state : 64B;
    weights : int4(32) @fast;
    transform : wht;
  }
  step score(a: i32) -> i32 { (((a & 255) + 0) ^ 0) }
  dynamics run @fast (locality: 0, rewind: landauer) {
    for i: Lane {
      let y = score(act[i]);
      shear accum[i] += y;
    }
  }
  law act_const { reduce(+, 0, for i: Lane => act[i]) == 12; }
}
"#,
    )
    .unwrap();
    std::fs::write(
        &cortex_cand,
        r#"world CortexSwapWorld {
  index Lane = fin(4);
  clock fast = @1x;
  field act[Lane] : i32 = 3;
  field accum[Lane] : i32 = 0;
  cortex net[active: 1 .. 4] {
    hot_state : 64B;
    weights : int4(64) @fast;
    transform : wht;
  }
  step score(a: i32) -> i32 { (a & 255) }
  dynamics run @fast (locality: 0, rewind: landauer) {
    for i: Lane {
      let y = score(act[i]);
      shear accum[i] += y;
    }
  }
  law act_const { reduce(+, 0, for i: Lane => act[i]) == 12; }
}
"#,
    )
    .unwrap();

    let cur_wasm_p = dir.join("cortex_cur.wasm");
    let cand_wasm_p = dir.join("cortex_cand.wasm");
    let cur_b = Command::new(&oracle)
        .args(["compile", "--source", cortex_cur.to_str().unwrap(), "--out", cur_wasm_p.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(cur_b.status.success());
    let cur_j: serde_json::Value = serde_json::from_slice(&cur_b.stdout).unwrap();
    let cand_b = Command::new(&oracle)
        .args(["compile", "--source", cortex_cand.to_str().unwrap(), "--out", cand_wasm_p.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(cand_b.status.success());

    let lay = MemoryLayout {
        state_bytes: cur_j["layout"]["stateBytes"].as_u64().unwrap() as usize,
        input_bytes: cur_j["layout"]["inputBytes"].as_u64().unwrap() as usize,
        table_bytes: cur_j["layout"]["tableBytes"].as_u64().unwrap() as usize,
        output_bytes: cur_j["layout"]["outputBytes"].as_u64().unwrap() as usize,
        eval_bytes: cur_j["layout"]["evalBytes"].as_u64().unwrap() as usize,
        scratch_bytes: cur_j["layout"]["scratchBytes"].as_u64().unwrap() as usize,
        max_ast_nodes: 16384,
    };
    let host = WrelaHost::new(HostConfig {
        max_instances: 4,
        max_memory_bytes: (lay.wasm_pages() * WASM_PAGE_BYTES).max(WASM_PAGE_BYTES),
        ..HostConfig::default()
    })
    .unwrap();
    let cur_mod = host.compile(&std::fs::read(&cur_wasm_p).unwrap()).unwrap();
    let cand_mod = host.compile(&std::fs::read(&cand_wasm_p).unwrap()).unwrap();
    let cand_ref_inst = cand_mod.instantiate_with_layout(lay).unwrap();
    let expected_new_table = cand_ref_inst.table().to_vec();

    let mut inst = cur_mod.instantiate_with_layout(lay).unwrap();
    let old_table = inst.table().to_vec();
    assert_ne!(
        old_table, expected_new_table,
        "cortex weights mutation int4(32) -> int4(64) must change Wasm ROM table bytes"
    );
    inst.call_zero_args("init_world", 1_000_000).unwrap();
    inst.call_zero_args("step_world", 1_000_000).unwrap();
    let hash_before = inst.state_hash();

    let empty_layer_a = LayerAConfig {
        floor_guard_fn: String::new(),
        entry_fn: "step_world".to_string(),
        energy_fn: String::new(),
        max_erased_bits: 0,
    };
    let bench_inputs = vec![vec![0u8; lay.input_bytes]];
    // Also tests Minor #4: passing `&[]` for `law_fns` still enforces `law_act_const` via Lean `tags.laws`!
    let rep = inst
        .godel_propose_decl_swap(
            &oracle,
            &cortex_cur,
            &cortex_cand,
            None,
            false,
            &empty_layer_a,
            "step_world",
            &[],
            &bench_inputs,
            true,
            1_000_000,
        )
        .expect("cortex + step Gödel swap must succeed");
    assert!(rep.swapped);
    assert_eq!(inst.state_hash(), hash_before, "live state must be preserved verbatim");
    assert_eq!(
        inst.table(),
        expected_new_table.as_slice(),
        "updated cortex ROM table bytes MUST survive atomic hot-swap intact!"
    );

    // Part B (Critical #1 & #2): Non-empty Layer-A `step_floor_guard` + transitive `step law_helper`
    let guard_cur = dir.join("guard_cur.Wrela");
    let guard_ok = dir.join("guard_ok.Wrela");
    let guard_bad_floor = dir.join("guard_bad_floor.Wrela");
    let guard_bad_helper = dir.join("guard_bad_helper.Wrela");
    let guard_base_src = r#"world GuardedGodelWorld {
  index Cell = fin(4);
  clock fast = @1x;
  field heat[Cell] : i32 = 5;
  field acc[Cell] : i32 = 0;
  channel obs[cap: 4] : i32 @output;
  step bump(x: i32) -> i32 { ((x & 255) + 0) ^ 0 }
  step floor_guard(v: i32) -> i32 { v & 255 }
  step law_helper(x: i32) -> i32 { x & 255 }
  dynamics phys @fast (locality: 0, rewind: landauer) {
    let g = floor_guard(1);
    push obs(g);
    for c: Cell {
      let b = bump(heat[c]);
      shear acc[c] += b;
    }
  }
  law heat_total { reduce(+, 0, for c: Cell => law_helper(heat[c])) == 20; }
}
"#;
    std::fs::write(&guard_cur, guard_base_src).unwrap();
    std::fs::write(
        &guard_ok,
        guard_base_src.replace("((x & 255) + 0) ^ 0", "x & 255"),
    )
    .unwrap();
    std::fs::write(
        &guard_bad_floor,
        guard_base_src.replace("step floor_guard(v: i32) -> i32 { v & 255 }", "step floor_guard(v: i32) -> i32 { 999999 }"),
    )
    .unwrap();
    std::fs::write(
        &guard_bad_helper,
        guard_base_src.replace("step law_helper(x: i32) -> i32 { x & 255 }", "step law_helper(x: i32) -> i32 { 5 }"),
    )
    .unwrap();

    let g_wasm_p = dir.join("guard_cur.wasm");
    let gb = Command::new(&oracle)
        .args(["compile", "--source", guard_cur.to_str().unwrap(), "--out", g_wasm_p.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(gb.status.success());
    let gj: serde_json::Value = serde_json::from_slice(&gb.stdout).unwrap();
    let glay = MemoryLayout {
        state_bytes: gj["layout"]["stateBytes"].as_u64().unwrap() as usize,
        input_bytes: gj["layout"]["inputBytes"].as_u64().unwrap() as usize,
        table_bytes: gj["layout"]["tableBytes"].as_u64().unwrap() as usize,
        output_bytes: gj["layout"]["outputBytes"].as_u64().unwrap() as usize,
        eval_bytes: gj["layout"]["evalBytes"].as_u64().unwrap() as usize,
        scratch_bytes: gj["layout"]["scratchBytes"].as_u64().unwrap() as usize,
        max_ast_nodes: 16384,
    };
    let g_mod = host.compile(&std::fs::read(&g_wasm_p).unwrap()).unwrap();
    let mut g_inst = g_mod.instantiate_with_layout(glay).unwrap();
    g_inst.call_zero_args("init_world", 1_000_000).unwrap();
    g_inst.call_zero_args("step_world", 1_000_000).unwrap();
    let g_hash_before = g_inst.state_hash();

    let strict_layer_a = LayerAConfig {
        floor_guard_fn: "step_floor_guard".to_string(),
        entry_fn: "step_world".to_string(),
        energy_fn: String::new(),
        max_erased_bits: 0,
    };
    let g_inputs = vec![vec![0u8; glay.input_bytes]];

    // Critical #1 negative test: mutating `step floor_guard` at source level MUST be rejected!
    assert!(
        g_inst
            .godel_propose_decl_swap(
                &oracle,
                &guard_cur,
                &guard_bad_floor,
                None,
                false,
                &strict_layer_a,
                "step_world",
                &[],
                &g_inputs,
                false,
                1_000_000,
            )
            .is_err(),
        "source-level mutation of Layer-A step floor_guard MUST be rejected!"
    );
    assert_eq!(g_inst.state_hash(), g_hash_before);

    // Critical #2 negative test: mutating transitive `law` callee `step law_helper` MUST be rejected!
    assert!(
        g_inst
            .godel_propose_decl_swap(
                &oracle,
                &guard_cur,
                &guard_bad_helper,
                None,
                false,
                &strict_layer_a,
                "step_world",
                &[],
                &g_inputs,
                false,
                1_000_000,
            )
            .is_err(),
        "transitive law subversion via step law_helper MUST be rejected!"
    );
    assert_eq!(g_inst.state_hash(), g_hash_before);

    // Positive test under non-empty Layer-A: mutating unrelated `step bump` succeeds!
    let g_rep = g_inst
        .godel_propose_decl_swap(
            &oracle,
            &guard_cur,
            &guard_ok,
            None,
            false,
            &strict_layer_a,
            "step_world",
            &[],
            &g_inputs,
            true,
            1_000_000,
        )
        .expect("unrelated step bump optimization under strict Layer-A floor_guard must succeed");
    assert!(g_rep.swapped);
    assert!(g_rep.new_total_fuel < g_rep.old_total_fuel);
    assert_eq!(g_inst.state_hash(), g_hash_before);

    let _ = std::fs::remove_dir_all(&dir);
}
