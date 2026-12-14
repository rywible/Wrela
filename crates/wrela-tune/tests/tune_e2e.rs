//! End-to-end Phase 5 verification suite for `crates/wrela-tune`.
//!
//! Exercises:
//! 1. Lean-to-Rust rule export (54 Tier 1 + 17 Tier 2) and lossless RVSDG JSON.
//! 2. Stratified `egg` e-graph saturation (Tier 2 -> Tier 1 -> Tier 2) with
//!    AC canonicalization and `BackoffScheduler` anti-explosion check.
//! 3. Top-K diverse extraction with analytical cost models.
//! 4. In-process `wrela-host` benchmarking over dense and sparse traces,
//!    bit-exact equivalence with `compileDev`, reproducible winning schedules,
//!    measurable speedup vs. `Dev`, and `--strict-prod` enforcement.
//! 5. Explicit Lean per-CPU-target schedule compilation (`--target apple-m4`,
//!    `--target rpi5`, zero YAML/config files).

use std::path::PathBuf;
use std::process::Command;
use wrela_tune::{
    extract_top_k_candidates, tune_source, CpuTarget, OracleClient, RvsdgExprJson, RvsdgFnJson,
    RvsdgProgJson, RvsdgRegionJson, TraceFileJson, TuneConfig, TuneError,
};

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wrela_tune_test_{}_{}", tag, std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

#[test]
fn export_rules_and_ac_backoff_bounded() {
    let oracle =
        OracleClient::discover(None).expect("wrela-oracle must be built (`cd spec && lake build`)");
    let catalog = oracle.export_rules().expect("export-rules");
    assert!(
        catalog.tier1_count >= 57,
        "expected >= 57 Tier 1 rules, got {}",
        catalog.tier1_count
    );
    assert!(
        catalog.tier2_count >= 19,
        "expected >= 19 Tier 2 rules, got {}",
        catalog.tier2_count
    );
    assert_eq!(
        catalog.rules.len(),
        catalog.tier1_count + catalog.tier2_count
    );

    // Build an 8-term AC XOR chain with cancellation opportunities that would
    // suffer factorial explosion without `BackoffScheduler`.
    let var = |name: &str| {
        Box::new(RvsdgExprJson::Var {
            n: name.to_string(),
        })
    };
    let bxor = |a: Box<RvsdgExprJson>, b: Box<RvsdgExprJson>| {
        Box::new(RvsdgExprJson::Binop {
            ty: "v128".to_string(),
            op: "bxor".to_string(),
            a,
            b,
        })
    };
    let chain = bxor(
        bxor(bxor(var("a"), var("b")), bxor(var("b"), var("c"))),
        bxor(bxor(var("c"), var("d")), bxor(var("d"), var("a"))),
    );
    let prog = RvsdgProgJson {
        table_bytes_hex: String::new(),
        decl_meta: None,
        fns: vec![RvsdgFnJson {
            name: "ac_chain".to_string(),
            export: "ac_chain".to_string(),
            kind: "pure".to_string(),
            is_comptime: false,
            params: vec![],
            locals: vec![],
            slices: vec![],
            ret_ty: "v128".to_string(),
            body: RvsdgRegionJson::Ret { e: *chain },
        }],
    };

    let (cands, stats) = extract_top_k_candidates(&prog, &catalog, 32);
    // Deterministic anti-explosion assertion (no wall-clock flakiness):
    assert!(
        stats.total_tier1_nodes <= 3_000,
        "e-graph node explosion: {}",
        stats.total_tier1_nodes
    );
    assert!(!cands.is_empty(), "expected AC simplification candidates");
}

#[test]
fn end_to_end_certified_tune_speedup_and_reproducibility() {
    let oracle = OracleClient::discover(None).expect("wrela-oracle binary");
    let dir = tmp_dir("e2e");
    let src_path = dir.join("kernel.Wrela");

    // Multi-tier hot kernel with:
    // - Tier 2 dead branch (`if (1) ... else { heavy loop }`)
    // - Stratified Tier 1 -> Tier 2 dead loop (`while (k ^ k) { ... }`)
    // - Tier 1 SIMD128 & BitVec peepholes (sat_add16 zero, dot_i16 zero, xor_self,
    //   morton_mask_idemp, morton_mask_disjoint_and)
    // - Independent stores to `state` and `output` (enabling Tier 2 commutation diversity)
    let src = r#"
@step fn hot_kernel() -> i32 {
    let x: i32 = input[0];
    let y: i32 = input[4];
    let z: i32 = 0;
    let m: i32 = 0;
    let acc: i32 = 0;
    let i: i32 = 0;
    let v: v128 = splat16(x);
    let vz: v128 = 0;
    if (1) {
        m = ((x & 0x09249249) & 0x09249249) + (((x & 0x09249249) << 1) & (y & 0x09249249));
        z = (x ^ x) + (y - y);
        v = sadd16(v, (v ^ v));
        vz = dot(v, (v ^ v));
        while (x ^ x) {
            acc = acc + input[0] + input[4] + 17;
        }
        acc = m + z + x + (extract16(v, 0) as i32) + (extract16(vz, 0) as i32);
        state[0] = acc;
        output[0] = m;
    } else {
        i = 0;
        while (i < 64) {
            acc = acc + input[0] * 3 + i;
            i = i + 1;
        }
        state[0] = acc;
        output[0] = acc;
    }
    return acc;
}
"#;
    std::fs::write(&src_path, src).expect("write kernel.Wrela");

    let trace_file = TraceFileJson::default_dense_sparse(Some("hot_kernel".to_string()));
    let cfg = TuneConfig {
        target: CpuTarget::AppleM4,
        entry_fn: Some("hot_kernel".to_string()),
        hot_kernels: vec!["hot_kernel".to_string()],
        top_k: 32,
        bench_repeats: 5,
        fuel_limit: 50_000_000,
        strict_prod: true,
        internal_core_ir: true,
    };

    let rep1 = tune_source(&oracle, &src_path, &trace_file, &cfg).expect("tune run 1");
    let rep2 = tune_source(&oracle, &src_path, &trace_file, &cfg).expect("tune run 2");

    // 1. Certified winner exists and matches `compileDev` bit-for-bit across dense & sparse traces
    assert!(rep1.bit_exact_verified);
    assert!(
        rep1.candidates_certified >= 1,
        "expected >=1 certified candidate"
    );
    assert!(
        rep1.candidates_extracted >= 2,
        "expected structurally diverse candidate pool (got {})",
        rep1.candidates_extracted
    );

    // 2. Measurable deterministic speedup vs `compileDev` (both fuel and binary size)
    assert!(
        rep1.winner.metrics.total_fuel < rep1.dev_baseline.total_fuel,
        "expected winner fuel ({}) < dev fuel ({})",
        rep1.winner.metrics.total_fuel,
        rep1.dev_baseline.total_fuel
    );
    assert!(
        rep1.winner.metrics.dense_fuel < rep1.dev_baseline.dense_fuel
            && rep1.winner.metrics.sparse_fuel < rep1.dev_baseline.sparse_fuel,
        "expected speedup on both dense and sparse regimes"
    );
    assert!(
        rep1.winner.metrics.wasm_bytes < rep1.dev_baseline.wasm_bytes,
        "expected smaller certified wasm ({}B < {}B)",
        rep1.winner.metrics.wasm_bytes,
        rep1.dev_baseline.wasm_bytes
    );

    // 3. 100% reproducible schedule across independent runs
    assert_eq!(rep1.winner.trace, rep2.winner.trace);
    assert_eq!(rep1.winner_wasm, rep2.winner_wasm);
    assert_eq!(
        rep1.winner.metrics.total_fuel,
        rep2.winner.metrics.total_fuel
    );

    // 4. Explicit Lean schedule output (no YAML)
    assert!(rep1.lean_schedule_code.contains(".appleM4"));
    assert!(rep1.lean_schedule_code.contains("hot_kernel"));
    assert!(rep1.lean_schedule_code.contains(&rep1.winner.trace));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn strict_prod_forbids_fallback_on_irreducible_kernel() {
    let oracle = OracleClient::discover(None).expect("wrela-oracle binary");
    let dir = tmp_dir("strict");
    let src_path = dir.join("id.Wrela");
    std::fs::write(&src_path, "@pure fn id() -> i32 { return 7; }\n").unwrap();

    let trace_file = TraceFileJson::default_dense_sparse(Some("id".to_string()));

    let strict_cfg = TuneConfig {
        strict_prod: true,
        entry_fn: Some("id".to_string()),
        top_k: 20,
        bench_repeats: 3,
        ..TuneConfig::internal_core_ir()
    };
    let err = tune_source(&oracle, &src_path, &trace_file, &strict_cfg).unwrap_err();
    assert!(
        matches!(err, TuneError::NoCertifiedCandidate { strict_prod: true }),
        "expected NoCertifiedCandidate in strict mode, got {err:?}"
    );

    let non_strict_cfg = TuneConfig {
        strict_prod: false,
        ..strict_cfg
    };
    let rep = tune_source(&oracle, &src_path, &trace_file, &non_strict_cfg)
        .expect("non-strict fallback to compileDev");
    assert_eq!(rep.winner.profile_name, "fallback_dev");
    assert!(rep.bit_exact_verified);
    assert_eq!(rep.winner_wasm, rep.dev_wasm);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lean_explicit_per_target_schedules_compile() {
    let oracle = OracleClient::discover(None).expect("wrela-oracle binary");
    let dir = tmp_dir("targets");
    let src_path = dir.join("opt_test.Wrela");
    std::fs::write(
        &src_path,
        "@pure fn opt_test() -> i32 { if (1) { return (42 ^ 42); } else { return 99; } }\n",
    )
    .unwrap();

    for target in ["apple-m4", "rpi5", "generic-x86_64"] {
        let out = Command::new(oracle.bin_path())
            .args([
                "compile",
                "--internal-core-ir",
                "--source",
                src_path.to_str().unwrap(),
                "--target",
                target,
                "--kernel",
                "opt_test",
                "--strict-prod",
            ])
            .output()
            .expect("invoke wrela-oracle compile --target");
        assert!(
            out.status.success(),
            "target {target} failed: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        let js: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse json");
        assert_eq!(js["ok"], true);
        assert_eq!(js["mode"], "optimized");
        assert_eq!(js["target"], target);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tune_from_external_dense_sparse_trace_file() {
    let oracle = OracleClient::discover(None).expect("wrela-oracle binary");
    let dir = tmp_dir("tracefile");
    let src_path = dir.join("simd_loop.Wrela");
    let trace_path = dir.join("trace.json");

    let src = r#"
@step fn simd_kernel() -> i32 {
    let acc: i32 = 0;
    let k: i32 = 0;
    let v: v128 = 0;
    let w: v128 = 0;
    let idx: i32 = 0;
    while (k < 64) {
        idx = (k & 63) * 4;
        v = splat16(input[idx]);
        w = splat16(input[(idx + 4) & 252]);
        v = ((v ^ w) ^ w);
        v = sadd16(v, dot(v, (w ^ w)));
        v = sadd16(v, popcnt(w ^ w));
        if (k ^ k) {
            acc = acc + 999;
        } else {
            acc = acc + (extract16(v, 0) as i32);
        }
        k = k + 1;
    }
    state[0] = acc;
    output[0] = acc;
    return acc;
}
"#;
    std::fs::write(&src_path, src).unwrap();

    let tf = TraceFileJson::default_dense_sparse(Some("simd_kernel".to_string()));
    std::fs::write(&trace_path, serde_json::to_string_pretty(&tf).unwrap()).unwrap();
    let loaded = TraceFileJson::load(&trace_path).expect("load external trace.json");

    let cfg = TuneConfig {
        target: CpuTarget::Rpi5,
        entry_fn: Some("simd_kernel".to_string()),
        hot_kernels: vec!["simd_kernel".to_string()],
        top_k: 24,
        bench_repeats: 5,
        fuel_limit: 50_000_000,
        strict_prod: true,
        internal_core_ir: true,
    };
    let rep = tune_source(&oracle, &src_path, &loaded, &cfg).expect("tune from trace file");
    assert!(rep.bit_exact_verified);
    assert!(rep.candidates_certified >= 1);
    assert!(rep.winner.metrics.total_fuel < rep.dev_baseline.total_fuel);
    assert!(
        rep.winner.fuel_speedup > 1.3,
        "expected >1.3x fuel speedup, got {:.2}x",
        rep.winner.fuel_speedup
    );
    assert!(rep.lean_schedule_code.contains(".rpi5"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn per_target_schedules_diverge_and_emitted_lean_module_elaborates() {
    let oracle = OracleClient::discover(None).expect("wrela-oracle binary");
    let dir = tmp_dir("per_target");
    let src_path = dir.join("target_pair.Wrela");
    let src = r#"
@step fn target_pair() -> i32 {
    let x: i32 = input[0];
    let y: i32 = input[4];
    let v: v128 = splat16(x);
    let m: i32 = ((x & 0x09249249) & 0x09249249) + (((x & 0x09249249) << 1) & (y & 0x09249249));
    let acc: i32 = (extract16(sadd16(v, (v ^ v)), 0) as i32) + m;
    output[0] = m;
    state[0] = acc;
    return acc;
}
"#;
    std::fs::write(&src_path, src).unwrap();
    let tf = TraceFileJson::default_dense_sparse(Some("target_pair".to_string()));

    let m4_rep = tune_source(
        &oracle,
        &src_path,
        &tf,
        &TuneConfig {
            target: CpuTarget::AppleM4,
            entry_fn: Some("target_pair".to_string()),
            hot_kernels: vec!["target_pair".to_string()],
            top_k: 24,
            bench_repeats: 3,
            fuel_limit: 50_000_000,
            strict_prod: true,
            internal_core_ir: true,
        },
    )
    .expect("tune AppleM4");

    let pi_rep = tune_source(
        &oracle,
        &src_path,
        &tf,
        &TuneConfig {
            target: CpuTarget::Rpi5,
            entry_fn: Some("target_pair".to_string()),
            hot_kernels: vec!["target_pair".to_string()],
            top_k: 24,
            bench_repeats: 3,
            fuel_limit: 50_000_000,
            strict_prod: true,
            internal_core_ir: true,
        },
    )
    .expect("tune Rpi5");

    // 1. Apple M4 and RPi5 produce genuinely different certified rewrite traces & Wasm binaries
    assert_ne!(m4_rep.winner.trace, pi_rep.winner.trace);
    assert_ne!(m4_rep.winner_wasm, pi_rep.winner_wasm);
    assert!(m4_rep.winner.trace.contains("commute_indep_assign_store"));
    assert!(!pi_rep.winner.trace.contains("commute_indep_assign_store"));
    assert!(m4_rep.bit_exact_verified && pi_rep.bit_exact_verified);

    // 2. Emitted Lean schedule module elaborates cleanly under `lake env lean` with zero errors
    let spec_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../spec");
    let m4_lean = dir.join("TunedM4.lean");
    std::fs::write(&m4_lean, &m4_rep.lean_schedule_module).unwrap();
    let lean_out = Command::new("lake")
        .args(["env", "lean", m4_lean.to_str().unwrap()])
        .current_dir(&spec_dir)
        .output()
        .expect("run lake env lean on emitted schedule");
    assert!(
        lean_out.status.success(),
        "emitted Lean schedule failed to elaborate:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&lean_out.stdout),
        String::from_utf8_lossy(&lean_out.stderr)
    );

    // 3. Built-in Lean `Schedules.lean` compiles `target_pair` to distinct certified Wasm per target
    let m4_cli = Command::new(oracle.bin_path())
        .args([
            "compile",
            "--internal-core-ir",
            "--source",
            src_path.to_str().unwrap(),
            "--target",
            "apple-m4",
            "--kernel",
            "target_pair",
            "--strict-prod",
        ])
        .output()
        .expect("compile apple-m4 from Schedules.lean");
    let pi_cli = Command::new(oracle.bin_path())
        .args([
            "compile",
            "--internal-core-ir",
            "--source",
            src_path.to_str().unwrap(),
            "--target",
            "rpi5",
            "--kernel",
            "target_pair",
            "--strict-prod",
        ])
        .output()
        .expect("compile rpi5 from Schedules.lean");
    assert!(m4_cli.status.success() && pi_cli.status.success());
    let m4_js: serde_json::Value = serde_json::from_slice(&m4_cli.stdout).unwrap();
    let pi_js: serde_json::Value = serde_json::from_slice(&pi_cli.stdout).unwrap();
    assert_eq!(m4_js["mode"], "optimized");
    assert_eq!(pi_js["mode"], "optimized");
    assert_ne!(m4_js["wasmHex"], pi_js["wasmHex"]);

    let _ = std::fs::remove_dir_all(&dir);
}
