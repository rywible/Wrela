//! Phase 29 End-to-End Verification Suite:
//! - GPU-accelerated pure-integer `AuditWGSL` lemma & superopt miner (`wrela mine`)
//!   on local `wgpu` Metal/Vulkan adapter (or deterministic CPU fallback).
//! - `< 0.01%` GPU survivor rate streamed to parallel CPU Lean 4 certification,
//!   CEGIS counterexample feedback (`0x40000001` into GPU bank), DreamCoder
//!   combinator promotion, and atomic resumable JSON checkpoint reload.
//! - Recursive Stage-2 `wrelac.Wrela` self-compilation (`Gen 0 -> Gen 1 -> Gen 2`)
//!   verifying bit-exact equivalence across 1,000 test programs (`Gen 0 == Gen 1 == Gen 2`)
//!   with strict recursive fuel reduction (`fuel(Gen 2) < fuel(Gen 1) < fuel(Gen 0)`).
//! - Committed `spec/WrelaSpec/Schedules.lean` schedule verification for `wrelac_compile_step`
//!   and `scripts/colab_mine_g4.sh` runbook sanity checks.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;
use wrela_gpu::validate_wgsl_zero_float;
use wrela_host::{HostConfig, ReturnVal, WrelaHost};
use wrela_tune::gpu_miner::{
    emit_gpu_miner_wgsl, generate_wrelac_test_programs, load_checkpoint, MINER_TARGET_DOMAINS,
};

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

fn unique_tmp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "wrela_p29_e2e_{}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
        name
    ))
}

#[test]
fn phase29_wrela_mine_gpu_checkpoint_resume_and_cegis_feedback() {
    let root = repo_root();
    let ckpt_path = unique_tmp_path("catalog.json");

    // Verify pure-integer GPU miner WGSL passes zero-float audit
    let wgsl = emit_gpu_miner_wgsl().expect("emit_gpu_miner_wgsl failed");
    validate_wgsl_zero_float(&wgsl).expect("GPU miner WGSL must be zero-float AuditWGSL");

    // Negative CLI check: invalid --target must be rejected cleanly
    let bad_target = Command::new(wrela_bin())
        .current_dir(&root)
        .args(["mine", "--target", "native-c"])
        .output()
        .expect("spawn wrela mine bad target");
    assert!(
        !bad_target.status.success(),
        "wrela mine must reject unsupported target"
    );

    // Run 1: 3 rounds x 65,536 candidates = 196,608 candidates
    let run1 = Command::new(wrela_bin())
        .current_dir(&root)
        .args([
            "mine",
            "--target",
            "both",
            "--budget-secs",
            "15",
            "--rounds",
            "3",
            "--batch",
            "65536",
            "--out",
            ckpt_path.to_str().unwrap(),
        ])
        .output()
        .expect("run wrela mine round 1");
    assert!(
        run1.status.success(),
        "wrela mine run 1 failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run1.stdout),
        String::from_utf8_lossy(&run1.stderr)
    );

    let ckpt1 = load_checkpoint(&ckpt_path).expect("load checkpoint 1");
    assert_eq!(ckpt1.checkpoint_version, 1);
    assert_eq!(ckpt1.rounds_completed, 3);
    assert_eq!(ckpt1.total_candidates_tested, 3 * 65_536);
    assert!(
        ckpt1.total_gpu_survivors > 0,
        "expected surviving candidates from GPU falsifier"
    );
    let survivor_rate_1 = (ckpt1.total_gpu_survivors as f64) / (ckpt1.total_candidates_tested as f64);
    assert!(
        survivor_rate_1 < 0.0001,
        "GPU survivor rate must be < 0.01% (got {:.6}% = {}/{})",
        survivor_rate_1 * 100.0,
        ckpt1.total_gpu_survivors,
        ckpt1.total_candidates_tested
    );

    // Check newly GPU-mined Phase 29 rules are certified by Lean 4
    let rule_names: BTreeSet<&str> = ckpt1
        .certified_rules
        .iter()
        .filter(|r| r.lean_certified)
        .map(|r| r.rule_name.as_str())
        .collect();
    for expected in ["mul_i32_one_r", "mul_i32_one_l", "sub_i32_zero_r"] {
        assert!(
            rule_names.contains(expected),
            "expected newly mined Lean-certified rule '{expected}', got {rule_names:?}"
        );
    }

    // Verify all 7 target domains (§12.3 item 2) are represented in certified rules
    let domains: BTreeSet<&str> = ckpt1
        .certified_rules
        .iter()
        .map(|r| r.target_domain.as_str())
        .collect();
    for dom in MINER_TARGET_DOMAINS {
        assert!(
            domains.contains(dom),
            "expected target domain '{dom}' in certified rules, got {domains:?}"
        );
    }

    // Verify CEGIS counterexample feedback: Lean rejected unsound unrestricted x*2 -> x<<1
    // and fed concrete counterexample 0x4000_0001 back into GPU counterexample_bank
    let rej = ckpt1
        .rejected_candidates
        .iter()
        .find(|r| r.description == "mul_i32_two_to_shl_unrestricted")
        .expect("expected Lean rejection of unsound mul_i32_two_to_shl_unrestricted");
    assert_eq!(rej.counterexample_x, 0x4000_0001);
    assert!(
        ckpt1.counterexample_bank.contains(&0x4000_0001),
        "Lean counterexample 0x40000001 must be fed back into GPU counterexample_bank!"
    );

    // Verify DreamCoder combinator promotion
    let combo = ckpt1
        .promoted_combinators
        .iter()
        .find(|c| c.name == "phase29_i32_unit_collapse")
        .expect("expected promoted DreamCoder combinator phase29_i32_unit_collapse");
    assert!(combo.lean_verified);
    assert!(combo.rule_steps.iter().any(|s| s == "mul_i32_one_r"));
    assert!(combo.rule_steps.iter().any(|s| s == "sub_i32_zero_r"));

    // Run 2: Resume seamlessly from JSON checkpoint (+1 round -> 4 rounds total = 262,144 cands)
    let run2 = Command::new(wrela_bin())
        .current_dir(&root)
        .args([
            "mine",
            "--target",
            "both",
            "--budget-secs",
            "15",
            "--rounds",
            "1",
            "--batch",
            "65536",
            "--resume",
            ckpt_path.to_str().unwrap(),
            "--out",
            ckpt_path.to_str().unwrap(),
        ])
        .output()
        .expect("run wrela mine resume");
    assert!(
        run2.status.success(),
        "wrela mine resume failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run2.stdout),
        String::from_utf8_lossy(&run2.stderr)
    );

    let ckpt2 = load_checkpoint(&ckpt_path).expect("load checkpoint 2");
    assert_eq!(ckpt2.rounds_completed, 4);
    assert_eq!(ckpt2.total_candidates_tested, 4 * 65_536);
    assert_eq!(
        ckpt2.certified_rules.len(),
        ckpt1.certified_rules.len(),
        "checkpoint resume must preserve all previously certified rules without loss"
    );
    let survivor_rate_2 = (ckpt2.total_gpu_survivors as f64) / (ckpt2.total_candidates_tested as f64);
    assert!(survivor_rate_2 < 0.0001);

    println!(
        "[Phase 29 E2E] {} ({}, gpu={}): {} cands, {} evals ({} cands/s, {} evals/s), survivors={}/{} ({:.4}%), certified={}, rejected={}",
        ckpt2.adapter_name,
        ckpt2.backend,
        ckpt2.used_gpu,
        ckpt2.total_candidates_tested,
        ckpt2.total_gpu_input_evals,
        ckpt2.candidates_per_sec,
        ckpt2.input_evals_per_sec,
        ckpt2.total_gpu_survivors,
        ckpt2.total_candidates_tested,
        survivor_rate_2 * 100.0,
        ckpt2.certified_rules.len(),
        ckpt2.rejected_candidates.len(),
    );

    let _ = std::fs::remove_file(&ckpt_path);
}

#[test]
fn phase29_recursive_wrelac_bootstrap_gen0_gen1_gen2_1000_programs() {
    let root = repo_root();
    let ckpt_path = unique_tmp_path("bootstrap_catalog.json");
    let sched_wasm_path = unique_tmp_path("wrelac_sched.wasm");

    let run = Command::new(wrela_bin())
        .current_dir(&root)
        .args([
            "mine",
            "--target",
            "both",
            "--budget-secs",
            "15",
            "--rounds",
            "1",
            "--batch",
            "65536",
            "--bootstrap-wrelac",
            "--bootstrap-progs",
            "1000",
            "--out",
            ckpt_path.to_str().unwrap(),
        ])
        .output()
        .expect("run wrela mine --bootstrap-wrelac");
    assert!(
        run.status.success(),
        "wrela mine --bootstrap-wrelac failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );

    let ckpt = load_checkpoint(&ckpt_path).expect("load bootstrap checkpoint");
    let boot = ckpt
        .bootstrap
        .as_ref()
        .expect("bootstrap report must be populated");

    assert_eq!(boot.test_programs_evaluated, 1000);
    assert!(
        boot.bit_exact_gen0_eq_gen1_eq_gen2,
        "Gen 0, Gen 1, and Gen 2 MUST produce bit-exact identical outputs across all 1,000 test programs!"
    );
    assert_eq!(boot.gen0.total_mismatches, 0);
    assert_eq!(boot.gen1.total_mismatches, 0);
    assert_eq!(boot.gen2.total_mismatches, 0);
    assert_eq!(boot.gen0.aggregate_output_hash, boot.gen1.aggregate_output_hash);
    assert_eq!(boot.gen1.aggregate_output_hash, boot.gen2.aggregate_output_hash);
    assert_eq!(boot.gen0.total_rewrites_performed, boot.gen1.total_rewrites_performed);
    assert_eq!(boot.gen1.total_rewrites_performed, boot.gen2.total_rewrites_performed);
    assert!(
        boot.gen0.total_rewrites_performed > 1000,
        "wrelac should perform non-trivial rewrites across 1,000 test programs"
    );

    // Strict recursive improvement: Gen 2 < Gen 1 < Gen 0 in fuel AND Wasm size!
    assert!(
        boot.gen1.total_fuel_1000_progs < boot.gen0.total_fuel_1000_progs,
        "Gen 1 fuel ({}) must be strictly less than Gen 0 fuel ({})",
        boot.gen1.total_fuel_1000_progs,
        boot.gen0.total_fuel_1000_progs
    );
    assert!(
        boot.gen2.total_fuel_1000_progs < boot.gen1.total_fuel_1000_progs,
        "Gen 2 fuel ({}) must be strictly less than Gen 1 fuel ({})",
        boot.gen2.total_fuel_1000_progs,
        boot.gen1.total_fuel_1000_progs
    );
    assert!(boot.gen1.wasm_bytes < boot.gen0.wasm_bytes);
    assert!(boot.gen2.wasm_bytes < boot.gen1.wasm_bytes);

    // Gen 2 MUST apply newly GPU-mined rules that Gen 1 did not have!
    assert!(!boot.gen1.rules_applied.iter().any(|r| r == "mul_i32_one_r"));
    assert!(!boot.gen1.rules_applied.iter().any(|r| r == "sub_i32_zero_r"));
    assert!(
        boot.gen2.rules_applied.iter().any(|r| r == "mul_i32_one_r"),
        "Gen 2 must apply newly GPU-mined mul_i32_one_r (got {:?})",
        boot.gen2.rules_applied
    );
    assert!(
        boot.gen2.rules_applied.iter().any(|r| r == "sub_i32_zero_r"),
        "Gen 2 must apply newly GPU-mined sub_i32_zero_r (got {:?})",
        boot.gen2.rules_applied
    );

    // Verify committed Schedules.lean Gen 2 schedule builds cleanly via --strict-prod
    // and matches Gen 0/1/2 output hash bit-for-bit across all 1,000 test programs!
    let build_sched = Command::new(wrela_bin())
        .current_dir(&root)
        .args([
            "build",
            "cartridges/std/wrelac.Wrela",
            "--internal-core-ir",
            "--strict-prod",
            "--target",
            "apple-m4",
            "--kernel",
            "wrelac_compile_step",
            "--out",
            sched_wasm_path.to_str().unwrap(),
        ])
        .output()
        .expect("build committed wrelac_compile_step schedule");
    assert!(
        build_sched.status.success(),
        "wrela build with committed Schedules.lean wrelac_compile_step failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&build_sched.stdout),
        String::from_utf8_lossy(&build_sched.stderr)
    );

    let sched_wasm = std::fs::read(&sched_wasm_path).expect("read committed schedule wasm");
    assert_eq!(
        sched_wasm.len(),
        boot.gen2.wasm_bytes,
        "committed Schedules.lean Gen 2 Wasm size should match live Gen 2 bootstrap"
    );

    let host = WrelaHost::new(HostConfig::default()).unwrap();
    let module = host.compile(&sched_wasm).unwrap();
    let mut inst = module.instantiate().unwrap();
    let inputs = generate_wrelac_test_programs(1000, 29_1000);
    let mut agg_hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut sched_fuel: u64 = 0;
    for inp in &inputs {
        inst.state_mut().fill(0);
        inst.output_mut().fill(0);
        inst.input_mut()[..inp.len()].copy_from_slice(inp);
        let step = inst.call_zero_args("wrelac_compile_step", 50_000_000).unwrap();
        sched_fuel += step.fuel_used;
        let out = inst.output();
        let ret_bits = match step.return_val {
            Some(ReturnVal::I32(v)) => (v as u32) as u64,
            Some(ReturnVal::I64(v)) => v as u64,
            Some(ReturnVal::V128(v)) => (v as u64) ^ ((v >> 64) as u64),
            None => 0,
        };
        let mut h = step.state_hash ^ ret_bits;
        for &b in &out[..524] {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        agg_hash ^= h;
        agg_hash = agg_hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    assert_eq!(
        agg_hash, boot.gen2.aggregate_output_hash,
        "committed Schedules.lean wrelac_compile_step MUST match Gen 0/1/2 output hash bit-for-bit!"
    );
    assert_eq!(sched_fuel, boot.gen2.total_fuel_1000_progs);

    println!(
        "[Phase 29 Bootstrap] 1,000 progs bit-exact hash=0x{:016x}: Gen 0={} fuel ({}B) -> Gen 1={} fuel ({}B, {:.2}x) -> Gen 2={} fuel ({}B, {:.2}x vs Gen 1, {:.2}x vs Gen 0)",
        boot.gen2.aggregate_output_hash,
        boot.gen0.total_fuel_1000_progs,
        boot.gen0.wasm_bytes,
        boot.gen1.total_fuel_1000_progs,
        boot.gen1.wasm_bytes,
        boot.fuel_speedup_gen0_to_gen1_x100 as f64 / 100.0,
        boot.gen2.total_fuel_1000_progs,
        boot.gen2.wasm_bytes,
        boot.fuel_speedup_gen1_to_gen2_x100 as f64 / 100.0,
        boot.fuel_speedup_gen0_to_gen2_x100 as f64 / 100.0,
    );

    let _ = std::fs::remove_file(&ckpt_path);
    let _ = std::fs::remove_file(&sched_wasm_path);
}

#[test]
fn phase29_colab_g4_runbook_is_valid_and_rejects_llvmpipe() {
    let root = repo_root();
    let script = root.join("scripts/colab_mine_g4.sh");
    assert!(script.exists(), "scripts/colab_mine_g4.sh must exist");

    // Syntax check with bash -n
    let syntax = Command::new("bash")
        .args(["-n", script.to_str().unwrap()])
        .output()
        .expect("bash -n");
    assert!(
        syntax.status.success(),
        "colab_mine_g4.sh syntax error: {}",
        String::from_utf8_lossy(&syntax.stderr)
    );

    // Reject invalid --target cleanly without touching colab CLI
    let bad = Command::new("bash")
        .args([script.to_str().unwrap(), "--target", "bogus"])
        .output()
        .expect("colab_mine_g4.sh bad target");
    assert!(!bad.status.success());

    let text = std::fs::read_to_string(&script).unwrap();
    for needle in [
        "colab new --gpu G4",
        "llvmpipe",
        "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU",
        "--require-gpu",
        "wrela mine",
        "--bootstrap-wrelac",
    ] {
        assert!(
            text.contains(needle),
            "colab_mine_g4.sh must contain '{needle}'"
        );
    }
}
