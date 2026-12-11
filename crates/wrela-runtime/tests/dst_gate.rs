//! Single-Toolchain `.Wrela`-Native DST CI Gate (`crates/wrela-runtime/tests/dst_gate.rs`).
//!
//! Runs the pure-`.Wrela` DST engine (`std/wrela_dst/`) through the generic 5-opcode
//! Wasmtime hypervisor (`crates/wrela-runtime/src/dst_bridge.rs`) against the hash-locked
//! executable specification oracle (`std/wrela_spec/spec_oracle.wasm`).

use std::path::PathBuf;

use wasmtime::{Config, Engine, Module, Store};
use wrela_runtime::dst_bridge::{run_dst, DstMode, DstRunConfig};
use wrelac::{audit::audit_wasm, compile_source, CompileOptions, OptLevel};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn wrelac_dst_ci_gate_1000_seeds_and_engine_invariants() {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);
    let cfg = DstRunConfig {
        repo_root: repo_root(),
        mode: DstMode::Ci,
        base_seed: 0x5EED_0000_0000_0001,
        seed_count: 1000,
        threads,
        stage0_diff_slice: 64,
    };
    let rep = run_dst(&cfg).expect("wrelac dst --mode ci failed to run");
    assert!(
        rep.passed,
        "wrelac dst --mode ci FAILED:\n{}\n{}",
        rep.failure_summary.unwrap_or_default(),
        rep.shrunk_source.unwrap_or_default()
    );
    assert_eq!(rep.seeds_run, 1000);
    assert!(rep.corpus_passed >= 11, "expected >= 11 corpus/fixed-point targets, got {}", rep.corpus_passed);
    assert_eq!(rep.stage0_diff_checked, 64 + 18, "expected 18 fault + 64 Core 5-way Stage 0 checks");
    assert!(
        rep.prod_fuel_total < rep.dev_fuel_total,
        "INV-11 expected Prod total fuel ({}) < Dev total fuel ({})",
        rep.prod_fuel_total,
        rep.dev_fuel_total
    );

    // Verify ALL 18 fault classes were genuinely verified by oracle + Dev + Prod
    let fault_hits = (0..18).filter(|&i| rep.cov_ledger[64 + i] > 0).count();
    assert_eq!(fault_hits, 18, "expected all 18 INV-3 fault classes verified");

    // Verify ALL engine-reported INV-1..INV-10 executed at least once.
    // INV-11 (fuel) and INV-12 (coverage) are host gates, checked by run_dst and above.
    for inv in 1..=10 {
        assert!(
            rep.cov_ledger[128 + inv] > 0,
            "expected INV-{inv} to have > 0 verified executions"
        );
    }

    // Verify locked spec_oracle internal branches:
    //   0..=30  : all 30 live CoreProgram AST handlers (probe 5 retired with NK_CLAMP, INV-17)
    //   40..=49 : all 10 static-rule rejection branches (including 42 branch-asymmetric Linear!)
    //   51      : runtime TRAP_OOB
    //   53..=62 : all 9 live operational runtime probes (probe 56 retired with NK_CLAMP, INV-17)
    let core_spec_hits = (0..=30).filter(|&i| rep.cov_ledger[192 + i] > 0).count();
    let rule_spec_hits = (40..=49).filter(|&i| rep.cov_ledger[192 + i] > 0).count();
    let rt_spec_hits = (53..=62).filter(|&i| rep.cov_ledger[192 + i] > 0).count();
    assert_eq!(core_spec_hits, 30, "expected all 30 live Core spec_oracle AST handlers hit (probe 5 retired)");
    assert_eq!(rule_spec_hits, 10, "expected all 10 spec_oracle static-rule rejection branches hit");
    assert!(rep.cov_ledger[192 + 51] > 0, "expected spec_oracle runtime TRAP_OOB probe 51 hit");
    assert_eq!(rt_spec_hits, 9, "expected all 9 live spec_oracle operational runtime probes (53..=62 excl. retired 56) hit");

    eprintln!(
        "[DST CI GATE PASS] {} seeds | {} corpus+exec+fixedpt | {} Stage0 5-way | {} cmds | Prod/Dev fuel={:.3}x | spec_cov={}/30 + {}/10 rules + {}/9 rt | {:.1} ms",
        rep.seeds_run,
        rep.corpus_passed,
        rep.stage0_diff_checked,
        rep.commands_run,
        rep.prod_fuel_total as f64 / rep.dev_fuel_total as f64,
        core_spec_hits,
        rule_spec_hits,
        rt_spec_hits,
        rep.elapsed_ms
    );
}

#[test]
fn wrelac_dst_hybrid_auto_shrinker_reduces_100plus_lines_to_under_12() {
    let cfg = DstRunConfig {
        repo_root: repo_root(),
        mode: DstMode::SelftestShrink,
        base_seed: 0x5EED_0000_0000_0001,
        seed_count: 1,
        threads: 1,
        stage0_diff_slice: 0,
    };
    let rep = run_dst(&cfg).expect("selftest-shrink execution error");
    assert!(!rep.passed, "selftest-shrink must detect the injected runtime discrepancy and shrink it");
    let shrunk = rep.shrunk_source.expect("expected shrunk reproducer source");
    let shrunk_lines = shrunk.lines().filter(|l| !l.trim().is_empty()).count();
    assert!(
        rep.orig_src_len >= 3000,
        "expected >= 100-line (>3000 B) initial program, got {} B",
        rep.orig_src_len
    );
    assert!(
        shrunk_lines < 12,
        "M5 pass criterion: expected shrunk reproducer < 12 lines, got {shrunk_lines} lines:\n{shrunk}"
    );
    assert!(
        rep.commands_run >= 100,
        "selftest-shrink must execute real oracle+Dev+Prod commands, got only {}",
        rep.commands_run
    );
    // Independently verify the shrunk reproducer is 100% valid `.Wrela`, passes hermetic audit,
    // compiles under Stage 0 -O0 and -O2, and actually computes a non-zero return value!
    let opts_o0 = CompileOptions { opt_level: OptLevel::O0, bounds_checked: true, run_audit: true, ..CompileOptions::default() };
    let opts_o2 = CompileOptions { opt_level: OptLevel::O2, bounds_checked: true, run_audit: true, ..CompileOptions::default() };
    let c0 = compile_source(&shrunk, "shrunk.Wrela", &opts_o0)
        .unwrap_or_else(|e| panic!("shrunk reproducer failed Stage 0 -O0 compile: {e}\n{shrunk}"));
    let c2 = compile_source(&shrunk, "shrunk.Wrela", &opts_o2)
        .unwrap_or_else(|e| panic!("shrunk reproducer failed Stage 0 -O2 compile: {e}\n{shrunk}"));
    assert!(audit_wasm(&c0.wasm_bytes).unwrap().is_compliant(), "shrunk -O0 wasm failed audit");
    assert!(audit_wasm(&c2.wasm_bytes).unwrap().is_compliant(), "shrunk -O2 wasm failed audit");
    let mut wcfg = Config::new();
    wcfg.consume_fuel(true);
    let engine = Engine::new(&wcfg).unwrap();
    let module = Module::new(&engine, &c2.wasm_bytes).unwrap();
    let mut store = Store::new(&engine, ());
    store.set_fuel(10_000_000).unwrap();
    let inst = wasmtime::Instance::new(&mut store, &module, &[]).unwrap();
    let entry = inst.get_typed_func::<(i32, i32), i32>(&mut store, "entry").unwrap();
    let any_nonzero = [(1, 0), (0, 1), (-1, 2), (7, 13)]
        .iter()
        .any(|&(a, b)| entry.call(&mut store, (a, b)).map(|v| v != 0).unwrap_or(false));
    assert!(any_nonzero, "shrunk reproducer must still trigger non-zero return predicate:\n{shrunk}");
    eprintln!(
        "[DST SHRINKER PASS] {} B -> {} B ({} lines) in {} steps ({} cmds)",
        rep.orig_src_len, rep.shrunk_src_len, shrunk_lines, rep.shrink_steps, rep.commands_run
    );
}

#[test]
fn wrelac_dst_single_seed_replay_is_pure_and_deterministic() {
    // 1. Replay a normal swarm seed (must NOT be hijacked into warmup Fault 0!)
    let cfg = DstRunConfig {
        repo_root: repo_root(),
        mode: DstMode::Replay,
        base_seed: 0x5EED_0000_000F_42A2,
        seed_count: 1,
        threads: 1,
        stage0_diff_slice: 0,
    };
    let rep = run_dst(&cfg).expect("single-seed replay failed");
    assert!(rep.passed, "pinned regression seed 0x5EED0000000F42A2 must pass");
    assert_eq!(rep.seeds_run, 1);
    assert_eq!(
        rep.cov_ledger[64], 0,
        "Replay of normal swarm seed must NOT hijack into Fault 0 warmup"
    );

    // 2. Replay a dedicated warmup seed (`0x5EED_CAFE_0000_000E` = Fault 14 branch-asymmetric Linear)
    let cfg_w = DstRunConfig {
        repo_root: repo_root(),
        mode: DstMode::Replay,
        base_seed: 0x5EED_CAFE_0000_000E,
        seed_count: 1,
        threads: 1,
        stage0_diff_slice: 0,
    };
    let rep_w = run_dst(&cfg_w).expect("warmup-seed replay failed");
    assert!(rep_w.passed, "warmup seed 0x5EEDCAFE0000000E must pass");
    assert_eq!(rep_w.cov_ledger[64 + 14], 1, "expected Fault 14 verified on replay");
    assert!(rep_w.cov_ledger[192 + 42] > 0, "expected spec_cov[42] hit on Fault 14 replay");

    // 3. Replay an EMI-eligible Core seed (`(seed_lo ^ seed_hi) & 3 == 0`) and prove INV-5 EMI actually executes!
    let mut emi_seed_hit = false;
    for k in 0..16u64 {
        let s = 0x5EED_0000_0000_0000u64 | (k * 4); // hi = 0x5EED_0000 (low 2 bits 0), lo = k*4 -> (lo ^ hi) & 3 == 0!
        let c = DstRunConfig {
            repo_root: repo_root(),
            mode: DstMode::Replay,
            base_seed: s,
            seed_count: 1,
            threads: 1,
            stage0_diff_slice: 0,
        };
        let r = run_dst(&c).expect("EMI replay failed");
        assert!(r.passed, "EMI replay seed 0x{s:016X} must pass");
        if r.cov_ledger[128 + 5] > 0 && r.cov_ledger[128 + 4] > 0 {
            emi_seed_hit = true;
            break;
        }
    }
    assert!(emi_seed_hit, "Replay mode MUST execute INV-4 & INV-5 (EMI) on pure-seed-eligible Core seeds");
}
