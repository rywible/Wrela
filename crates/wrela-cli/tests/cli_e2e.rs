//! Phase 6 end-to-end verification suite for `crates/wrela-cli` (`wrela`),
//! `cartridges/std/math.Wrela`, and `cartridges/std/dst.Wrela`.

use std::path::PathBuf;
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn wrela_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_wrela"))
}

fn tmp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("wrela_cli_test_{}_{}", tag, std::process::id()));
    let _ = std::fs::create_dir_all(&d);
    d
}

#[test]
fn wrela_build_compiles_std_math_and_dst_cartridges() {
    let root = repo_root();
    let dir = tmp_dir("build");

    for (name, rel) in [
        ("math.wasm", "cartridges/std/math.Wrela"),
        ("dst.wasm", "cartridges/std/dst.Wrela"),
    ] {
        let out_wasm = dir.join(name);
        let out = Command::new(wrela_bin())
            .args([
                "build",
                root.join(rel).to_str().unwrap(),
                "--out",
                out_wasm.to_str().unwrap(),
            ])
            .current_dir(&root)
            .output()
            .expect("run wrela build");
        assert!(
            out.status.success(),
            "wrela build {rel} failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let js: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse build json");
        assert_eq!(js["ok"], true);
        let bytes = std::fs::read(&out_wasm).expect("read emitted wasm");
        assert_eq!(&bytes[..4], b"\0asm");
        assert!(bytes.len() > 100);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wrela_test_10000_seeds_and_zero_eval_state_mutation() {
    let root = repo_root();
    let dst_src = root.join("cartridges/std/dst.Wrela");
    let out = Command::new(wrela_bin())
        .args([
            "test",
            dst_src.to_str().unwrap(),
            "--seeds",
            "10000",
            "--ticks",
            "4",
        ])
        .current_dir(&root)
        .output()
        .expect("run wrela test --seeds 10000");
    assert!(
        out.status.success(),
        "wrela test failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let js: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse test json");
    assert_eq!(js["ok"], true);
    assert_eq!(js["seeds"], 10000);
    assert_eq!(js["total_runs"], 20000);
    assert_eq!(js["total_ticks_executed"], 80000);
    assert_eq!(js["eval_probes_executed"], 80000);
    assert_eq!(js["eval_state_hash_mutations"], 0);
    assert_eq!(js["failures"].as_array().unwrap().len(), 0);
}

#[test]
fn wrela_test_replay_snapshot_and_reversible_rewind() {
    let root = repo_root();
    let dst_src = root.join("cartridges/std/dst.Wrela");
    let out = Command::new(wrela_bin())
        .args([
            "test",
            dst_src.to_str().unwrap(),
            "--replay",
            "4242",
            "--dump-tick",
            "7",
            "--rewind-to",
            "2",
        ])
        .current_dir(&root)
        .output()
        .expect("run wrela test --replay");
    assert!(
        out.status.success(),
        "wrela test --replay failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let js: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse replay json");
    assert_eq!(js["ok"], true);
    assert_eq!(js["seed"], 4242);
    assert_eq!(js["dump_tick"], 7);
    assert_eq!(js["rewind_to"], 2);
    let results = js["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);

    let rev = results
        .iter()
        .find(|r| r["test_fn"] == "test_dst_reversible_step")
        .expect("reversible test entry");
    assert_eq!(rev["snapshot_rewind_verified"], true);
    assert_eq!(rev["reversible_inv_fn"], "test_dst_reversible_step_inv");
    assert_eq!(rev["reversible_rewind_verified"], true);
    assert_eq!(rev["reversible_rewound_hash"], rev["snapshot_hash_at_rewind"]);
    assert_eq!(rev["eval_state_hash_mutations"], 0);
}

#[test]
fn wrela_test_detects_dst_report_failure_non_vacuously() {
    let root = repo_root();
    let dir = tmp_dir("fail_detect");
    let bad_src = dir.join("fail_seed7.Wrela");
    std::fs::write(
        &bad_src,
        r#"
@step fn test_fail_on_seed_7() -> i32 {
    let seed_lo: i32 = input[0];
    let tick: i32 = input[8];
    if (seed_lo == 7) {
        output[0] = 99;
        output[4] = tick;
        output[8] = 7;
        output[12] = 0;
        return 99;
    } else {
        output[0] = 0;
        output[4] = tick;
        output[8] = 0;
        output[12] = 0;
        return 0;
    }
}
"#,
    )
    .unwrap();

    let out = Command::new(wrela_bin())
        .args([
            "test",
            bad_src.to_str().unwrap(),
            "--seeds",
            "20",
            "--ticks",
            "2",
        ])
        .current_dir(&root)
        .output()
        .expect("run wrela test on failing cartridge");
    assert!(!out.status.success(), "expected non-zero exit on DST failure");
    let js: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse failure json");
    assert_eq!(js["ok"], false);
    let fails = js["failures"].as_array().unwrap();
    assert_eq!(fails.len(), 1);
    assert_eq!(fails[0]["seed"], 7);
    assert_eq!(fails[0]["report"]["fail_code"], 99);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wrela_bench_and_tune_and_help_subcommands() {
    let root = repo_root();
    let dst_src = root.join("cartridges/std/dst.Wrela");

    // 1. `--help` exits 0
    let help = Command::new(wrela_bin())
        .arg("--help")
        .output()
        .expect("run wrela --help");
    assert!(help.status.success());

    // 2. `wrela bench`
    let bench = Command::new(wrela_bin())
        .args([
            "bench",
            dst_src.to_str().unwrap(),
            "--fn",
            "test_dst_prng_and_morton",
            "--iters",
            "200",
            "--clone-iters",
            "1000",
        ])
        .current_dir(&root)
        .output()
        .expect("run wrela bench");
    assert!(
        bench.status.success(),
        "wrela bench failed: {}",
        String::from_utf8_lossy(&bench.stderr)
    );
    let bjs: serde_json::Value = serde_json::from_slice(&bench.stdout).expect("parse bench json");
    assert_eq!(bjs["ok"], true);
    assert!(bjs["fuel_per_call"].as_u64().unwrap() > 0);
    assert!(bjs["calls_per_sec"].as_f64().unwrap() > 0.0);
    assert!(bjs["state_clone_ns_per_op"].as_f64().unwrap() > 0.0);
    assert!(bjs["state_restore_ns_per_op"].as_f64().unwrap() > 0.0);

    // 3. `wrela tune`
    let dir = tmp_dir("tune_sub");
    let src_path = dir.join("k.Wrela");
    let out_wasm = dir.join("k.wasm");
    std::fs::write(
        &src_path,
        "@pure fn opt_test(x : i32) -> i32 { if (1) { return x ^ x; } else { return x + 1; } }\n",
    )
    .unwrap();
    let tune = Command::new(wrela_bin())
        .args([
            "tune",
            src_path.to_str().unwrap(),
            "--target",
            "apple-m4",
            "--strict-prod",
            "--top-k",
            "16",
            "--repeats",
            "2",
            "--out",
            out_wasm.to_str().unwrap(),
        ])
        .current_dir(&root)
        .output()
        .expect("run wrela tune");
    assert!(
        tune.status.success(),
        "wrela tune failed: {}",
        String::from_utf8_lossy(&tune.stderr)
    );
    let tjs: serde_json::Value = serde_json::from_slice(&tune.stdout).expect("parse tune json");
    assert_eq!(tjs["bit_exact_verified"], true);
    assert!(tjs["winner"]["fuel_speedup"].as_f64().unwrap() > 1.0);
    assert!(out_wasm.is_file());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wrela_dst_subcommand_invokes_lean_compiler_dst() {
    let root = repo_root();
    let dst = Command::new(wrela_bin())
        .args(["dst", "--seeds", "24", "--workers", "2", "--no-sabotage", "--no-shrink-test"])
        .current_dir(&root)
        .output()
        .expect("run wrela dst");
    assert!(
        dst.status.success(),
        "wrela dst failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&dst.stdout),
        String::from_utf8_lossy(&dst.stderr)
    );
    let stdout = String::from_utf8_lossy(&dst.stdout);
    assert!(stdout.contains("DST PASS:"), "expected DST PASS in stdout: {stdout}");
}

#[test]
fn std_math_functions_verified_semantically_in_wasmtime() {
    let root = repo_root();
    let dir = tmp_dir("std_math_sem");
    let out_wasm = dir.join("math.wasm");

    let build = Command::new(wrela_bin())
        .args([
            "build",
            root.join("cartridges/std/math.Wrela").to_str().unwrap(),
            "--out",
            out_wasm.to_str().unwrap(),
        ])
        .current_dir(&root)
        .output()
        .expect("build std/math.Wrela");
    assert!(build.status.success());

    let wasm = std::fs::read(&out_wasm).unwrap();
    let host = wrela_host::WrelaHost::new_default().unwrap();
    let module = host.compile(&wasm).unwrap();
    let mut inst = module.instantiate().unwrap();

    // 1. 3D Morton encode/decode bijection over representative 10-bit coordinates
    for (x, y, z) in [(0u32, 0u32, 0u32), (13, 27, 41), (1023, 512, 1), (777, 333, 999)] {
        let enc = inst
            .call_args(
                "morton3d_encode",
                &[
                    wrela_host::ReturnVal::I32(x),
                    wrela_host::ReturnVal::I32(y),
                    wrela_host::ReturnVal::I32(z),
                ],
                100_000,
            )
            .unwrap()
            .return_val
            .unwrap();
        let dx = inst
            .call_args("morton3d_decode_x", &[enc], 100_000)
            .unwrap()
            .return_val
            .unwrap();
        let dy = inst
            .call_args("morton3d_decode_y", &[enc], 100_000)
            .unwrap()
            .return_val
            .unwrap();
        let dz = inst
            .call_args("morton3d_decode_z", &[enc], 100_000)
            .unwrap()
            .return_val
            .unwrap();
        assert_eq!(dx, wrela_host::ReturnVal::I32(x));
        assert_eq!(dy, wrela_host::ReturnVal::I32(y));
        assert_eq!(dz, wrela_host::ReturnVal::I32(z));
    }

    // 2. fix16 (Q8.8: 1.0 = 256): test non-trivial fractional points and exact rescaling
    for (a, b, t, expected) in [
        (256u32, 768u32, 128u32, 512u32), // 1.0 -> 3.0 @ 0.5 = 2.0
        (64, 192, 128, 128),              // 0.25 -> 0.75 @ 0.5 = 0.5
        (100, 300, 64, 150),              // 100 + 200 * 0.25 = 150
    ] {
        let lerp = inst
            .call_args(
                "fix16_lerp",
                &[
                    wrela_host::ReturnVal::I32(a),
                    wrela_host::ReturnVal::I32(b),
                    wrela_host::ReturnVal::I32(t),
                ],
                100_000,
            )
            .unwrap()
            .return_val
            .unwrap();
        assert_eq!(lerp, wrela_host::ReturnVal::I32(expected));
    }

    // 3. q15 (Q1.15: 0.5 = 16384): exact rescaled MAC AND signed INT16_MAX saturation
    let q15_ok = inst
        .call_args(
            "q15_mac",
            &[
                wrela_host::ReturnVal::I32(16384),
                wrela_host::ReturnVal::I32(16384),
                wrela_host::ReturnVal::I32(16384),
            ],
            100_000,
        )
        .unwrap()
        .return_val
        .unwrap();
    assert_eq!(q15_ok, wrela_host::ReturnVal::I32(24576)); // 0.5 + 0.5*0.5 = 0.75

    let q15_sat = inst
        .call_args(
            "q15_mac",
            &[
                wrela_host::ReturnVal::I32(30000),
                wrela_host::ReturnVal::I32(16384),
                wrela_host::ReturnVal::I32(16384),
            ],
            100_000,
        )
        .unwrap()
        .return_val
        .unwrap();
    assert_eq!(q15_sat, wrela_host::ReturnVal::I32(32767)); // saturates at INT16_MAX

    // 4. q12 (Q4.12: 0.5 = 2048): 0.5 * 0.5 = 0.25 = 1024
    let q12_res = inst
        .call_args(
            "q12_mul",
            &[
                wrela_host::ReturnVal::I32(2048),
                wrela_host::ReturnVal::I32(2048),
            ],
            100_000,
        )
        .unwrap()
        .return_val
        .unwrap();
    assert_eq!(q12_res, wrela_host::ReturnVal::I32(1024));

    // 5. bam16_wrap_delta: unsigned 16-bit angular difference
    let bam_res = inst
        .call_args(
            "bam16_wrap_delta",
            &[
                wrela_host::ReturnVal::I32(100),
                wrela_host::ReturnVal::I32(300),
            ],
            100_000,
        )
        .unwrap()
        .return_val
        .unwrap();
    assert_eq!(bam_res, wrela_host::ReturnVal::I32(200));

    // 6. fix16_clamp(1000, 100, 500) = 500
    let clamped = inst
        .call_args(
            "fix16_clamp",
            &[
                wrela_host::ReturnVal::I32(1000),
                wrela_host::ReturnVal::I32(100),
                wrela_host::ReturnVal::I32(500),
            ],
            100_000,
        )
        .unwrap()
        .return_val
        .unwrap();
    assert_eq!(clamped, wrela_host::ReturnVal::I32(500));

    // 7. v128_sadd16_lane0(30000, 30000) saturates at INT16_MAX = 32767
    let sat = inst
        .call_args(
            "v128_sadd16_lane0",
            &[
                wrela_host::ReturnVal::V128(30000u128),
                wrela_host::ReturnVal::V128(30000u128),
            ],
            100_000,
        )
        .unwrap()
        .return_val
        .unwrap();
    assert_eq!(sat, wrela_host::ReturnVal::I32(32767));

    // 8. v128_xor_popcnt_lane0(0b10101010, 0b11001100) = popcnt(0b01100110) = 4
    let ham = inst
        .call_args(
            "v128_xor_popcnt_lane0",
            &[
                wrela_host::ReturnVal::V128(0b1010_1010u128),
                wrela_host::ReturnVal::V128(0b1100_1100u128),
            ],
            100_000,
        )
        .unwrap()
        .return_val
        .unwrap();
    assert_eq!(ham, wrela_host::ReturnVal::I32(4));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wrela_test_negative_eval_mutation_and_broken_rewind_and_default_bench() {
    let root = repo_root();
    let dir = tmp_dir("neg_checks");

    // 1. Negative test: an `eval_*` probe that mutates `state[0]` must be caught!
    let mut_src = dir.join("bad_eval.Wrela");
    std::fs::write(
        &mut_src,
        r#"
@step fn test_ok() -> i32 {
    state[0] = state[0] + 1;
    output[0] = 0;
    return 0;
}
@step fn eval_bad_mutator() -> i32 {
    state[0] = state[0] ^ 12345;
    return 0;
}
"#,
    )
    .unwrap();
    let out1 = Command::new(wrela_bin())
        .args(["test", mut_src.to_str().unwrap(), "--seeds", "4", "--ticks", "2"])
        .current_dir(&root)
        .output()
        .expect("run bad eval test");
    assert!(!out1.status.success());
    let j1: serde_json::Value = serde_json::from_slice(&out1.stdout).unwrap();
    assert_eq!(j1["ok"], false);
    assert!(j1["eval_state_hash_mutations"].as_u64().unwrap() > 0);

    // 2. Negative test: broken `@reversible` inverse must fail `--replay` rewind check!
    let rev_src = dir.join("bad_rev.Wrela");
    std::fs::write(
        &rev_src,
        r#"
@step @reversible fn test_step() -> i32 {
    state[0] = state[0] + 5;
    output[0] = 0;
    return 0;
}
@step @reversible fn test_step_inv() -> i32 {
    state[0] = state[0] - 4;
    output[0] = 0;
    return 0;
}
"#,
    )
    .unwrap();
    let out2 = Command::new(wrela_bin())
        .args([
            "test",
            rev_src.to_str().unwrap(),
            "--replay",
            "1",
            "--dump-tick",
            "3",
            "--rewind-to",
            "1",
        ])
        .current_dir(&root)
        .output()
        .expect("run broken rewind test");
    assert!(!out2.status.success());
    let j2: serde_json::Value = serde_json::from_slice(&out2.stdout).unwrap();
    assert_eq!(j2["ok"], false);
    assert_eq!(j2["results"][0]["reversible_rewind_verified"], false);

    // 3. `wrela bench` with NO `--fn` cleanly skips parameterized exports (`splitmix64_mix(i64)`)
    //    and benchmarks a 0-arg export on `cartridges/std/dst.Wrela`.
    let out3 = Command::new(wrela_bin())
        .args([
            "bench",
            root.join("cartridges/std/dst.Wrela").to_str().unwrap(),
            "--iters",
            "50",
            "--clone-iters",
            "100",
        ])
        .current_dir(&root)
        .output()
        .expect("run default bench");
    assert!(out3.status.success(), "default bench failed: {}", String::from_utf8_lossy(&out3.stderr));
    let j3: serde_json::Value = serde_json::from_slice(&out3.stdout).unwrap();
    assert_eq!(j3["ok"], true);
    assert!(j3["fuel_per_call"].as_u64().unwrap() > 0);

    let _ = std::fs::remove_dir_all(&dir);
}
