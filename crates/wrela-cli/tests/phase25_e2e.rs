//! Phase 25 End-to-End Verification Suite:
//! Automatic Dual-Backend Synthesis (`--target both`), `tune` Soundness Separation,
//! Automatic Frontier Dispatch from `LowerTags`, and Declarative-by-Default Imperative Gate Closure.
//!
//! Verifies:
//! 1. Imperative gate closure: `wrela build`, `wrela tune`, `wrela test`, and `wrela bench`
//!    ALL reject raw imperative `while`/`load`/`store` CoreAST source by default, and ALL
//!    succeed when `--internal-core-ir` is explicitly passed.
//! 2. `wrela build <decl.Wrela> --target both` emits BOTH certified `.wasm` (`AuditWasm`)
//!    and `naga`-audited `.wgsl` (`AuditWGSL`) from one declarative source file, achieving
//!    bit-exact `Wasmtime == Apple Metal WebGPU` parity across multi-tick execution.
//! 3. `tune` separation (`tune_semantics_invariant`): removing or replacing a `tune` block
//!    (including compiling with `--strict-prod` + a certified RVSDG optimization trace)
//!    NEVER alters `stateHash`, `state`, `output`, or return values across Lean, Wasmtime,
//!    and Apple Metal WebGPU — while `--strict-prod` genuinely reduces deterministic fuel.
//! 4. Automatic declarative tuning with ZERO manual hints (`wrela tune --strict-prod` with
//!    zero `tune` blocks): automatically dispatches Tropical Farkas + SOS + HoloTree on
//!    every `shape`, Weyl + CliffordLane16 + tANS + LevinCascade on every `cortex`, and
//!    Light-Cone + ballistic/flux DefectM + STOKE MCMC + egg on every `dynamics`, producing
//!    a Lean-certified `--strict-prod` `.wasm` with strictly lower fuel than baseline!
//! 5. Declarative `wrela test` (multi-core seed spray checking `law_*` invariants &
//!    non-interference) and `wrela bench` work out-of-the-box with zero `--internal-core-ir`.

use std::path::PathBuf;
use std::process::Command;
use wrela_gpu::WrelaGpuHost;
use wrela_host::{MemoryLayout, WrelaHost};

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wrela_phase25_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn wrela_bin() -> &'static str {
    env!("CARGO_BIN_EXE_wrela")
}

/// Complete declarative `.Wrela 2.0` world exercising `shape`, `cortex`, `dynamics`
/// (`locality: 1`, `rewind: landauer`, bijective `shear`, conserving `flux`), `step`
/// (with redundant algebraic expressions for certified `--strict-prod` optimization),
/// `law`, `probe`, and optional `tune` block.
fn declarative_world_source(tune_section: &str) -> String {
    format!(
        r#"world Phase25AutoWorld {{
  index Cell = fin(4);
  index Edge = neighbors(Cell, radius: 1);
  pool Agent = active(max: 2);
  clock fast = @1x;
  field heat[Cell] : i32 = 16;
  field acc[Cell] : i32 = 0;
  entity body[Agent] {{
    pos : i32;
    vel : i32;
  }}
  channel obs[cap: 4] : i32 @output;
  shape room(p: vec3<fix16>) -> fix16 {{
    let b = box(8, 8, 8);
    let sp = sphere(2);
    eval(b \ sp, p);
  }}
  cortex ctrl[active: 1 .. 4] {{
    hot_state : 64B;
  }}
  step opt_bump(x: i32) -> i32 {{
    ((x & 255) + 0) + (x ^ x)
  }}
  dynamics phys @fast (locality: 1, rewind: landauer) {{
    for a: Agent {{
      let d = room(body[a].pos);
      let b = opt_bump(d);
      shear body[a].vel += b;
      shear body[a].pos += body[a].vel;
      push obs(body[a].pos);
    }}
    for c: Cell {{
      let h = opt_bump(heat[c]);
      shear acc[c] += h;
    }}
    for (u, v): Edge {{
      let q = (prev heat[u] - prev heat[v]) >> 2;
      flux heat[u -> v] = q;
    }}
  }}
  law heat_conserved {{
    reduce(+, 0, for c: Cell => heat[c]) == 64;
  }}
  probe acc_total {{
    reduce(+, 0, for c: Cell => acc[c]);
  }}
{tune_section}
}}
"#
    )
}

fn layout_from_json(v: &serde_json::Value) -> MemoryLayout {
    MemoryLayout {
        state_bytes: v["stateBytes"].as_u64().unwrap() as usize,
        input_bytes: v["inputBytes"].as_u64().unwrap() as usize,
        table_bytes: v["tableBytes"].as_u64().unwrap() as usize,
        output_bytes: v["outputBytes"].as_u64().unwrap() as usize,
        eval_bytes: v["evalBytes"].as_u64().unwrap() as usize,
        scratch_bytes: v["scratchBytes"].as_u64().unwrap() as usize,
        max_ast_nodes: MemoryLayout::default_micro().max_ast_nodes,
    }
}

#[test]
fn phase25_imperative_gate_enforced_across_all_cli_commands() {
    let dir = tmp_dir("imp_gate");
    let raw_src = dir.join("raw_imperative.Wrela");
    // Raw imperative CoreAST with `while` and raw segment `state[0]` load/store
    std::fs::write(
        &raw_src,
        r#"@step fn test_raw_imp() -> i32 {
    let i: i32 = 0;
    let acc: i32 = state[0];
    while (i < 4) {
        acc = acc + ((i & 255) + 0);
        i = i + 1;
    }
    state[0] = acc;
    output[0] = 0;
    return 0;
}
"#,
    )
    .unwrap();

    // 1. ALL FOUR user CLI commands MUST REJECT raw imperative source by default!
    for (name, args) in [
        ("build", vec!["build", raw_src.to_str().unwrap()]),
        ("tune", vec!["tune", raw_src.to_str().unwrap()]),
        (
            "test",
            vec![
                "test",
                raw_src.to_str().unwrap(),
                "--seeds",
                "2",
                "--ticks",
                "1",
            ],
        ),
        (
            "bench",
            vec![
                "bench",
                raw_src.to_str().unwrap(),
                "--iters",
                "4",
                "--warmup",
                "1",
            ],
        ),
    ] {
        let out = Command::new(wrela_bin())
            .args(&args)
            .output()
            .unwrap_or_else(|e| panic!("spawn wrela {name} failed: {e}"));
        assert!(
            !out.status.success(),
            "wrela {name} MUST reject raw imperative source without --internal-core-ir! stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 2. ALL FOUR user CLI commands MUST SUCCEED when `--internal-core-ir` is explicitly passed!
    let out_wasm = dir.join("raw_imp.wasm");
    let b_ok = Command::new(wrela_bin())
        .args([
            "build",
            raw_src.to_str().unwrap(),
            "--internal-core-ir",
            "--out",
            out_wasm.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        b_ok.status.success(),
        "wrela build --internal-core-ir failed: {}",
        String::from_utf8_lossy(&b_ok.stderr)
    );
    assert!(out_wasm.exists());

    let t_ok = Command::new(wrela_bin())
        .args([
            "test",
            raw_src.to_str().unwrap(),
            "--internal-core-ir",
            "--seeds",
            "4",
            "--ticks",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        t_ok.status.success(),
        "wrela test --internal-core-ir failed: {}",
        String::from_utf8_lossy(&t_ok.stderr)
    );

    let bn_ok = Command::new(wrela_bin())
        .args([
            "bench",
            raw_src.to_str().unwrap(),
            "--internal-core-ir",
            "--iters",
            "8",
            "--warmup",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        bn_ok.status.success(),
        "wrela bench --internal-core-ir failed: {}",
        String::from_utf8_lossy(&bn_ok.stderr)
    );

    let tu_ok = Command::new(wrela_bin())
        .args([
            "tune",
            raw_src.to_str().unwrap(),
            "--internal-core-ir",
            "--top-k",
            "4",
            "--repeats",
            "1",
        ])
        .output()
        .unwrap();
    assert!(
        tu_ok.status.success(),
        "wrela tune --internal-core-ir failed: {}",
        String::from_utf8_lossy(&tu_ok.stderr)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase25_build_target_both_and_tune_invariance_wasm_metal_parity() {
    let dir = tmp_dir("both_and_tune");
    let src_tuned = dir.join("world_tuned.Wrela");
    let src_stripped = dir.join("world_stripped.Wrela");
    let src_replaced = dir.join("world_replaced.Wrela");

    std::fs::write(
        &src_tuned,
        declarative_world_source("  tune fast_sched {\n    phys: light_cone(2) + stoke(32);\n  }"),
    )
    .unwrap();
    std::fs::write(&src_stripped, declarative_world_source("")).unwrap();
    std::fs::write(
        &src_replaced,
        declarative_world_source(
            "  tune alt_sched {\n    room: holo_tree(4);\n    ctrl: tans(6);\n    phys: light_cone(4) + stoke(64) + egg(16);\n  }",
        ),
    )
    .unwrap();

    // 1. `wrela build --target both` on tuned variant
    let wasm_t = dir.join("tuned.wasm");
    let wgsl_t = dir.join("tuned.wgsl");
    let out_t = Command::new(wrela_bin())
        .args([
            "build",
            src_tuned.to_str().unwrap(),
            "--target",
            "both",
            "--out",
            wasm_t.to_str().unwrap(),
            "--wgsl-out",
            wgsl_t.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_t.status.success(),
        "build --target both (tuned) failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out_t.stdout),
        String::from_utf8_lossy(&out_t.stderr)
    );
    let js_t: serde_json::Value = serde_json::from_slice(&out_t.stdout).unwrap();
    assert_eq!(js_t["ok"], true);
    assert_eq!(js_t["target"], "both");
    assert_eq!(js_t["zero_float_certified"], true);
    assert_eq!(js_t["tunes"].as_array().unwrap().len(), 1);
    let layout = layout_from_json(&js_t["layout"]);

    // 2. `wrela build --target both` on stripped (`tune`-removed) variant
    let wasm_s = dir.join("stripped.wasm");
    let wgsl_s = dir.join("stripped.wgsl");
    let out_s = Command::new(wrela_bin())
        .args([
            "build",
            src_stripped.to_str().unwrap(),
            "--target",
            "both",
            "--out",
            wasm_s.to_str().unwrap(),
            "--wgsl-out",
            wgsl_s.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out_s.status.success());
    let js_s: serde_json::Value = serde_json::from_slice(&out_s.stdout).unwrap();
    assert_eq!(js_s["tunes"].as_array().unwrap().len(), 0);
    // Dev wasm and wgsl MUST be byte-for-byte identical when `tune` is stripped!
    assert_eq!(
        std::fs::read(&wasm_t).unwrap(),
        std::fs::read(&wasm_s).unwrap(),
        "removing `tune` must not change lowered Wasm"
    );
    assert_eq!(
        std::fs::read_to_string(&wgsl_t).unwrap(),
        std::fs::read_to_string(&wgsl_s).unwrap(),
        "removing `tune` must not change lowered WGSL"
    );

    // 3. Auto-tune the replaced-`tune` variant with `--strict-prod` to get a certified
    //    optimized rewrite trace, then rebuild BOTH `.wasm` and `.wgsl` with `--strict-prod --target both`!
    let tune_out = Command::new(wrela_bin())
        .args([
            "tune",
            src_replaced.to_str().unwrap(),
            "--strict-prod",
            "--top-k",
            "16",
            "--repeats",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        tune_out.status.success(),
        "wrela tune --strict-prod (replaced) failed: stdout={} stderr={}",
        String::from_utf8_lossy(&tune_out.stdout),
        String::from_utf8_lossy(&tune_out.stderr)
    );
    let tune_js: serde_json::Value = serde_json::from_slice(&tune_out.stdout).unwrap();
    let opt_trace = tune_js["winner"]["trace"].as_str().unwrap().to_string();
    assert!(
        !opt_trace.is_empty(),
        "strict-prod winner trace must be non-empty"
    );

    let wasm_opt = dir.join("replaced_opt.wasm");
    let wgsl_opt = dir.join("replaced_opt.wgsl");
    let out_opt = Command::new(wrela_bin())
        .args([
            "build",
            src_replaced.to_str().unwrap(),
            "--target",
            "both",
            "--trace",
            &opt_trace,
            "--strict-prod",
            "--out",
            wasm_opt.to_str().unwrap(),
            "--wgsl-out",
            wgsl_opt.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_opt.status.success(),
        "build --target both --strict-prod failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out_opt.stdout),
        String::from_utf8_lossy(&out_opt.stderr)
    );
    let js_opt: serde_json::Value = serde_json::from_slice(&out_opt.stdout).unwrap();
    assert_eq!(js_opt["mode"], "optimized");
    assert_eq!(js_opt["zero_float_certified"], true);
    assert_ne!(
        std::fs::read(&wasm_opt).unwrap(),
        std::fs::read(&wasm_t).unwrap(),
        "strict-prod optimized Wasm must differ from unoptimized Dev Wasm"
    );

    // 4. Differential execution across Wasmtime AND Apple Metal WebGPU (`wrela-gpu`):
    //    Verify tuned-Dev, stripped-Dev, and replaced-Prod-Optimized ALL produce
    //    100% bit-exact identical stateHash, state, output, and return values across 6 ticks,
    //    AND strict fuel reduction on the optimized build!
    let host = WrelaHost::new_default().unwrap();
    let run_wasm = |bytes: &[u8]| -> (u64, Vec<u8>, Vec<u8>, u32, u64, Vec<u8>) {
        let m = host.compile(bytes).unwrap();
        let mut inst = m.instantiate_with_layout(layout).unwrap();
        inst.state_mut().fill(0);
        inst.input_mut().fill(0);
        inst.call_zero_args("init_world", 10_000_000).unwrap();
        let init_state = inst.state().to_vec();
        let mut total_fuel = 0u64;
        let mut last_ret = 0u32;
        for _ in 0..6 {
            let r = inst.call_zero_args("step_world", 10_000_000).unwrap();
            total_fuel += r.fuel_used;
            last_ret = match r.return_val {
                Some(wrela_host::ReturnVal::I32(v)) => v,
                other => panic!("unexpected ret: {other:?}"),
            };
        }
        let table = inst.table().to_vec();
        (
            inst.state_hash(),
            inst.state().to_vec(),
            inst.output().to_vec(),
            last_ret,
            total_fuel,
            init_state.into_iter().chain(table.into_iter()).collect(),
        )
    };

    let bytes_t = std::fs::read(&wasm_t).unwrap();
    let bytes_s = std::fs::read(&wasm_s).unwrap();
    let bytes_opt = std::fs::read(&wasm_opt).unwrap();

    let (h_t, st_t, out_b_t, ret_t, fuel_t, init_and_tbl) = run_wasm(&bytes_t);
    let (h_s, st_s, out_b_s, ret_s, _fuel_s, _) = run_wasm(&bytes_s);
    let (h_o, st_o, out_b_o, ret_o, fuel_o, _) = run_wasm(&bytes_opt);

    assert_eq!(h_t, h_s, "tune strip stateHash mismatch");
    assert_eq!(st_t, st_s, "tune strip state mismatch");
    assert_eq!(out_b_t, out_b_s, "tune strip output mismatch");
    assert_eq!(ret_t, ret_s, "tune strip return mismatch");

    assert_eq!(h_t, h_o, "tune replace + strict-prod stateHash mismatch");
    assert_eq!(st_t, st_o, "tune replace + strict-prod state mismatch");
    assert_eq!(
        out_b_t, out_b_o,
        "tune replace + strict-prod output mismatch"
    );
    assert_eq!(ret_t, ret_o, "tune replace + strict-prod return mismatch");
    assert!(
        fuel_o < fuel_t,
        "strict-prod optimized build must use strictly less fuel ({fuel_o} vs {fuel_t})"
    );

    // 5. Real Apple Metal WebGPU parity for BOTH Dev WGSL and Prod-Optimized WGSL!
    let init_state = &init_and_tbl[..layout.state_bytes];
    let init_table = &init_and_tbl[layout.state_bytes..];
    let init_input = vec![0u8; layout.input_bytes];
    for (label, wgsl_path) in [("dev_wgsl", &wgsl_t), ("opt_wgsl", &wgsl_opt)] {
        let wgsl_src = std::fs::read_to_string(wgsl_path).unwrap();
        let mut gpu = WrelaGpuHost::new(&wgsl_src, layout, init_table)
            .unwrap_or_else(|e| panic!("init WrelaGpuHost {label} failed: {e}"));
        gpu.write_state(init_state);
        let gpu_res = gpu
            .step_ticks(&init_input, 6)
            .unwrap_or_else(|e| panic!("gpu step_ticks {label} failed: {e}"));
        let gpu_out = gpu.read_output_bytes().unwrap();
        assert_eq!(
            gpu_res.state_hash, h_t,
            "{label} Metal GPU stateHash mismatch vs Wasmtime"
        );
        assert_eq!(
            gpu_res.ret_lo, ret_t,
            "{label} Metal GPU ret mismatch vs Wasmtime"
        );
        assert_eq!(
            gpu_out, out_b_t,
            "{label} Metal GPU output mismatch vs Wasmtime"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase25_automatic_declarative_tuning_zero_manual_hints_and_cli_test_bench() {
    let dir = tmp_dir("auto_tune");
    let src_no_hints = dir.join("world_zero_hints.Wrela");
    // ZERO `tune` blocks — 100% automatic dispatch from Lean `LowerTags`!
    std::fs::write(&src_no_hints, declarative_world_source("")).unwrap();

    // 1. `wrela tune --strict-prod` with ZERO manual hints
    let out_wasm = dir.join("auto_tuned.wasm");
    let tune_out = Command::new(wrela_bin())
        .args([
            "tune",
            src_no_hints.to_str().unwrap(),
            "--strict-prod",
            "--top-k",
            "16",
            "--repeats",
            "2",
            "--out",
            out_wasm.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        tune_out.status.success(),
        "wrela tune (zero manual hints) failed: stdout={} stderr={}",
        String::from_utf8_lossy(&tune_out.stdout),
        String::from_utf8_lossy(&tune_out.stderr)
    );
    assert!(out_wasm.exists());
    let rep: serde_json::Value = serde_json::from_slice(&tune_out.stdout).unwrap();
    assert_eq!(rep["bit_exact_verified"], true);
    let dev_fuel = rep["dev_baseline"]["total_fuel"].as_u64().unwrap();
    let win_fuel = rep["winner"]["metrics"]["total_fuel"].as_u64().unwrap();
    assert!(
        win_fuel < dev_fuel,
        "automatic declarative tuning must strictly reduce fuel (dev={dev_fuel}, winner={win_fuel})"
    );

    // Verify automatic frontier dispatch covered `shape`, `cortex`, and `dynamics` with zero manual hints!
    let disp = &rep["decl_dispatch"];
    assert_eq!(disp["world_name"], "Phase25AutoWorld");
    assert_eq!(disp["zero_manual_hints"], true);
    assert_eq!(disp["shapes"].as_array().unwrap().len(), 1);
    assert_eq!(disp["shapes"][0]["shape_name"], "room");
    assert!(disp["shapes"][0]["lowered_fn_cost"].as_u64().unwrap() > 0);
    assert_eq!(disp["shapes"][0]["sos_curvature_certified"], true);
    assert!(disp["shapes"][0]["tropical_farkas_certs"].as_u64().unwrap() >= 1);
    assert_eq!(disp["cortices"].as_array().unwrap().len(), 1);
    assert_eq!(disp["cortices"][0]["cortex_name"], "ctrl");
    assert!(disp["cortices"][0]["lowered_fn_cost"].as_u64().unwrap() > 0);
    assert!(
        disp["cortices"][0]["weyl_chambers_folded"]
            .as_u64()
            .unwrap()
            >= 1
    );
    assert!(
        disp["cortices"][0]["clifford16_xor_gates"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert_eq!(disp["cortices"][0]["tans_table_size"], 64);
    assert_eq!(disp["dynamics"].as_array().unwrap().len(), 1);
    assert_eq!(disp["dynamics"][0]["dynamics_name"], "phys");
    assert!(disp["dynamics"][0]["lowered_step_cost"].as_u64().unwrap() > 0);
    assert_eq!(disp["dynamics"][0]["inferred_locality_radius"], 1);
    assert!(
        disp["dynamics"][0]["light_cone_certs_verified"]
            .as_u64()
            .unwrap()
            >= 1,
        "Light-Cone scheduler must verify >= 1 pairwise separation cert"
    );
    assert_eq!(disp["dynamics"][0]["landauer_rewind_enabled"], true);
    assert_eq!(disp["dynamics"][0]["parallel_commutative"], true);
    assert!(disp["total_passes_dispatched"].as_u64().unwrap() >= 13);

    // 2. `wrela test` on declarative `.Wrela 2.0` world (verifies `law_heat_conserved` & non-interference!)
    let test_out = Command::new(wrela_bin())
        .args([
            "test",
            src_no_hints.to_str().unwrap(),
            "--seeds",
            "64",
            "--ticks",
            "4",
        ])
        .output()
        .unwrap();
    assert!(
        test_out.status.success(),
        "wrela test on declarative world failed: stdout={} stderr={}",
        String::from_utf8_lossy(&test_out.stdout),
        String::from_utf8_lossy(&test_out.stderr)
    );
    let test_js: serde_json::Value = serde_json::from_slice(&test_out.stdout).unwrap();
    assert_eq!(test_js["ok"], true);
    assert_eq!(test_js["total_runs"], 64);
    assert!(test_js["eval_probes_executed"].as_u64().unwrap() >= 256);
    assert_eq!(test_js["eval_state_hash_mutations"], 0);

    // 3. `wrela bench` on declarative `.Wrela 2.0` world
    let bench_out = Command::new(wrela_bin())
        .args([
            "bench",
            src_no_hints.to_str().unwrap(),
            "--iters",
            "64",
            "--warmup",
            "8",
        ])
        .output()
        .unwrap();
    assert!(
        bench_out.status.success(),
        "wrela bench on declarative world failed: stdout={} stderr={}",
        String::from_utf8_lossy(&bench_out.stdout),
        String::from_utf8_lossy(&bench_out.stderr)
    );
    let bench_js: serde_json::Value = serde_json::from_slice(&bench_out.stdout).unwrap();
    assert_eq!(bench_js["ok"], true);
    assert_eq!(bench_js["fn_name"], "step_world");
    assert!(bench_js["fuel_per_call"].as_u64().unwrap() > 0);

    // 4. `wrela test --replay` on declarative `.Wrela 2.0` world
    let replay_out = Command::new(wrela_bin())
        .args([
            "test",
            src_no_hints.to_str().unwrap(),
            "--replay",
            "0",
            "--dump-tick",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        replay_out.status.success(),
        "wrela test --replay on declarative world failed: stdout={} stderr={}",
        String::from_utf8_lossy(&replay_out.stdout),
        String::from_utf8_lossy(&replay_out.stderr)
    );
    let replay_js: serde_json::Value = serde_json::from_slice(&replay_out.stdout).unwrap();
    assert_eq!(replay_js["ok"], true);
    assert_eq!(replay_js["results"][0]["snapshot_rewind_verified"], true);
    assert_eq!(replay_js["results"][0]["eval_state_hash_mutations"], 0);

    // 5. `wrela bench --gpu` on declarative `.Wrela 2.0` world (exact Wasmtime == Metal parity!)
    let gpu_out = Command::new(wrela_bin())
        .args(["bench", src_no_hints.to_str().unwrap(), "--gpu"])
        .output()
        .unwrap();
    assert!(
        gpu_out.status.success(),
        "wrela bench --gpu on declarative world failed: stdout={} stderr={}",
        String::from_utf8_lossy(&gpu_out.stdout),
        String::from_utf8_lossy(&gpu_out.stderr)
    );
    let gpu_js: serde_json::Value = serde_json::from_slice(&gpu_out.stdout).unwrap();
    assert_eq!(gpu_js["ok"], true);
    assert_eq!(gpu_js["parity_exact"], true);
    assert_eq!(gpu_js["burst_parity_exact"], true);

    // 6. `wrela bench --scaling` on declarative `.Wrela 2.0` world
    let scale_out = Command::new(wrela_bin())
        .args([
            "bench",
            src_no_hints.to_str().unwrap(),
            "--scaling",
            "--iters",
            "16",
            "--clone-iters",
            "32",
        ])
        .output()
        .unwrap();
    assert!(
        scale_out.status.success(),
        "wrela bench --scaling on declarative world failed: stdout={} stderr={}",
        String::from_utf8_lossy(&scale_out.stdout),
        String::from_utf8_lossy(&scale_out.stderr)
    );
    let scale_js: serde_json::Value = serde_json::from_slice(&scale_out.stdout).unwrap();
    assert_eq!(scale_js["ok"], true);
    assert_eq!(scale_js["fn_name"], "step_world");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase25_multipage_declarative_world_replay_hash_gpu_scaling_and_tune() {
    let dir = tmp_dir("multipage");
    let src_big = dir.join("multipage_world.Wrela");
    // 4096 cells x 3 i32 fields (~49 KiB state + ~49 KiB scratch > 64 KiB = 2 Wasm pages!)
    // Also exercises state_bytes > 1024 B where a reduction over all 4096 cells feeds `acc`,
    // proving full-state snapshot rewind (not truncated to 1024 B) and exact hash parity!
    std::fs::write(
        &src_big,
        r#"world Phase25MultiPage {
  index Cell = fin(4096);
  clock fast = @1x;
  field heat[Cell] : i32 = 3;
  field acc[Cell] : i32 = 0;
  field aux[Cell] : i32 = 1;
  step bump(x: i32) -> i32 {
    (x & 255) + 0
  }
  dynamics phys @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      let b = bump(heat[c]);
      shear acc[c] += b;
      shear aux[c] ^= 1;
    }
  }
  law heat_const {
    reduce(+, 0, for c: Cell => heat[c]) == 12288;
  }
}
"#,
    )
    .unwrap();

    // 1. `wrela build --target both` verifies multi-page layout (> 64 KiB total)
    let wasm_p = dir.join("big.wasm");
    let wgsl_p = dir.join("big.wgsl");
    let b_out = Command::new(wrela_bin())
        .args([
            "build",
            src_big.to_str().unwrap(),
            "--target",
            "both",
            "--out",
            wasm_p.to_str().unwrap(),
            "--wgsl-out",
            wgsl_p.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        b_out.status.success(),
        "multipage build failed: {}",
        String::from_utf8_lossy(&b_out.stderr)
    );
    let b_js: serde_json::Value = serde_json::from_slice(&b_out.stdout).unwrap();
    let lay = layout_from_json(&b_js["layout"]);
    assert!(lay.state_bytes > 1024, "expected state_bytes > 1024, got {}", lay.state_bytes);
    assert!(
        lay.wasm_pages() >= 2,
        "expected multi-page layout (>= 2 Wasm pages), got {} ({} bytes)",
        lay.wasm_pages(),
        lay.total_bytes()
    );

    // 2. `wrela test` seed spray on multi-page world
    let t_out = Command::new(wrela_bin())
        .args([
            "test",
            src_big.to_str().unwrap(),
            "--seeds",
            "4",
            "--ticks",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        t_out.status.success(),
        "multipage wrela test failed: stdout={} stderr={}",
        String::from_utf8_lossy(&t_out.stdout),
        String::from_utf8_lossy(&t_out.stderr)
    );

    // 3. `wrela test --replay 42 --dump-tick 0` and `wrela bench --gpu` MUST report
    //    the EXACT SAME `state_hash` (proving no 1024 B hash truncation)!
    let r_out = Command::new(wrela_bin())
        .args([
            "test",
            src_big.to_str().unwrap(),
            "--replay",
            "42",
            "--dump-tick",
            "0",
        ])
        .output()
        .unwrap();
    assert!(
        r_out.status.success(),
        "multipage wrela test --replay (tick 0) failed: stdout={} stderr={}",
        String::from_utf8_lossy(&r_out.stdout),
        String::from_utf8_lossy(&r_out.stderr)
    );
    let r_js: serde_json::Value = serde_json::from_slice(&r_out.stdout).unwrap();
    assert_eq!(r_js["ok"], true);
    assert_eq!(r_js["results"][0]["snapshot_rewind_verified"], true);
    let replay_hash = r_js["results"][0]["state_hash_at_dump"]
        .as_str()
        .unwrap()
        .trim_start_matches("0x")
        .to_string();

    // Multi-tick replay rewind across bytes > 1024
    let r2_out = Command::new(wrela_bin())
        .args([
            "test",
            src_big.to_str().unwrap(),
            "--replay",
            "0",
            "--dump-tick",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        r2_out.status.success(),
        "multipage wrela test --replay (tick 2) failed: stdout={} stderr={}",
        String::from_utf8_lossy(&r2_out.stdout),
        String::from_utf8_lossy(&r2_out.stderr)
    );
    let r2_js: serde_json::Value = serde_json::from_slice(&r2_out.stdout).unwrap();
    assert_eq!(r2_js["ok"], true);
    assert_eq!(r2_js["results"][0]["snapshot_rewind_verified"], true);

    // 4. `wrela bench --gpu` on multi-page world: exact Wasmtime == Metal GPU == Replay hash!
    let g_out = Command::new(wrela_bin())
        .args(["bench", src_big.to_str().unwrap(), "--gpu"])
        .output()
        .unwrap();
    assert!(
        g_out.status.success(),
        "multipage wrela bench --gpu failed: stdout={} stderr={}",
        String::from_utf8_lossy(&g_out.stdout),
        String::from_utf8_lossy(&g_out.stderr)
    );
    let g_js: serde_json::Value = serde_json::from_slice(&g_out.stdout).unwrap();
    assert_eq!(g_js["ok"], true);
    assert_eq!(g_js["parity_exact"], true);
    assert_eq!(
        g_js["wasm_state_hash"].as_str().unwrap(),
        replay_hash,
        "wrela test --replay state_hash_at_dump must exactly match wrela bench --gpu wasm_state_hash"
    );

    // 5. `wrela bench` & `wrela bench --scaling` on multi-page world
    let bn_out = Command::new(wrela_bin())
        .args([
            "bench",
            src_big.to_str().unwrap(),
            "--iters",
            "4",
            "--warmup",
            "1",
            "--clone-iters",
            "16",
        ])
        .output()
        .unwrap();
    assert!(
        bn_out.status.success(),
        "multipage wrela bench failed: {}",
        String::from_utf8_lossy(&bn_out.stderr)
    );
    let sc_out = Command::new(wrela_bin())
        .args([
            "bench",
            src_big.to_str().unwrap(),
            "--scaling",
            "--iters",
            "4",
            "--clone-iters",
            "16",
        ])
        .output()
        .unwrap();
    assert!(
        sc_out.status.success(),
        "multipage wrela bench --scaling failed: {}",
        String::from_utf8_lossy(&sc_out.stderr)
    );

    // 6. `wrela tune --strict-prod` on multi-page world
    let tu_out = Command::new(wrela_bin())
        .args([
            "tune",
            src_big.to_str().unwrap(),
            "--strict-prod",
            "--top-k",
            "8",
            "--repeats",
            "1",
        ])
        .output()
        .unwrap();
    assert!(
        tu_out.status.success(),
        "multipage wrela tune --strict-prod failed: stdout={} stderr={}",
        String::from_utf8_lossy(&tu_out.stdout),
        String::from_utf8_lossy(&tu_out.stderr)
    );
    let tu_js: serde_json::Value = serde_json::from_slice(&tu_out.stdout).unwrap();
    assert_eq!(tu_js["bit_exact_verified"], true);
    assert!(
        tu_js["winner"]["metrics"]["total_fuel"].as_u64().unwrap()
            < tu_js["dev_baseline"]["total_fuel"].as_u64().unwrap()
    );

    let _ = std::fs::remove_dir_all(&dir);
}
