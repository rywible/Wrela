use std::collections::HashMap;
use std::path::PathBuf;

use wrela_runtime::{verify_file_o0_vs_o2, verify_source_o0_vs_o2, VerifyConfig, WrelaEngine};
use wrelac::egraph::Profile;
use wrelac::{CompileOptions, OptLevel};

fn repo_path(rel: &str) -> PathBuf {
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            candidates.push(p.to_path_buf());
        }
    }
    for start in candidates {
        for anc in start.ancestors() {
            if anc.join("Cargo.toml").is_file() && anc.join("examples").is_dir() {
                let p = anc.join(rel);
                if p.exists() {
                    return p;
                }
            }
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(rel)
}

#[test]
fn runs_cartridge_segments_snapshots_and_rollback_in_wasmtime() {
    let engine = WrelaEngine::new().expect("wasmtime engine init");
    let opts = CompileOptions::default();
    let (compiled, mut cart) = engine
        .compile_and_load_file(&repo_path("examples/cartridge_segments.Wrela"), &opts, 10_000_000)
        .expect("load cartridge");

    // Verify auto-exported state_ptr() and state_len() match MemoryLayout exactly
    assert_eq!(cart.call_i32("state_ptr", &[]).unwrap() as u32, compiled.layout.state.base);
    assert_eq!(cart.call_i32("state_len", &[]).unwrap() as u32, compiled.layout.state.len);

    cart.call_void("init_cartridge").unwrap();
    let h_init = cart.state_hash().unwrap();
    let snap0 = cart.snapshot_state().unwrap();

    // Host writes `input buffer action`: impulse = 65536 (1.0 in fix16), drag_idx = 1 (0.95)
    cart.write_i32_buffer("action", &[65536, 1]).unwrap();
    let pos1 = cart.call_i32("step_cartridge", &[]).unwrap();
    let pos2 = cart.call_i32("step_cartridge", &[]).unwrap();
    assert_eq!(pos1, 62259);
    assert!(pos2 > pos1);

    let h_after = cart.state_hash().unwrap();
    assert_ne!(h_init, h_after, "state_hash must change after stepping");
    let obs = cart.read_i32_buffer("obs").unwrap();
    assert_eq!(obs[0], pos2);
    assert_eq!(obs[2], 2);

    // Restore snapshot -> state_hash & replay must be bit-identical!
    cart.restore_state(&snap0).unwrap();
    assert_eq!(cart.state_hash().unwrap(), h_init);
    let pos1_replay = cart.call_i32("step_cartridge", &[]).unwrap();
    let pos2_replay = cart.call_i32("step_cartridge", &[]).unwrap();
    assert_eq!(pos1_replay, pos1);
    assert_eq!(pos2_replay, pos2);
    assert_eq!(cart.state_hash().unwrap(), h_after);
}

#[test]
fn enforces_checked_bounds_traps_and_fuel_sandbox_in_memory() {
    let engine = WrelaEngine::new().expect("wasmtime engine init");
    let mut vfs = HashMap::new();
    vfs.insert(
        "math_inc.Wrela".to_string(),
        "inline fn bump(v: i32) -> i32 { v + 1 }".to_string(),
    );
    let src = r#"
        use "math_inc.Wrela";
        state buffer arr[4]: i32;
        export fn write_at(idx: i32, val: i32) -> i32 {
            arr[idx] = bump(val);
            arr[idx]
        }
        export fn spin(iters: i32) -> i32 {
            let mut i: i32 = 0;
            let mut acc: i32 = 0;
            while i < iters {
                acc = acc + i;
                i += 1;
            }
            acc
        }
    "#;

    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: true,
        ..CompileOptions::default()
    };
    let (_compiled, mut cart) = engine
        .compile_and_load_in_memory("inner_sim.Wrela", src, &vfs, &opts, 1_000_000)
        .expect("in-memory compile+load");

    // In-bounds access succeeds
    assert_eq!(cart.call_i32("write_at", &[3, 41]).unwrap(), 42);
    // Out-of-bounds positive & negative indices trap deterministically under --checked
    assert!(cart.call_i32("write_at", &[4, 10]).is_err());
    assert!(cart.call_i32("write_at", &[-1, 10]).is_err());

    // Strict fuel sandbox traps runaway loops deterministically
    cart.set_fuel(500).unwrap();
    let fuel_err = cart.call_i32("spin", &[100_000]).expect_err("runaway loop must exhaust fuel");
    assert!(fuel_err.contains("trapped"), "got: {fuel_err}");
}

#[test]
fn differential_verifies_o0_vs_o2_across_all_examples() {
    let examples = [
        "examples/kernels.Wrela",
        "examples/linear_and_reversible.Wrela",
        "examples/slices_and_simd_opt.Wrela",
        "examples/lifting53_demo.Wrela",
        "examples/spectral8_demo.Wrela",
        "examples/wrapping_math_and_bijections.Wrela",
        "examples/cartridge_segments.Wrela",
    ];
    let cfg = VerifyConfig {
        profile: Profile::Cpu,
        seeds: 16,
        fuel_per_call: 50_000_000,
        bounds_checked: false,
        ..VerifyConfig::default()
    };
    for ex in examples {
        let rep = verify_file_o0_vs_o2(&repo_path(ex), &cfg)
            .unwrap_or_else(|e| panic!("differential verify failed for {ex}: {e}"));
        assert!(rep.funcs_tested > 0, "{ex} tested 0 functions");
        assert!(rep.calls_verified > 0, "{ex} verified 0 calls");
    }

    // Also verify `--checked` mode matches between -O0 and -O2 (including trap parity!)
    let checked_src = "
        state buffer data[4]: i32;
        export fn touch(i: i32, x: i32) -> i32 {
            data[i] = x * 255;
            data[i]
        }
    ";
    let checked_cfg = VerifyConfig {
        bounds_checked: true,
        seeds: 12,
        ..VerifyConfig::default()
    };
    let rep = verify_source_o0_vs_o2(checked_src, "checked_diff.Wrela", &checked_cfg)
        .expect("checked -O0 vs -O2 verify should pass");
    assert!(rep.traps_matched > 0, "expected matching OOB traps between -O0 and -O2");
    assert!(rep.state_hashes_matched > 0, "expected matching state hashes on in-bounds calls");
}

#[test]
fn end_to_end_wasmtime_parity_for_soa_simd_diff_ad_and_wrela_micro() {
    use wrelac::compile_ir_module;
    use wrelac::micro::*;

    let engine = WrelaEngine::new().expect("engine");

    // 1. SoA + par_for SIMD128 auto-vectorized physics cartridge: -O0 vs -O2 bit-exact in Wasmtime
    let soa_src = "
        state soa bodies[10] {
            x: fix16,
            vx: fix16,
            drag: fix16,
        }
        @step export fn init() {
            for i in 0..10 {
                bodies.x[i] = i * 65536;
                bodies.vx[i] = (i + 2) * 32768;
                bodies.drag[i] = 63000;
            }
        }
        @step export fn step() {
            par_for i in 0..10 {
                let nv: fix16 = bodies.vx[i] * bodies.drag[i];
                bodies.vx[i] = nv;
                bodies.x[i] = bodies.x[i] + (nv >> 5);
            }
        }
        @observe export fn checksum() -> i32 {
            let mut s: i32 = 0;
            for i in 0..10 { s = s + bodies.x[i]; }
            s
        }
    ";
    let rep = verify_source_o0_vs_o2(soa_src, "soa_rt.Wrela", &VerifyConfig::default())
        .expect("SoA + par_for SIMD128 -O0 vs -O2 parity failed in Wasmtime");
    assert!(rep.state_hashes_matched > 0);

    // 2. `@diff` forward-mode integer AD executed in Wasmtime
    let diff_src = "
        @diff
        export fn poly_sim(x: fix16, a: fix16) -> fix16 {
            let mut p: fix16 = x;
            for t in 0..8 {
                p = p + (p * a >> 3);
            }
            p
        }
    ";
    let diff_out = wrelac::compile_source(diff_src, "diff_rt.Wrela", &CompileOptions::default()).unwrap();
    let mut diff_cart = engine.load_compiled(&diff_out, 5_000_000).unwrap();
    let x0 = 65536;
    let a0 = 16384;
    let dp_dx = diff_cart.call_i32("diff_poly_sim", &[x0, 65536, a0, 0]).unwrap();
    let eps = 2048;
    let hi = diff_cart.call_i32("poly_sim", &[x0 + eps, a0]).unwrap();
    let lo = diff_cart.call_i32("poly_sim", &[x0 - eps, a0]).unwrap();
    let fd = (hi - lo) * (65536 / (2 * eps));
    assert!((dp_dx - fd).abs() < 256, "Wasmtime @diff={dp_dx} vs FD={fd}");

    // 3. `Wrela-Micro` Tier-0 Rust vs Tier-1 Audited WASM in Wasmtime (56-tick rollout, 0 LSB diff!)
    let mp = MicroProg::new(vec![
        MicroOp::PushConst(-642253),
        MicroOp::AddAy,
        MicroOp::PushVz,
        MicroOp::PushConst(39322),
        MicroOp::Q16Mul,
        MicroOp::AddAx,
        MicroOp::PushVx,
        MicroOp::PushVx,
        MicroOp::Abs,
        MicroOp::Q16Mul,
        MicroOp::PushConst(9175),
        MicroOp::Q16Mul,
        MicroOp::Neg,
        MicroOp::AddAx,
    ]);
    let st0 = MicroState {
        x: 0,
        y: 98304,
        z: 39322,
        vx: 131072,
        vy: 196608,
        vz: 327680,
        mass: 65536,
        temp: 0,
        charge: 0,
    };
    let mut st_tier0 = st0;
    rollout_tier0(&mp, &mut st_tier0, 56, 11796).unwrap();

    let ir_mod = lower_micro_to_ir(&mp).unwrap();
    let compiled = compile_ir_module(ir_mod, &CompileOptions::default()).unwrap();
    assert!(compiled.audit.as_ref().unwrap().is_compliant());
    let mut cart = engine.load_compiled(&compiled, 5_000_000).unwrap();
    cart.write_i32_buffer("micro_state", &st0.to_array()).unwrap();
    cart.call_void_i32("rollout_micro", &[56, 11796]).unwrap();
    let st_wasm = cart.read_i32_buffer("micro_state").unwrap();
    assert_eq!(st_wasm.as_slice(), &st_tier0.to_array(), "Wrela-Micro Tier-0 vs Wasmtime Tier-1 must be 0-LSB bit-exact!");
}

#[test]
fn circuit_plan_phases_3_to_6_and_section2_end_to_end_in_wasmtime() {
    use wrelac::{compile_source, CompileOptions, OptLevel};

    let engine = WrelaEngine::new().expect("engine");
    let o0 = CompileOptions { opt_level: OptLevel::O0, ..CompileOptions::default() };
    let o2 = CompileOptions { opt_level: OptLevel::O2, ..CompileOptions::default() };

    // ------------------------------------------------------------------------
    // 1. Phase 3 + Section 2.5: 2-input @lut4 inside `for` loop, tropical + i16x8 par_for
    // ------------------------------------------------------------------------
    let p3_src = "
        memory 1;
        input buffer in_a[16]: i32;
        input buffer in_b[16]: i32;
        output buffer out_lut[16]: i32;
        output buffer out_narrow[16]: i32;

        export fn run_lut_loop() {
            for i in 0..16 {
                let a: i32 = in_a[i] & 3;
                let b: i32 = in_b[i] & 3;
                out_lut[i] = clamp(a * 17 + b * 9 - 25, -100, 100);
            }
        }

        export fn run_narrow() {
            par_for i in 0..16 {
                let x: i32 = clamp(in_a[i], -1000, 1000);
                let y: i32 = clamp(in_b[i], -1000, 1000);
                out_narrow[i] = min(x + 50, y + 50) + max(x, y);
            }
        }
    ";
    let c3_o0 = compile_source(p3_src, "p3.Wrela", &o0).expect("compile p3 O0");
    let c3_o2 = compile_source(p3_src, "p3.Wrela", &o2).expect("compile p3 O2");
    assert!(c3_o2.audit.as_ref().unwrap().is_compliant());
    assert!(
        c3_o2.opt_stats.lut4_lowered >= 1,
        "2-input @lut4 inside for loop must lower to i8x16.swizzle: {:?}",
        c3_o2.opt_stats
    );
    assert!(
        c3_o2.opt_stats.par_for_narrowed_i16x8 >= 1,
        "bounded par_for must narrow to 8-wide i16x8: {:?}",
        c3_o2.opt_stats
    );

    let mut m3_0 = engine.load_compiled(&c3_o0, 5_000_000).unwrap();
    let mut m3_2 = engine.load_compiled(&c3_o2, 5_000_000).unwrap();
    let test_a = [
        i32::MIN, i32::MAX, -1500, 1500, 0, 1, 2, 3,
        -7, 14, 999, -999, 123456, -654321, 5, 11,
    ];
    let test_b = [
        i32::MAX, i32::MIN, 2000, -2000, 3, 2, 1, 0,
        42, -42, 777, -777, -10, 10, 8, 15,
    ];
    for m in [&mut m3_0, &mut m3_2] {
        m.write_i32_buffer("in_a", &test_a).unwrap();
        m.write_i32_buffer("in_b", &test_b).unwrap();
        m.call_void("run_lut_loop").unwrap();
        m.call_void("run_narrow").unwrap();
    }
    assert_eq!(m3_0.read_i32_buffer("out_lut").unwrap(), m3_2.read_i32_buffer("out_lut").unwrap());
    assert_eq!(m3_0.read_i32_buffer("out_narrow").unwrap(), m3_2.read_i32_buffer("out_narrow").unwrap());

    // ------------------------------------------------------------------------
    // 2. Phase 4 + Sections 2.2, 2.3, 2.4:
    //    Interprocedural COI @slice + 1D halo stencil fusion + counted `fused_tick_n(n)`
    // ------------------------------------------------------------------------
    let p4_src = "
        memory 1;
        state buffer ball_x[1]: i32;
        state buffer ball_v[1]: i32;
        state buffer dust[8]: i32;
        input buffer src_arr[32]: i32;
        scratch buffer halo_tmp[32]: i32;
        output buffer goal_out[1]: i32;
        output buffer stencil_out[32]: i32;

        fn dead_dust_helper() {
            for i in 0..8 {
                dust[i] = dust[i] * 3 + i + 7;
            }
        }

        fn live_ball_helper() {
            ball_v[0] = ball_v[0] - 5;
            ball_x[0] = ball_x[0] + ball_v[0];
        }

        @slice(goal_out)
        @fuse_ticks(4)
        export fn sim_tick() {
            dead_dust_helper();
            live_ball_helper();
            goal_out[0] = ball_x[0];
        }

        export fn run_halo_stencil() {
            for i in 0..32 {
                halo_tmp[i] = (src_arr[i] * 3) + 5;
            }
            for i in 1..31 {
                stencil_out[i] = halo_tmp[i - 1] + (halo_tmp[i] << 1) + halo_tmp[i + 1];
            }
        }
    ";
    let c4_o0 = compile_source(p4_src, "p4.Wrela", &o0).expect("compile p4 O0");
    let c4_o2 = compile_source(p4_src, "p4.Wrela", &o2).expect("compile p4 O2");
    assert!(c4_o2.audit.as_ref().unwrap().is_compliant());
    assert!(
        c4_o2.opt_stats.coi_ops_removed > 0,
        "interprocedural COI @slice must remove dead_dust_helper call: {:?}",
        c4_o2.opt_stats
    );
    assert!(
        c4_o2.opt_stats.bufs_fused >= 1,
        "1D bounded-halo stencil must fuse halo_tmp via shift registers: {:?}",
        c4_o2.opt_stats
    );
    assert!(c4_o2.opt_stats.ticks_fused >= 1);

    let mut m4_0 = engine.load_compiled(&c4_o0, 5_000_000).unwrap();
    let mut m4_2 = engine.load_compiled(&c4_o2, 5_000_000).unwrap();
    let mut m4_slice = engine.load_compiled(&c4_o2, 5_000_000).unwrap();

    // Check 1D halo stencil 0-LSB parity in Wasmtime
    let s_in: Vec<i32> = (0..32).map(|i| (i * 19 - 100) as i32).collect();
    m4_0.write_i32_buffer("src_arr", &s_in).unwrap();
    m4_2.write_i32_buffer("src_arr", &s_in).unwrap();
    m4_0.call_void("run_halo_stencil").unwrap();
    m4_2.call_void("run_halo_stencil").unwrap();
    assert_eq!(
        m4_0.read_i32_buffer("stencil_out").unwrap(),
        m4_2.read_i32_buffer("stencil_out").unwrap(),
        "fused 1D halo stencil must match -O0 bit-for-bit in Wasmtime!"
    );

    // Check counted `fused_sim_tick_n(13)` (3*4 + 1 tail) vs 13 sequential -O0 calls AND `slice_sim_tick` in Wasmtime!
    for m in [&mut m4_0, &mut m4_2, &mut m4_slice] {
        m.write_i32_buffer("ball_x", &[1000]).unwrap();
        m.write_i32_buffer("ball_v", &[75]).unwrap();
        m.write_i32_buffer("dust", &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    }
    for _ in 0..13 {
        m4_0.call_void("sim_tick").unwrap();
        m4_slice.call_void("slice_sim_tick").unwrap();
    }
    m4_2.call_void_i32("fused_sim_tick_n", &[13]).unwrap();
    assert_eq!(
        m4_0.call_i32("state_hash", &[]).unwrap(),
        m4_2.call_i32("state_hash", &[]).unwrap(),
        "fused_sim_tick_n(13) must match 13 sequential -O0 ticks bit-for-bit in Wasmtime!"
    );
    assert_eq!(
        m4_0.read_i32_buffer("goal_out").unwrap(),
        m4_slice.read_i32_buffer("goal_out").unwrap(),
        "interprocedural slice_sim_tick must match goal_out bit-for-bit in Wasmtime!"
    );
    // Verify `slice_sim_tick` truly skipped `dead_dust_helper` (dust unchanged!)
    assert_eq!(
        m4_slice.read_i32_buffer("dust").unwrap(),
        vec![1, 2, 3, 4, 5, 6, 7, 8]
    );

    // ------------------------------------------------------------------------
    // 3. Phase 5 + Section 2.7: Inline IR reflection inside runtime functions in Wasmtime
    // ------------------------------------------------------------------------
    let p5_src = "
        memory 1;
        state buffer q[2]: i32;
        state buffer p[2]: i32;

        export fn symp_k() {
            p[0] = p[0] + (q[0] >> 2);
            q[0] = q[0] + p[0];
        }

        export fn runtime_state_bytes() -> i32 { @state_bytes() }
        export fn runtime_wcet() -> i32 { @wcet(symp_k) }
        export fn runtime_is_rev() -> i32 { @is_reversible(symp_k) }
        export fn runtime_erased() -> i32 { @max_erased_bits(symp_k) }
    ";
    let c5 = compile_source(p5_src, "p5.Wrela", &o2).expect("compile p5");
    assert!(c5.audit.as_ref().unwrap().is_compliant());
    let mut m5 = engine.load_compiled(&c5, 5_000_000).unwrap();
    assert_eq!(m5.call_i32("runtime_state_bytes", &[]).unwrap(), m5.layout().state.len as i32);
    assert!(m5.call_i32("runtime_wcet", &[]).unwrap() > 0);
    assert_eq!(m5.call_i32("runtime_is_rev", &[]).unwrap(), 1);
    assert_eq!(m5.call_i32("runtime_erased", &[]).unwrap(), 0);

    // ------------------------------------------------------------------------
    // 4. Phase 6 + Sections 2.1 & 2.6 in Wasmtime:
    //    - Bit-packed shift-damping `@reversible_step` (1 bit/tick => 32 B for 256 ticks!)
    //    - Mixed-width dissipative `@reversible_step` (u8, u16, i32, i64, v128 + underflow trap)
    //    - `@bounds_fn` with `if` branch + `for` loop
    //    - `@adjoint` with `if` branch + `for` loop + tiny-gradient Q32 split-QMul
    // ------------------------------------------------------------------------
    let p6_bit_src = "
        memory 2;
        state buffer q[1]: i32;
        state buffer v[1]: i32;

        @reversible_step
        export fn damped_shift_step() {
            v[0] = v[0] >> 1;
            q[0] = q[0] + v[0];
        }

        comptime_assert(@max_erased_bits(damped_shift_step) == 1, \"damped_shift_step erases exactly 1 bit/tick\");
    ";
    let c6b = compile_source(p6_bit_src, "p6_bit.Wrela", &o2).expect("compile bitpacked rev");
    assert!(c6b.audit.as_ref().unwrap().is_compliant());
    let mut m6b = engine.load_compiled(&c6b, 50_000_000).unwrap();
    // Test with negative velocity & full-range bits so arithmetic right-shift sign extension is exercised!
    m6b.write_i32_buffer("q", &[123456]).unwrap();
    m6b.write_i32_buffer("v", &[-987654321]).unwrap();
    let hb0 = m6b.call_i32("state_hash", &[]).unwrap();
    for _ in 0..256 {
        m6b.call_void("damped_shift_step_rev").unwrap();
    }
    assert_eq!(
        m6b.call_i32("rev_hist_bytes", &[]).unwrap(),
        32,
        "256 ticks of 1-bit shift erasure must use EXACTLY 32 bytes (256 bits) in Wasmtime!"
    );
    for _ in 0..256 {
        m6b.call_void("inv_damped_shift_step").unwrap();
    }
    assert_eq!(m6b.call_i32("rev_hist_bytes", &[]).unwrap(), 0);
    assert_eq!(m6b.call_i32("state_hash", &[]).unwrap(), hb0);
    assert_eq!(m6b.read_i32_buffer("q").unwrap(), vec![123456]);
    assert_eq!(m6b.read_i32_buffer("v").unwrap(), vec![-987654321]);

    // Branching + looped `@bounds_fn` and `@adjoint` + tiny-gradient Q32 test in Wasmtime!
    let p6_ad_src = "
        @bounds_fn
        export fn branch_loop_sdf(x: i32, y: i32) -> i32 {
            let mut acc: i32 = x;
            for i in 0..3 {
                if acc > 0 {
                    acc = acc + y;
                } else {
                    acc = acc - y;
                }
            }
            acc
        }

        @diff
        @adjoint
        export fn branch_loop_q16(a: i32, b: i32) -> i32 {
            let mut s: i32 = a;
            for i in 0..3 {
                if s > 0 {
                    s = qmul(s, b, 16) + a;
                } else {
                    s = qmul(s, b, 16) - a;
                }
            }
            s
        }

        @adjoint
        export fn tiny_grad_chain(x: i32) -> i32 {
            // Multiply by 0.0625 (4096 in Q16) four times => derivative = (1/16)^4 = 1/65536 = 1 LSB in Q16!
            // Old `(adj >> 16) * b` would underflow to 0 on step 3; split-Q32 preserves exact 1 LSB!
            let s1: i32 = qmul(x, 4096, 16);
            let s2: i32 = qmul(s1, 4096, 16);
            let s3: i32 = qmul(s2, 4096, 16);
            qmul(s3, 4096, 16)
        }
    ";
    let c6a = compile_source(p6_ad_src, "p6_ad.Wrela", &o2).expect("compile p6_ad");
    assert!(c6a.audit.as_ref().unwrap().is_compliant());
    let mut m6a = engine.load_compiled(&c6a, 10_000_000).unwrap();

    // Verify `bounds_branch_loop_sdf` in Wasmtime encloses every sampled point in [-10, 20] x [-5, 15]
    let packed = m6a
        .call_raw(
            "bounds_branch_loop_sdf",
            &[
                wasmtime::Val::I32(-10),
                wasmtime::Val::I32(20),
                wasmtime::Val::I32(-5),
                wasmtime::Val::I32(15),
            ],
        )
        .unwrap()[0]
        .unwrap_i64();
    let blo = (packed as u32) as i32;
    let bhi = ((packed >> 32) as u32) as i32;
    for x in (-10..=20).step_by(5) {
        for y in (-5..=15).step_by(5) {
            let v = m6a.call_i32("branch_loop_sdf", &[x, y]).unwrap();
            assert!(v >= blo && v <= bhi, "Wasmtime bounds [{blo}, {bhi}] missed ({x}, {y})={v}");
        }
    }

    // Verify `adjoint_branch_loop_q16` matches `diff_branch_loop_q16` in Wasmtime on BOTH +a and -a branches!
    for &(a, b) in &[(49152i32, 32768i32), (-49152i32, 32768i32)] {
        for pidx in 0..2i32 {
            let g_rev = m6a.call_i32("adjoint_branch_loop_q16", &[a, b, pidx]).unwrap();
            let (da, db) = if pidx == 0 { (65536, 0) } else { (0, 65536) };
            let g_fwd = m6a.call_i32("diff_branch_loop_q16", &[a, da, b, db]).unwrap();
            assert!(
                (g_rev - g_fwd).abs() <= 2,
                "Wasmtime branching+looped @adjoint vs @diff mismatch on ({a},{b}) p={pidx}: rev={g_rev}, fwd={g_fwd}"
            );
        }
    }

    // Verify split-Q32 precision: `(1/16)^4 = 1/65536 = 1` Q16 LSB (NOT 0!)
    let g_tiny = m6a.call_i32("adjoint_tiny_grad_chain", &[65536, 0]).unwrap();
    assert_eq!(g_tiny, 1, "split-Q32 @adjoint must preserve exact 1-LSB gradient (1/65536) without underflow!");
}

#[test]
fn adversarial_reaudit_wasmtime_o0_vs_o2_regressions() {
    use wrelac::compile_source;
    let engine = WrelaEngine::new().unwrap();
    let o2 = CompileOptions {
        opt_level: OptLevel::O2,
        ..CompileOptions::default()
    };

    // 1. @unroll(2) & @unroll(4) exact iteration counts (regression: skipped iterations & i32::MIN underflow)
    let unroll_src = "
        export fn sum_u2(n: i32) -> i32 {
            let mut s: i32 = 0;
            @unroll(2)
            for i in 0..n {
                s = s + i;
            }
            s
        }
        export fn sum_u4(n: i32) -> i32 {
            let mut s: i32 = 0;
            @unroll(4)
            for i in 0..n {
                s = s + i;
            }
            s
        }
    ";
    let rep_u = verify_source_o0_vs_o2(unroll_src, "unroll_adv.Wrela", &VerifyConfig::default())
        .expect("@unroll -O0 vs -O2 parity failed");
    assert!(rep_u.calls_verified > 0);
    let cu = compile_source(unroll_src, "unroll_adv.Wrela", &o2).unwrap();
    let mut mu = engine.load_compiled(&cu, 10_000_000).unwrap();
    assert_eq!(mu.call_i32("sum_u2", &[4]).unwrap(), 6);
    assert_eq!(mu.call_i32("sum_u2", &[7]).unwrap(), 21);
    assert_eq!(mu.call_i32("sum_u2", &[i32::MIN]).unwrap(), 0);
    assert_eq!(mu.call_i32("sum_u4", &[4]).unwrap(), 6);
    assert_eq!(mu.call_i32("sum_u4", &[7]).unwrap(), 21);
    assert_eq!(mu.call_i32("sum_u4", &[i32::MIN]).unwrap(), 0);

    // 2. par_for vectorization soundness: i32x4 comparisons (+1 not -1), u16 unsigned clamp,
    //    i32::MIN end, live-out local slot, and stride-8 addressing
    let par_src = "
        state buffer a32[16]: i32;
        state buffer b32[16]: i32;
        state buffer u16_in[16]: u16;
        state buffer u16_out[16]: u16;
        state buffer dst8[16]: i32;
        state buffer src8[32]: i32;

        export fn cmp_par(n: i32) {
            par_for i in 0..n {
                b32[i] = a32[i] < 10;
            }
        }

        export fn clamp_u16_par() {
            par_for i in 0..16 {
                u16_out[i] = clamp(u16_in[i], 0, 100);
            }
        }

        export fn live_out_par(n: i32) -> i32 {
            let mut last: i32 = -1;
            par_for i in 0..n {
                last = a32[i] + 5;
                b32[i] = last;
            }
            last
        }

        export fn stride8_par() {
            par_for i in 0..16 {
                dst8[i] = src8[i * 2] + 1;
            }
        }
    ";
    let rep_p = verify_source_o0_vs_o2(par_src, "par_adv.Wrela", &VerifyConfig::default())
        .expect("par_for -O0 vs -O2 parity failed");
    assert!(rep_p.calls_verified > 0);
    let cp = compile_source(par_src, "par_adv.Wrela", &o2).unwrap();
    let mut mp = engine.load_compiled(&cp, 10_000_000).unwrap();
    mp.write_i32_buffer("a32", &[0, 5, 10, 20, -3, 9, 10, 11, 1, 2, 3, 4, 100, 200, -1, 8]).unwrap();
    mp.call_void_i32("cmp_par", &[16]).unwrap();
    assert_eq!(
        mp.read_i32_buffer("b32").unwrap(),
        vec![1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1],
        "par_for i32x4 comparison must produce +1 (not -1)!"
    );
    mp.call_void_i32("cmp_par", &[i32::MIN]).unwrap(); // 0 iterations, must not trap!

    // u16 values > 32767 (40000) clamped to [0, 100] must yield 100, NOT 0!
    let u16_base = mp.layout().buffer("u16_in").unwrap().base;
    let mut u16_bytes = [0u8; 32];
    for i in 0..16 {
        let v: u16 = if i % 2 == 0 { 40000 } else { 50 };
        u16_bytes[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
    }
    mp.write_bytes(u16_base, &u16_bytes).unwrap();
    mp.call_void("clamp_u16_par").unwrap();
    let u16_out_base = mp.layout().buffer("u16_out").unwrap().base;
    let u16_out = mp.read_bytes(u16_out_base, 32).unwrap();
    for i in 0..16 {
        let got = u16::from_le_bytes([u16_out[i * 2], u16_out[i * 2 + 1]]);
        let exp = if i % 2 == 0 { 100 } else { 50 };
        assert_eq!(got, exp, "par_for u16 clamp lane {i}: expected {exp}, got {got}");
    }

    // live-out slot write must return a32[7] + 5 = 11 + 5 = 16
    assert_eq!(mp.call_i32("live_out_par", &[8]).unwrap(), 16);

    // stride-8 load must read even indices src8[0], src8[2], ..., src8[30]
    let src8_vals: Vec<i32> = (0..32).map(|k| k * 100).collect();
    mp.write_i32_buffer("src8", &src8_vals).unwrap();
    mp.call_void("stride8_par").unwrap();
    let dst8_got = mp.read_i32_buffer("dst8").unwrap();
    for i in 0..16 {
        assert_eq!(dst8_got[i], (i as i32 * 2) * 100 + 1, "stride8_par lane {i}");
    }

    // 3. mem_opt u8/u16 store-to-load truncation & early-return flushing
    let mem_src = "
        state buffer b8[8]: u8;
        state buffer b16[8]: u16;
        state buffer b32[4]: i32;
        export fn trunc_u8(x: i32) -> i32 {
            b8[0] = x;
            b8[0]
        }
        export fn trunc_u16(x: i32) -> i32 {
            b16[0] = x;
            b16[0]
        }
        export fn ret_flush(c: i32) -> i32 {
            b32[0] = 10;
            if c != 0 {
                return b32[0];
            }
            b32[0] = 20;
            b32[0]
        }
    ";
    verify_source_o0_vs_o2(mem_src, "mem_adv.Wrela", &VerifyConfig::default())
        .expect("mem_opt -O0 vs -O2 parity failed");
    let cm = compile_source(mem_src, "mem_adv.Wrela", &o2).unwrap();
    let mut mm = engine.load_compiled(&cm, 10_000_000).unwrap();
    assert_eq!(mm.call_i32("trunc_u8", &[300]).unwrap(), 44);
    assert_eq!(mm.call_i32("trunc_u16", &[70000]).unwrap(), 4464);
    assert_eq!(mm.call_i32("ret_flush", &[1]).unwrap(), 10);
    assert_eq!(mm.call_i32("ret_flush", &[0]).unwrap(), 20);

    // 4. All 8 ExtMul SIMD ops parity: IR Interpreter == Wasmtime -O0 == Wasmtime -O2
    let extmul_src = "
        export fn extmul_hash(x: i32, y: i32) -> i32 {
            let a: v128 = i8x16_splat(x);
            let b: v128 = i8x16_splat(y);
            let m0: v128 = i16x8_extmul_lo_i8x16_s(a, b);
            let m1: v128 = i16x8_extmul_hi_i8x16_s(a, b);
            let m2: v128 = i16x8_extmul_lo_i8x16_u(a, b);
            let m3: v128 = i16x8_extmul_hi_i8x16_u(a, b);
            let n0: v128 = i32x4_extmul_lo_i16x8_s(m0, m1);
            let n1: v128 = i32x4_extmul_hi_i16x8_s(m0, m1);
            let n2: v128 = i32x4_extmul_lo_i16x8_u(m2, m3);
            let n3: v128 = i32x4_extmul_hi_i16x8_u(m2, m3);
            let acc: v128 = i32x4_add(i32x4_add(n0, n1), i32x4_add(n2, n3));
            i32x4_extract(acc, 0) + i32x4_extract(acc, 3)
        }
    ";
    verify_source_o0_vs_o2(extmul_src, "extmul.Wrela", &VerifyConfig::default())
        .expect("ExtMul -O0 vs -O2 failed");
    let ce = compile_source(extmul_src, "extmul.Wrela", &o2).unwrap();
    let ir_e = wrelac::compile_source_to_ir(extmul_src, "extmul.Wrela", &o2).unwrap();
    let mut me = engine.load_compiled(&ce, 10_000_000).unwrap();
    let mut ie = wrelac::ir::Interpreter::new(&ir_e);
    for &(x, y) in &[(3i32, -7i32), (200, 150), (-128, -128), (127, 255)] {
        let wt = me.call_i32("extmul_hash", &[x, y]).unwrap();
        let irv = ie
            .call(&ir_e, "extmul_hash", &[wrelac::ir::RtVal::I32(x), wrelac::ir::RtVal::I32(y)])
            .unwrap()
            .as_i32();
        assert_eq!(wt, irv, "ExtMul IR Interpreter vs Wasmtime mismatch on ({x}, {y})");
    }

    // 5. VerifyConfig with OptFlags toggles (`--no-lut4`, `--no-narrow-i16`) works end-to-end
    let mut flag_cfg = VerifyConfig::default();
    flag_cfg.opt_flags.enable_lut4 = false;
    flag_cfg.opt_flags.enable_narrow_i16 = false;
    verify_source_o0_vs_o2(par_src, "par_flags.Wrela", &flag_cfg)
        .expect("VerifyConfig with disabled OptFlags failed");
}
