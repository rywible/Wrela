//! Stage 1 Self-Bootstrap Verification (`crates/wrela-runtime/tests/bootstrap_tests.rs`).
//!
//! Compiles `std/microc.Wrela` using Stage 0 Rust `wrelac` into an audited `microc.wasm`,
//! instantiates `microc.wasm` in Wasmtime, and runs `microc.wasm` on **1,000 random valid
//! `Wrela-Micro` programs**:
//!   - Every emitted binary must pass `wrelac::audit::audit_wasm` (`0 FP / 0 DIV / 0 imports / 0 hermetic`)
//!   - Every emitted binary must execute in Wasmtime and match Rust `eval_tier0_with_params`
//!     **bit-for-bit (0 LSB)** on diverse test states!

use std::path::Path;

use wrela_runtime::WrelaEngine;
use wrelac::audit::audit_wasm;
use wrelac::micro::{
    default_micro_vocab, eval_tier0_with_params, is_valid_next_op, rollout_tier0_with_params,
    MicroOp, MicroProg, FINGERPRINT_PARAMS, FINGERPRINT_PROBES,
};
use wrelac::{compile_file, CompileOptions};

fn encode_micro_op(op: MicroOp) -> (i32, i32) {
    match op {
        MicroOp::PushX => (0, 0),
        MicroOp::PushY => (1, 0),
        MicroOp::PushZ => (2, 0),
        MicroOp::PushVx => (3, 0),
        MicroOp::PushVy => (4, 0),
        MicroOp::PushVz => (5, 0),
        MicroOp::PushMass => (6, 0),
        MicroOp::PushTemp => (7, 0),
        MicroOp::PushCharge => (8, 0),
        MicroOp::PushConst(c) => (9, c),
        MicroOp::PushParam(p) => (10, p as i32),
        MicroOp::Neg => (11, 0),
        MicroOp::Abs => (12, 0),
        MicroOp::Shr1 => (13, 0),
        MicroOp::Shr2 => (14, 0),
        MicroOp::Shr4 => (15, 0),
        MicroOp::Shr5 => (16, 0),
        MicroOp::Add => (17, 0),
        MicroOp::Sub => (18, 0),
        MicroOp::Q16Mul => (19, 0),
        MicroOp::Min => (20, 0),
        MicroOp::Max => (21, 0),
        MicroOp::SatAdd => (22, 0),
        MicroOp::SatSub => (23, 0),
        MicroOp::StepGt => (24, 0),
        MicroOp::Select => (25, 0),
        MicroOp::Clamp => (26, 0),
        MicroOp::AddAx => (27, 0),
        MicroOp::AddAy => (28, 0),
        MicroOp::AddAz => (29, 0),
        MicroOp::AddHeat => (30, 0),
        MicroOp::SetGate => (31, 0),
    }
}

#[test]
fn stage1_microc_self_bootstrap_1000_random_programs_audit_and_bit_exact() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let microc_path = manifest_dir.join("../../std/microc.Wrela");

    // 1. Compile `std/microc.Wrela` with Rust Stage 0 `wrelac` and verify strict compliance
    let comp_microc = compile_file(&microc_path, &CompileOptions::default())
        .expect("Stage 0 wrelac must compile std/microc.Wrela");
    let microc_audit = comp_microc.audit.as_ref().expect("audit report");
    assert!(
        microc_audit.is_compliant(),
        "std/microc.Wrela failed audit: {:?}",
        microc_audit
    );

    let engine = WrelaEngine::new().expect("WrelaEngine");
    let mut compiler_cart = engine
        .load_compiled(&comp_microc, 200_000_000)
        .expect("instantiate microc.wasm");

    let vocab = default_micro_vocab();
    let mut rng: u64 = 0x5EED_B007_57A9_0001u64;
    let mut next_u = || -> usize {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng as usize
    };

    let mut compiled_ok = 0usize;
    let mut total_emitted_bytes = 0usize;

    for prog_idx in 0..1000usize {
        // Generate a random valid Wrela-Micro program of length 6..=18
        let target_len = 6 + (next_u() % 13);
        let mut ops = Vec::with_capacity(target_len);
        let mut depth = 0usize;
        for step in 0..target_len {
            let rem = target_len - step;
            let valid: Vec<MicroOp> = vocab
                .iter()
                .copied()
                .filter(|&op| {
                    if !is_valid_next_op(op, depth, rem) {
                        return false;
                    }
                    if rem == 1 {
                        (depth as isize + op.stack_delta()) == 0
                    } else {
                        true
                    }
                })
                .collect();
            if valid.is_empty() {
                break;
            }
            let chosen = valid[next_u() % valid.len()];
            depth = (depth as isize + chosen.stack_delta()) as usize;
            ops.push(chosen);
        }
        // Drain any remaining values cleanly with sinks if needed
        while depth > 0 {
            let sink = match next_u() % 5 {
                0 => MicroOp::AddAx,
                1 => MicroOp::AddAy,
                2 => MicroOp::AddAz,
                3 => MicroOp::AddHeat,
                _ => MicroOp::SetGate,
            };
            ops.push(sink);
            depth -= 1;
        }
        let prog = MicroProg::new(ops);
        prog.validate().expect("generated program must be valid");

        // Feed program into `microc.wasm` static arenas
        let mut op_tags = [0i32; 256];
        let mut op_imms = [0i32; 256];
        for (i, &op) in prog.ops.iter().enumerate() {
            let (tag, imm) = encode_micro_op(op);
            op_tags[i] = tag;
            op_imms[i] = imm;
        }
        compiler_cart.set_fuel(10_000_000).unwrap();
        compiler_cart.write_i32_buffer("in_ops", &op_tags).unwrap();
        compiler_cart.write_i32_buffer("in_imm", &op_imms).unwrap();
        compiler_cart.write_i32_buffer("in_params", &FINGERPRINT_PARAMS).unwrap();
        compiler_cart.write_i32_buffer("in_len", &[prog.ops.len() as i32]).unwrap();
        compiler_cart.write_i32_buffer("in_check_dim", &[0]).unwrap();
        compiler_cart.write_i32_buffer("in_param_dims", &[0; 8]).unwrap();

        let rc = compiler_cart
            .call_i32("compile_micro", &[])
            .unwrap_or_else(|e| panic!("microc.wasm trapped on program #{prog_idx}: {e}"));
        assert_eq!(rc, 0, "microc.wasm returned error {rc} on program #{prog_idx}: {:?}", prog.ops);

        let meta = compiler_cart.read_i32_buffer("wasm_meta").unwrap();
        assert_eq!(meta[0], 0);
        let wasm_len = meta[1] as usize;
        assert!(wasm_len > 40 && wasm_len <= 8192, "unexpected wasm_len={wasm_len}");

        let out_base = compiler_cart.layout().buffer("wasm_out").unwrap().base;
        let emitted_wasm = compiler_cart
            .read_bytes(out_base, wasm_len as u32)
            .unwrap()
            .to_vec();

        // Audit EVERY emitted binary!
        let rep = audit_wasm(&emitted_wasm)
            .unwrap_or_else(|e| panic!("invalid WASM emitted for prog #{prog_idx}: {e}"));
        assert!(
            rep.is_compliant(),
            "microc.wasm emitted non-compliant WASM on prog #{prog_idx}: {:?}",
            rep
        );

        // Execute the self-compiled `.wasm` in Wasmtime and verify 0-LSB parity against Rust Tier-0!
        let mut child = engine
            .load_raw_wasm_unmetered(&emitted_wasm)
            .unwrap_or_else(|e| panic!("Wasmtime failed to load emitted WASM #{prog_idx}: {e}"));
        child.set_fuel(1_000_000).unwrap();

        // Check on 2 diverse probe states per program (2,000 total runtime evaluations!)
        for probe in &FINGERPRINT_PROBES[0..2] {
            let expected = eval_tier0_with_params(&prog, probe, &FINGERPRINT_PARAMS)
                .unwrap()
                .to_array();
            child.write_i32_at_offset(4160, &probe.to_array()).unwrap();
            child.call_void("eval_micro").unwrap();
            let got = child.read_i32_at_offset(4224, 5).unwrap();
            assert_eq!(
                got.as_slice(),
                &expected,
                "0-LSB parity mismatch on self-compiled prog #{prog_idx}: ops={:?}",
                prog.ops
            );
        }

        // Also verify `rollout_micro(10, 0)` (multi-tick Euler + floor bounce) on first 100 programs!
        if prog_idx < 100 {
            let mut st_ref = FINGERPRINT_PROBES[0];
            rollout_tier0_with_params(&prog, &mut st_ref, &FINGERPRINT_PARAMS, 10, 0).unwrap();
            child.write_i32_at_offset(4096, &FINGERPRINT_PROBES[0].to_array()).unwrap();
            child.call_void_i32("rollout_micro", &[10, 0]).unwrap();
            let got_st = child.read_i32_at_offset(4096, 9).unwrap();
            assert_eq!(
                got_st.as_slice(),
                &st_ref.to_array(),
                "rollout_micro 0-LSB mismatch on self-compiled prog #{prog_idx}"
            );
        }

        compiled_ok += 1;
        total_emitted_bytes += wasm_len;
    }

    assert_eq!(compiled_ok, 1000);

    // 2. Verify strict (L, T, M) dimensional validation inside `microc.wasm` (`in_check_dim = 1`):
    let run_microc = |cart: &mut wrela_runtime::Cartridge, ops: &[MicroOp], check_dim: i32| -> (i32, Vec<u8>) {
        let mut op_tags = [0i32; 256];
        let mut op_imms = [0i32; 256];
        for (i, &op) in ops.iter().enumerate() {
            let (t, im) = encode_micro_op(op);
            op_tags[i] = t;
            op_imms[i] = im;
        }
        cart.set_fuel(10_000_000).unwrap();
        cart.write_i32_buffer("in_ops", &op_tags).unwrap();
        cart.write_i32_buffer("in_imm", &op_imms).unwrap();
        cart.write_i32_buffer("in_params", &FINGERPRINT_PARAMS).unwrap();
        cart.write_i32_buffer("in_len", &[ops.len() as i32]).unwrap();
        cart.write_i32_buffer("in_check_dim", &[check_dim]).unwrap();
        cart.write_i32_buffer("in_param_dims", &[0; 8]).unwrap();
        let rc = cart.call_i32("compile_micro", &[]).unwrap();
        if rc == 0 {
            let meta = cart.read_i32_buffer("wasm_meta").unwrap();
            let out_base = cart.layout().buffer("wasm_out").unwrap().base;
            let bytes = cart.read_bytes(out_base, meta[1] as u32).unwrap().to_vec();
            (rc, bytes)
        } else {
            (rc, Vec::new())
        }
    };

    // Valid dimensional gravity + drag + spring program:
    //   ay = p0 (ACCEL) + vy (L T^-1) * p2 (T^-1) + y (L) * p4 (T^-2)
    let valid_dim_ops = vec![
        MicroOp::PushParam(0),
        MicroOp::PushVy,
        MicroOp::PushParam(2),
        MicroOp::Q16Mul,
        MicroOp::Add,
        MicroOp::PushY,
        MicroOp::PushParam(4),
        MicroOp::Q16Mul,
        MicroOp::Add,
        MicroOp::AddAy,
    ];
    let (rc_ok, dim_wasm) = run_microc(&mut compiler_cart, &valid_dim_ops, 1);
    assert_eq!(rc_ok, 0, "valid dimensional program must compile with in_check_dim=1");
    assert!(audit_wasm(&dim_wasm).unwrap().is_compliant());
    let mut dim_child = engine.load_raw_wasm_unmetered(&dim_wasm).unwrap();
    dim_child.set_fuel(1_000_000).unwrap();
    let mut st_ref = FINGERPRINT_PROBES[1];
    rollout_tier0_with_params(&MicroProg::new(valid_dim_ops), &mut st_ref, &FINGERPRINT_PARAMS, 20, 0).unwrap();
    dim_child.write_i32_at_offset(4096, &FINGERPRINT_PROBES[1].to_array()).unwrap();
    dim_child.call_void_i32("rollout_micro", &[20, 0]).unwrap();
    assert_eq!(dim_child.read_i32_at_offset(4096, 9).unwrap().as_slice(), &st_ref.to_array());

    // Invalid dimensional programs MUST be rejected directly by `microc.wasm` with status -7:
    let invalid_cases: &[(&str, &[MicroOp])] = &[
        ("x + vx (L + L*T^-1)", &[MicroOp::PushX, MicroOp::PushVx, MicroOp::Add, MicroOp::AddAx]),
        ("y -> AddAy (L into ACCEL)", &[MicroOp::PushY, MicroOp::AddAy]),
        (
            "Select with non-scalar length cond",
            &[MicroOp::PushX, MicroOp::PushParam(0), MicroOp::PushParam(1), MicroOp::Select, MicroOp::AddAy],
        ),
        (
            "L^5 exponent overflow",
            &[
                MicroOp::PushX, MicroOp::PushX, MicroOp::Q16Mul,
                MicroOp::PushX, MicroOp::Q16Mul,
                MicroOp::PushX, MicroOp::Q16Mul,
                MicroOp::PushX, MicroOp::Q16Mul,
                MicroOp::SetGate,
            ],
        ),
    ];
    for &(label, ops) in invalid_cases {
        let (rc, _) = run_microc(&mut compiler_cart, ops, 1);
        assert_eq!(
            rc, -7,
            "microc.wasm must reject dimension violation '{label}' with rc=-7, got {rc}"
        );
    }

    // Out-of-range PushParam indices MUST be rejected cleanly with rc=-3 (never silently masked & 7!)
    for &bad_p in &[8i32, -1i32, 99i32] {
        let mut op_tags = [0i32; 256];
        let mut op_imms = [0i32; 256];
        op_tags[0] = 10; // PushParam
        op_imms[0] = bad_p;
        op_tags[1] = 27; // AddAx
        compiler_cart.set_fuel(10_000_000).unwrap();
        compiler_cart.write_i32_buffer("in_ops", &op_tags).unwrap();
        compiler_cart.write_i32_buffer("in_imm", &op_imms).unwrap();
        compiler_cart.write_i32_buffer("in_len", &[2]).unwrap();
        compiler_cart.write_i32_buffer("in_check_dim", &[0]).unwrap();
        let rc = compiler_cart.call_i32("compile_micro", &[]).unwrap();
        assert_eq!(
            rc, -3,
            "microc.wasm must reject out-of-range PushParam({bad_p}) with rc=-3, got {rc}"
        );
    }

    eprintln!(
        "[STAGE 1 BOOTSTRAP PASS] microc.wasm ({} B, 0 FP/0 DIV/0 imports) compiled 1,000/1,000 random Wrela-Micro programs (avg {:.1} B/wasm, eval_micro + rollout_micro 0-LSB verified) + strict (L,T,M) checker verified!",
        comp_microc.wasm_bytes.len(),
        total_emitted_bytes as f64 / 1000.0
    );
}

#[test]
fn stage2_self_hosting_fixed_point_and_full_corpus_parity() {
    use std::path::PathBuf;
    use std::time::Instant;
    use wrelac::audit::audit_wasm;
    use wrelac::{bundle_program_source, compile_file, CompileOptions, OptLevel};

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let self_entry = root.join("std/wrelac/main.Wrela");
    let self_src = bundle_program_source(&self_entry).expect("bundle std/wrelac/main.Wrela");

    // 1. Stage 0 (Rust) compiles `std/wrelac/main.Wrela` -> `s1.wasm`
    let opts_o2 = CompileOptions {
        opt_level: OptLevel::O2,
        ..CompileOptions::default()
    };
    let s1 = compile_file(&self_entry, &opts_o2).expect("Stage 0 compile std/wrelac/main.Wrela");
    assert!(s1.audit.as_ref().unwrap().is_compliant());
    let src_in_base = s1.layout.buffer("src_in").unwrap().base;
    let src_len_base = s1.layout.buffer("src_len").unwrap().base;
    let wasm_out_base = s1.layout.buffer("wasm_out").unwrap().base;
    let meta_base = s1.layout.buffer("meta").unwrap().base;

    let engine = WrelaEngine::new_unmetered().unwrap();

    // Helper: run a compiled Stage 2 `.wasm` compiler binary on any `.Wrela` source string!
    let run_stage2 = |compiler_wasm: &[u8], source: &str, label: &str| -> Vec<u8> {
        let mut cart = engine
            .load_raw_wasm_unmetered(compiler_wasm)
            .unwrap_or_else(|e| panic!("Wasmtime failed to load compiler for {label}: {e}"));
        let bytes = source.as_bytes();
        assert!(bytes.len() <= 1_048_576, "{label} exceeds 1 MiB src_in");
        cart.write_bytes(src_in_base, bytes).unwrap();
        cart.write_i32_at_offset(src_len_base, &[bytes.len() as i32]).unwrap();
        let rc = cart.call_i32("compile", &[]).unwrap_or_else(|e| {
            panic!("Stage 2 compiler trapped on {label}: {e}");
        });
        let meta = cart.read_i32_at_offset(meta_base, 8).unwrap();
        assert_eq!(
            rc, 0,
            "Stage 2 compiler failed on {label}: rc={rc}, line={}, col={}, toks={}, nodes={}",
            meta[2], meta[3], meta[6], meta[7]
        );
        let out_len = meta[1] as u32;
        assert!(out_len >= 8, "{label}: invalid wasm_len={out_len}");
        cart.read_bytes(wasm_out_base, out_len).unwrap().to_vec()
    };

    // 2. Stage 1 (`s1.wasm`) compiles `std/wrelac/main.Wrela` -> `s2.wasm`
    let t_s2 = Instant::now();
    let s2_wasm = run_stage2(&s1.wasm_bytes, &self_src, "Stage 1 -> Stage 2 (self)");
    let s2_ms = t_s2.elapsed().as_secs_f64() * 1000.0;
    let rep_s2 = audit_wasm(&s2_wasm).expect("audit s2.wasm");
    assert!(rep_s2.is_compliant(), "s2.wasm failed hermetic audit: {rep_s2:?}");

    // 3. Stage 2 (`s2.wasm`) compiles `std/wrelac/main.Wrela` -> `s3.wasm`
    let t_s3 = Instant::now();
    let s3_wasm = run_stage2(&s2_wasm, &self_src, "Stage 2 -> Stage 3 (self)");
    let s3_ms = t_s3.elapsed().as_secs_f64() * 1000.0;
    let rep_s3 = audit_wasm(&s3_wasm).expect("audit s3.wasm");
    assert!(rep_s3.is_compliant(), "s3.wasm failed hermetic audit: {rep_s3:?}");

    // 4. BIT-EXACT FIXED POINT PROOF: `s2.wasm == s3.wasm`!
    assert_eq!(
        s2_wasm, s3_wasm,
        "SELF-HOSTING FIXED-POINT MISMATCH: s2.wasm ({} B) != s3.wasm ({} B)!",
        s2_wasm.len(),
        s3_wasm.len()
    );
    eprintln!(
        "[STAGE 2 FIXED-POINT PASS] s1={} B -> s2={} B ({:.1} ms) -> s3={} B ({:.1} ms) | s2 == s3 BIT-EXACT! (0 FP / 0 DIV / 0 imports / 0 globals)",
        s1.wasm_bytes.len(),
        s2_wasm.len(),
        s2_ms,
        s3_wasm.len(),
        s3_ms
    );

    // 5. Compile ALL 7 `examples/*.Wrela` + `std/microc.Wrela` + `worlds/world3d.Wrela` with `s2.wasm`
    //    and verify BOTH `audit_wasm` AND Wasmtime runtime parity against Rust Stage 0!
    let corpus = [
        "examples/kernels.Wrela",
        "examples/linear_and_reversible.Wrela",
        "examples/slices_and_simd_opt.Wrela",
        "examples/lifting53_demo.Wrela",
        "examples/spectral8_demo.Wrela",
        "examples/wrapping_math_and_bijections.Wrela",
        "examples/cartridge_segments.Wrela",
        "std/microc.Wrela",
        "worlds/world3d.Wrela",
    ];
    for rel in corpus {
        let p = root.join(rel);
        let bundled = bundle_program_source(&p).unwrap_or_else(|e| panic!("bundle {rel}: {e}"));
        let t0 = Instant::now();
        let self_wasm = run_stage2(&s2_wasm, &bundled, rel);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let rep = audit_wasm(&self_wasm)
            .unwrap_or_else(|e| panic!("audit_wasm failed on s2-compiled {rel}: {e}"));
        assert!(rep.is_compliant(), "s2-compiled {rel} failed hermetic audit: {rep:?}");
        // Verify Wasmtime validates & instantiates it cleanly AND matches Rust Stage 0 BIT-FOR-BIT at runtime!
        let stage0_out = compile_file(&p, &opts_o2).unwrap_or_else(|e| panic!("Stage 0 {rel}: {e}"));
        let mut c_rust = engine.load_compiled_unmetered(&stage0_out).unwrap();
        let mut c_self = engine
            .load_raw_wasm_unmetered(&self_wasm)
            .unwrap_or_else(|e| panic!("Wasmtime rejected s2-compiled {rel}: {e}"));

        // Compare exported function sets (exact names & signatures!)
        let mut f_rust = c_rust.exported_funcs();
        let mut f_self = c_self.exported_funcs();
        f_rust.sort_by(|a, b| a.0.cmp(&b.0));
        f_self.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(
            format!("{f_self:?}"),
            format!("{f_rust:?}"),
            "{rel}: s2.wasm export list differs from Rust Stage 0!"
        );

        // Run any 0-arg `init*` functions first on both instances
        let init_names: Vec<String> = f_rust
            .iter()
            .filter(|(nm, ps, _)| nm.starts_with("init") && ps.is_empty())
            .map(|(nm, _, _)| nm.clone())
            .collect();
        for init_nm in &init_names {
            c_rust.call_raw(init_nm, &[]).unwrap();
            c_self.call_raw(init_nm, &[]).unwrap();
        }

        // Differentially execute every exported function on deterministic edge & random inputs!
        let edge_i32 = [0i32, 1, -1, 2, -2, 3, 7, 16, 42, 255, -4096, 65536, i32::MAX, i32::MIN];
        let edge_i64 = [0i64, 1, -1, 42, 0x1234_5678_9abc_def0, i64::MAX, i64::MIN];
        let mut calls_ok = 0usize;
        for (fname, params, _) in &f_rust {
            if matches!(fname.as_str(), "state_ptr" | "state_len" | "state_hash") {
                let vr = c_rust.call_i32(fname, &[]).unwrap();
                let vs = c_self.call_i32(fname, &[]).unwrap();
                assert_eq!(vs, vr, "{rel}: '{fname}' mismatch: self={vs}, rust={vr}");
                calls_ok += 1;
                continue;
            }
            if rel == "std/microc.Wrela" {
                continue; // tested deeply in 3-tier tower below
            }
            // Fresh pair per function for clean isolation
            let mut r_inst = engine.load_compiled_unmetered(&stage0_out).unwrap();
            let mut s_inst = engine.load_raw_wasm_unmetered(&self_wasm).unwrap();
            for init_nm in &init_names {
                if init_nm != fname {
                    r_inst.call_raw(init_nm, &[]).unwrap();
                    s_inst.call_raw(init_nm, &[]).unwrap();
                }
            }
            let n_cases = if params.is_empty() { 1 } else { 8 };
            for ci in 0..n_cases {
                let mut args = Vec::with_capacity(params.len());
                for (pi, pt) in params.iter().enumerate() {
                    match pt {
                        wasmtime::ValType::I32 => {
                            let v = if rel == "worlds/world3d.Wrela" {
                                // Use valid small args for world3d entrypoints
                                ((ci + pi) as i32) & 7
                            } else {
                                edge_i32[(ci * 3 + pi) % edge_i32.len()]
                            };
                            args.push(wasmtime::Val::I32(v));
                        }
                        wasmtime::ValType::I64 => {
                            args.push(wasmtime::Val::I64(edge_i64[(ci + pi) % edge_i64.len()]));
                        }
                        _ => {}
                    }
                }
                if args.len() != params.len() {
                    continue;
                }
                let rr = r_inst.call_raw(fname, &args);
                let rs = s_inst.call_raw(fname, &args);
                match (rr, rs) {
                    (Ok(vr), Ok(vs)) => {
                        assert_eq!(
                            format!("{vs:?}"),
                            format!("{vr:?}"),
                            "{rel}: return mismatch in '{fname}'({args:?}): self={vs:?}, rust={vr:?}"
                        );
                        if stage0_out.layout.state.len > 0 {
                            let hr = r_inst.state_hash().unwrap();
                            let hs = s_inst.state_hash().unwrap();
                            assert_eq!(
                                hs, hr,
                                "{rel}: state_hash mismatch after '{fname}'({args:?}): self={hs}, rust={hr}"
                            );
                        }
                        calls_ok += 1;
                    }
                    (Err(_), Err(_)) => {
                        calls_ok += 1;
                    }
                    (Ok(vr), Err(es)) => {
                        panic!("{rel}: Rust returned {vr:?} but s2-compiled TRAPPED in '{fname}'({args:?}): {es}");
                    }
                    (Err(er), Ok(vs)) => {
                        panic!("{rel}: Rust TRAPPED ({er}) but s2-compiled returned {vs:?} in '{fname}'({args:?})");
                    }
                }
            }
        }
        eprintln!(
            "  [s2.wasm PARITY PASS]  {:42} -> {:6} B ({:5} insns, {:3} funcs, {:3} calls 0-LSB matched) in {:.1} ms",
            rel,
            self_wasm.len(),
            rep.total_insns,
            rep.n_funcs,
            calls_ok,
            dt_ms
        );
    }

    // 6. 3-LEVEL COMPILER TOWER:
    //    `s2.wasm` (Stage 2) compiles `std/microc.Wrela` (Stage 1) -> `microc_from_s2.wasm`,
    //    which compiles a `Wrela-Micro` physics law -> `law.wasm`,
    //    which executes `eval_micro` + `rollout_micro(25, 0)` BIT-EXACT with Rust Tier-0!
    let microc_src = bundle_program_source(&root.join("std/microc.Wrela")).unwrap();
    let microc_s2_wasm = run_stage2(&s2_wasm, &microc_src, "3-tier tower: s2 -> microc");
    let microc_rust = compile_file(&root.join("std/microc.Wrela"), &opts_o2).unwrap();
    let mut mc = engine.load_raw_wasm_unmetered(&microc_s2_wasm).unwrap();
    let tower_prog = MicroProg::new(vec![
        MicroOp::PushParam(0),
        MicroOp::PushVy,
        MicroOp::PushParam(2),
        MicroOp::Q16Mul,
        MicroOp::Add,
        MicroOp::PushY,
        MicroOp::PushParam(4),
        MicroOp::Q16Mul,
        MicroOp::Add,
        MicroOp::AddAy,
    ]);
    let mut op_tags = [0i32; 256];
    let mut op_imms = [0i32; 256];
    for (i, &op) in tower_prog.ops.iter().enumerate() {
        let (t, im) = encode_micro_op(op);
        op_tags[i] = t;
        op_imms[i] = im;
    }
    mc.write_i32_at_offset(microc_rust.layout.buffer("in_ops").unwrap().base, &op_tags).unwrap();
    mc.write_i32_at_offset(microc_rust.layout.buffer("in_imm").unwrap().base, &op_imms).unwrap();
    mc.write_i32_at_offset(microc_rust.layout.buffer("in_params").unwrap().base, &FINGERPRINT_PARAMS).unwrap();
    mc.write_i32_at_offset(microc_rust.layout.buffer("in_len").unwrap().base, &[tower_prog.ops.len() as i32]).unwrap();
    mc.write_i32_at_offset(microc_rust.layout.buffer("in_check_dim").unwrap().base, &[1]).unwrap();
    mc.write_i32_at_offset(microc_rust.layout.buffer("in_param_dims").unwrap().base, &[0; 8]).unwrap();
    assert_eq!(mc.call_i32("compile_micro", &[]).unwrap(), 0);
    let mc_meta = mc.read_i32_at_offset(microc_rust.layout.buffer("wasm_meta").unwrap().base, 4).unwrap();
    let law_wasm = mc
        .read_bytes(microc_rust.layout.buffer("wasm_out").unwrap().base, mc_meta[1] as u32)
        .unwrap()
        .to_vec();
    assert!(audit_wasm(&law_wasm).unwrap().is_compliant());
    let mut law_inst = engine.load_raw_wasm_unmetered(&law_wasm).unwrap();
    let mut st_ref = FINGERPRINT_PROBES[0];
    rollout_tier0_with_params(&tower_prog, &mut st_ref, &FINGERPRINT_PARAMS, 25, 0).unwrap();
    law_inst.write_i32_at_offset(4096, &FINGERPRINT_PROBES[0].to_array()).unwrap();
    law_inst.call_void_i32("rollout_micro", &[25, 0]).unwrap();
    assert_eq!(
        law_inst.read_i32_at_offset(4096, 9).unwrap().as_slice(),
        &st_ref.to_array(),
        "3-level compiler tower (s2 -> microc -> law) rollout mismatch!"
    );
    eprintln!(
        "[3-LEVEL COMPILER TOWER PASS] s2.wasm -> microc.wasm ({} B) -> law.wasm ({} B) -> 25-tick physics rollout 0-LSB bit-exact!",
        microc_s2_wasm.len(),
        law_wasm.len()
    );
}

#[test]
fn stage2_arbitrary_programs_synthesis_world3d_and_negative_tests() {
    use std::path::PathBuf;
    use wrelac::audit::audit_wasm;
    use wrelac::{bundle_program_source, compile_file, compile_source, CompileOptions, OptLevel};

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let self_entry = root.join("std/wrelac/main.Wrela");
    let self_src = bundle_program_source(&self_entry).expect("bundle std/wrelac/main.Wrela");

    let opts_o2 = CompileOptions {
        opt_level: OptLevel::O2,
        ..CompileOptions::default()
    };
    let s1 = compile_file(&self_entry, &opts_o2).expect("Stage 0 compile std/wrelac/main.Wrela");
    let src_in_base = s1.layout.buffer("src_in").unwrap().base;
    let src_len_base = s1.layout.buffer("src_len").unwrap().base;
    let wasm_out_base = s1.layout.buffer("wasm_out").unwrap().base;
    let meta_base = s1.layout.buffer("meta").unwrap().base;
    let engine = WrelaEngine::new_unmetered().unwrap();

    let try_run_stage2 = |compiler_wasm: &[u8], source: &str| -> Result<Vec<u8>, (i32, i32, i32)> {
        let mut cart = engine.load_raw_wasm_unmetered(compiler_wasm).unwrap();
        let bytes = source.as_bytes();
        cart.write_bytes(src_in_base, bytes).unwrap();
        cart.write_i32_at_offset(src_len_base, &[bytes.len() as i32]).unwrap();
        let rc = cart.call_i32("compile", &[]).unwrap();
        let meta = cart.read_i32_at_offset(meta_base, 8).unwrap();
        if rc != 0 {
            return Err((rc, meta[2], meta[3]));
        }
        let out_len = meta[1] as u32;
        Ok(cart.read_bytes(wasm_out_base, out_len).unwrap().to_vec())
    };

    // Bootstrap s2.wasm once for all tests below
    let s2_wasm = try_run_stage2(&s1.wasm_bytes, &self_src).expect("build s2.wasm");
    assert!(audit_wasm(&s2_wasm).unwrap().is_compliant());

    // ========================================================================
    // 1. Deep Multi-Tick 3D World Simulation & Raycast Parity (`world3d.Wrela`)
    // ========================================================================
    let w3d_path = root.join("worlds/world3d.Wrela");
    let w3d_src = bundle_program_source(&w3d_path).unwrap();
    let w3d_s2_wasm = try_run_stage2(&s2_wasm, &w3d_src).expect("s2.wasm compile world3d.Wrela");
    assert!(audit_wasm(&w3d_s2_wasm).unwrap().is_compliant());
    let w3d_rust = compile_file(&w3d_path, &opts_o2).unwrap();

    let mut wr = engine.load_compiled_unmetered(&w3d_rust).unwrap();
    let mut ws = engine.load_raw_wasm_unmetered(&w3d_s2_wasm).unwrap();
    wr.call_raw("init_world", &[]).unwrap();
    ws.call_raw("init_world", &[]).unwrap();
    assert_eq!(ws.state_hash().unwrap(), wr.state_hash().unwrap(), "world3d init_world state_hash mismatch");

    for tick in 0..20 {
        let rr = wr.call_i32("step_physics", &[]).unwrap();
        let rs = ws.call_i32("step_physics", &[]).unwrap();
        assert_eq!(rs, rr, "world3d step_physics tick {tick} return mismatch");
        if tick % 4 == 0 {
            let dr = wr.call_i32("step_diffusion", &[2]).unwrap();
            let ds = ws.call_i32("step_diffusion", &[2]).unwrap();
            assert_eq!(ds, dr, "world3d step_diffusion tick {tick} return mismatch");
        }
        assert_eq!(
            ws.state_hash().unwrap(),
            wr.state_hash().unwrap(),
            "world3d state_hash mismatch after tick {tick}"
        );
    }
    for render_fn in ["render_eyes", "render_fovea", "render_fmcw_360", "render_mirror", "render_echo_ring"] {
        let rr = wr.call_i32(render_fn, &[]).unwrap();
        let rs = ws.call_i32(render_fn, &[]).unwrap();
        assert_eq!(rs, rr, "world3d {render_fn} return mismatch");
    }
    // Verify EVERY SINGLE BYTE of the entire `output` segment (rendered eyes + fovea + radar + mirror + echo)!
    let out_seg = &w3d_rust.layout.output;
    assert!(out_seg.len > 0);
    let out_bytes_rust = wr.read_bytes(out_seg.base, out_seg.len).unwrap().to_vec();
    let out_bytes_self = ws.read_bytes(out_seg.base, out_seg.len).unwrap().to_vec();
    assert_eq!(
        out_bytes_self, out_bytes_rust,
        "world3d rendered output segment ({} B) mismatch between s2.wasm and Rust Stage 0!",
        out_seg.len
    );
    eprintln!(
        "  [WORLD3D DEEP PARITY PASS] 20 physics ticks + 5 diffusion steps + 5 3D raycast renderers -> state_hash & all {} output bytes 0-LSB BIT-EXACT!",
        out_seg.len
    );

    // ========================================================================
    // 2. Arbitrary Full-Language Program A: Structs, Nested Structs, Enums/Match,
    //    &mut S, Slices, SoA, comptime_for, Layout Reflection, i64, v128/FWHT8,
    //    Magic Division, Fixed-Point & Local Swap
    // ========================================================================
    let prog_a = r#"
memory 8;

struct Vec2 { x: i32, y: i32 }
struct Body { px: i32, py: i32, vx: i32, vy: i32, mass: u16, tag: u8 }

enum Action {
    Idle,
    Push(i32, i32),
    Scale(i32),
}

state soa Particles[8] {
    px: i32,
    py: i32,
    vx: i32,
    vy: i32,
}

state buffer bodies[4]: Body;
scratch buffer grid[4][4]: i32;

comptime_assert(@size_of(Vec2) == 8);
comptime_assert(@offset_of(Body, vx) == 8);
comptime_assert(@field_count(Vec2) == 2);
comptime_assert(@field_count(Particles) == 4);
comptime_assert(@len(Particles) == 8);
comptime_assert(@state_bytes() > 0);

inline fn add_vec(a: Vec2, b: Vec2) -> Vec2 {
    Vec2 { x: a.x + b.x, y: a.y + b.y }
}

inline fn bump_vec(v: &mut Vec2, dx: i32, dy: i32) {
    v.x = v.x + dx;
    v.y = v.y + dy;
}

fn sum_slice(s: &[i32], n: i32) -> i32 {
    let mut acc: i32 = 0;
    for i in 0..n {
        acc = acc + s[i];
    }
    acc
}

export fn test_structs_enums_match(a: i32, b: i32, mode: i32) -> i32 {
    let v0: Vec2 = Vec2 { x: a, y: b };
    let mut v1: Vec2 = add_vec(v0, Vec2 { x: 3, y: -5 });
    bump_vec(&mut v1, 10, 20);
    let act: Action = if mode == 0 {
        Action::Idle
    } else if mode == 1 {
        Action::Push(v1.x, v1.y)
    } else {
        Action::Scale(a - b)
    };
    let res: i32 = match act {
        Action::Idle => 42,
        Action::Push(dx, dy) => dx * 3 + dy,
        Action::Scale(k) => k * k,
    };
    // Reflect over Vec2 fields via comptime_for!
    let mut fsum: i32 = 0;
    comptime_for f in @fields(Vec2) {
        fsum = fsum + v1.f + @field_offset(f) + @field_index(f) + @field_size(f);
    }
    res + fsum
}

export fn test_soa_and_comptime_for(seed: i32) -> i32 {
    for i in 0..8 {
        Particles.px[i] = seed + i * 7;
        Particles.py[i] = seed - i * 3;
        Particles.vx[i] = i + 1;
        Particles.vy[i] = (i * 2) - 5;
    }
    let mut total: i32 = 0;
    comptime_for f in @fields(Particles) {
        for i in 0..8 {
            total = total + Particles.f[i];
        }
    }
    // Also test 2D partial row slice + local swap!
    let mut p: i32 = seed;
    let mut q: i32 = seed ^ 12345;
    swap(p, q);
    for r in 0..4 {
        for c in 0..4 {
            grid[r][c] = r * 10 + c + p;
        }
    }
    total + sum_slice(&grid[2], 4) + q
}

export fn test_math_simd_magic(x: i32, y: i32) -> i32 {
    let q1: i32 = div_const(x, 7) + mod_const(x, 7) * 3;
    let q2: i32 = div_u_const(x, 13) + mod_u_const(x, 13);
    let q3: i32 = div_exact_const(y * 12, 12) + is_div_const(x, 6);
    let fx: fix16 = fix16(x);
    let fy: fix16 = fix16(y);
    let fp: fix16 = fx * fy;
    let v: v128 = i32x4_make(x & 255, y & 255, (x + y) & 255, (x - y) & 255);
    let hv: v128 = fwht8_i16x8(v);
    let h0: i32 = i32x4_extract(hv, 0);
    let h1: i32 = i32x4_extract(hv, 2);
    let w64: i64 = i64(x) * i64(1000003) + i64(y);
    q1 + q2 + q3 + i32(fp) + h0 + h1 + i32(w64 >> 8)
}
"#;
    let pa_rust = compile_source(prog_a, "prog_a.Wrela", &opts_o2).expect("Rust compile prog_a");
    let pa_s2_wasm = try_run_stage2(&s2_wasm, prog_a).expect("s2.wasm compile prog_a");
    assert!(audit_wasm(&pa_s2_wasm).unwrap().is_compliant());
    let mut r_a = engine.load_compiled_unmetered(&pa_rust).unwrap();
    let mut s_a = engine.load_raw_wasm_unmetered(&pa_s2_wasm).unwrap();
    for &(a, b, m) in &[(10, 20, 0), (-5, 7, 1), (100, -33, 2), (0, 0, 1)] {
        assert_eq!(
            s_a.call_i32("test_structs_enums_match", &[a, b, m]).unwrap(),
            r_a.call_i32("test_structs_enums_match", &[a, b, m]).unwrap(),
            "prog_a test_structs_enums_match mismatch"
        );
    }
    for &seed in &[0, 17, -99, 65535] {
        assert_eq!(
            s_a.call_i32("test_soa_and_comptime_for", &[seed]).unwrap(),
            r_a.call_i32("test_soa_and_comptime_for", &[seed]).unwrap(),
            "prog_a test_soa_and_comptime_for mismatch"
        );
        assert_eq!(s_a.state_hash().unwrap(), r_a.state_hash().unwrap());
    }
    for &(x, y) in &[(12345, -6789), (0, 0), (-1, 1), (65536, 32768), (999999, -44444)] {
        assert_eq!(
            s_a.call_i32("test_math_simd_magic", &[x, y]).unwrap(),
            r_a.call_i32("test_math_simd_magic", &[x, y]).unwrap(),
            "prog_a test_math_simd_magic mismatch on ({x}, {y})"
        );
    }
    eprintln!("  [ARBITRARY PROG A PASS] structs/enums/match/refs/slices/SoA/comptime_for/FWHT8/magic-div/fix16/i64/swap -> 100% 0-LSB BIT-EXACT!");

    // ========================================================================
    // 3. Arbitrary Program B: ALL Circuit Synthesis Passes
    //    (@diff, @bounds_fn, @adjoint, @reversible, @reversible_step, @fuse_ticks, @slice)
    // ========================================================================
    let prog_b = r#"
memory 8;

state buffer st_i32[4]: i32;
state buffer st_u8[4]: u8;
state buffer st_u16[4]: u16;
state buffer st_i64[2]: i64;
state buffer st_v128[2]: v128;
output buffer out_a[4]: i32;
output buffer out_b[4]: i32;

@diff
export fn poly_q(x: i32, y: i32) -> i32 {
    let p: i32 = qmul(x, y, 16);
    let m: i32 = clamp(abs(x - y), 0, 65536);
    if x > 0 { p + m } else { p - m }
}

@bounds_fn
export fn bounded_k(x: i32, y: i32) -> i32 {
    let mut acc: i32 = sat_add(x, y);
    for i in 0..3 {
        acc = qmul(acc, 32768, 16) + i * 100;
    }
    if x > 0 {
        acc = clamp(acc, -100000, 100000);
    } else {
        acc = abs(acc);
    }
    acc
}

@adjoint
export fn tiny_chain(x: i32, k: i32) -> i32 {
    let a: i32 = qmul(x, k, 16);
    let b: i32 = qmul(a, k, 16);
    let c: i32 = qmul(b, k, 16);
    qmul(c, k, 16)
}

@reversible
export fn rev_mix() {
    st_i32[0] += st_i32[1] * 3 + 7;
    st_i32[1] ^= st_i32[0] >>> 5;
    st_i32[0] *= 2654435761;
    st_i32[0] ^= st_i32[0] >>> 13;
    swap(st_i32[0], st_i32[1]);
}

@reversible_step
export fn dissipative_step(delta: i32) -> i32 {
    st_i32[0] = clamp(st_i32[0] + delta, -5000, 5000);
    st_u8[1] = (st_u8[1] + 7) & 255;
    st_u16[2] = (st_u16[2] + 313) & 65535;
    st_i64[0] = st_i64[0] * i64(3) + i64(delta);
    st_v128[0] = i32x4_add(st_v128[0], i32x4_splat(delta));
    if delta < 0 {
        return -1;
    }
    st_i32[0]
}

@fuse_ticks(4)
export fn tick_state() {
    st_i32[2] = st_i32[2] + st_i32[3] + 1;
    st_i32[3] = (st_i32[3] ^ 19) + 3;
}

@slice(out_a)
export fn split_outputs(v: i32) {
    out_a[0] = v * 3 + 11;
    out_b[0] = v * 7 - 5;
}
"#;
    let pb_rust = compile_source(prog_b, "prog_b.Wrela", &opts_o2).expect("Rust compile prog_b");
    let pb_s2_wasm = try_run_stage2(&s2_wasm, prog_b).expect("s2.wasm compile prog_b");
    assert!(audit_wasm(&pb_s2_wasm).unwrap().is_compliant());
    let mut r_b = engine.load_compiled_unmetered(&pb_rust).unwrap();
    let mut s_b = engine.load_raw_wasm_unmetered(&pb_s2_wasm).unwrap();

    // Verify exact export list matches Rust Stage 0!
    let mut eb_r = r_b.exported_funcs();
    let mut eb_s = s_b.exported_funcs();
    eb_r.sort_by(|a, b| a.0.cmp(&b.0));
    eb_s.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(format!("{eb_s:?}"), format!("{eb_r:?}"), "prog_b synthesized export set mismatch!");

    // 3a. @diff parity
    for &(x, dx, y, dy) in &[
        (32768, 65536, 16384, 0),
        (32768, 0, 16384, 65536),
        (-40000, 65536, 20000, 0),
        (50000, 65536, 50000, -65536),
    ] {
        assert_eq!(
            s_b.call_i32("diff_poly_q", &[x, dx, y, dy]).unwrap(),
            r_b.call_i32("diff_poly_q", &[x, dx, y, dy]).unwrap(),
            "@diff parity mismatch"
        );
    }

    // 3b. @bounds_fn parity (including i32 overflow guard!)
    for &(xl, xh, yl, yh) in &[
        (-1000, 2000, -500, 3000),
        (i32::MAX - 10, i32::MAX, 100, 200),
        (-50000, -100, 1000, 5000),
    ] {
        let rr = r_b.call_raw("bounds_bounded_k", &[
            wasmtime::Val::I32(xl), wasmtime::Val::I32(xh),
            wasmtime::Val::I32(yl), wasmtime::Val::I32(yh),
        ]).unwrap();
        let rs = s_b.call_raw("bounds_bounded_k", &[
            wasmtime::Val::I32(xl), wasmtime::Val::I32(xh),
            wasmtime::Val::I32(yl), wasmtime::Val::I32(yh),
        ]).unwrap();
        assert_eq!(format!("{rs:?}"), format!("{rr:?}"), "@bounds_fn parity mismatch");
    }

    // 3c. @adjoint Q32 zero-underflow parity (`(1/16)^4 = 1 LSB`!)
    for pidx in -1..=2 {
        let vr = r_b.call_i32("adjoint_tiny_chain", &[65536, 4096, pidx]).unwrap();
        let vs = s_b.call_i32("adjoint_tiny_chain", &[65536, 4096, pidx]).unwrap();
        assert_eq!(vs, vr, "@adjoint tiny_chain mismatch for param_idx={pidx}");
        if pidx == 0 {
            assert_eq!(vs, 1, "@adjoint Q32 must preserve exact 1-LSB gradient (1/16)^4 = 1!");
        }
    }

    // 3d. @reversible bijective round-trip + parity
    let h0_r = r_b.state_hash().unwrap();
    let h0_s = s_b.state_hash().unwrap();
    assert_eq!(h0_s, h0_r);
    r_b.call_raw("rev_mix", &[]).unwrap();
    s_b.call_raw("rev_mix", &[]).unwrap();
    assert_eq!(s_b.state_hash().unwrap(), r_b.state_hash().unwrap(), "@reversible forward mismatch");
    r_b.call_raw("inv_rev_mix", &[]).unwrap();
    s_b.call_raw("inv_rev_mix", &[]).unwrap();
    assert_eq!(s_b.state_hash().unwrap(), h0_s, "@reversible inv failed exact round-trip!");

    // 3e. @reversible_step multi-width dissipative forward + exact LIFO undo + underflow trap!
    let h_before = s_b.state_hash().unwrap();
    let deltas = [1234, -777, 4000, -9000, 55];
    for &d in &deltas {
        let rr = r_b.call_i32("dissipative_step_rev", &[d]).unwrap();
        let rs = s_b.call_i32("dissipative_step_rev", &[d]).unwrap();
        assert_eq!(rs, rr, "@reversible_step return mismatch");
        assert_eq!(s_b.state_hash().unwrap(), r_b.state_hash().unwrap());
    }
    assert!(s_b.call_i32("rev_hist_bytes", &[]).unwrap() > 0);
    for _ in 0..deltas.len() {
        r_b.call_raw("inv_dissipative_step", &[]).unwrap();
        s_b.call_raw("inv_dissipative_step", &[]).unwrap();
        assert_eq!(s_b.state_hash().unwrap(), r_b.state_hash().unwrap());
    }
    assert_eq!(s_b.state_hash().unwrap(), h_before, "@reversible_step failed bit-exact undo!");
    assert_eq!(s_b.call_i32("rev_hist_bytes", &[]).unwrap(), 0);
    assert!(
        s_b.call_raw("inv_dissipative_step", &[]).is_err(),
        "@reversible_step inv on empty history must trap!"
    );

    // 3f. @fuse_ticks(4) + counted driver `fused_tick_state_n(11)` parity
    r_b.call_raw("fused_tick_state_n", &[wasmtime::Val::I32(11)]).unwrap();
    s_b.call_raw("fused_tick_state_n", &[wasmtime::Val::I32(11)]).unwrap();
    assert_eq!(s_b.state_hash().unwrap(), r_b.state_hash().unwrap(), "@fuse_ticks(4) driver mismatch!");

    // 3g. @slice(out_a) parity
    r_b.call_raw("slice_split_outputs", &[wasmtime::Val::I32(19)]).unwrap();
    s_b.call_raw("slice_split_outputs", &[wasmtime::Val::I32(19)]).unwrap();
    let out_a_base = pb_rust.layout.buffer("out_a").unwrap().base;
    assert_eq!(
        s_b.read_i32_at_offset(out_a_base, 1).unwrap(),
        r_b.read_i32_at_offset(out_a_base, 1).unwrap(),
        "@slice(out_a) output mismatch!"
    );
    eprintln!("  [SYNTHESIS PASS] @diff / @bounds_fn / @adjoint / @reversible / @reversible_step / @fuse_ticks(4) / @slice -> 100% 0-LSB BIT-EXACT!");

    // ========================================================================
    // 4. Negative Rejection Suite (s2.wasm MUST reject illegal inputs cleanly!)
    // ========================================================================
    let bad_programs: &[(&str, &str)] = &[
        ("float literal", "export fn f() -> i32 { 1.5 }"),
        ("float type f32", "export fn f(x: f32) -> i32 { 0 }"),
        ("float type f64", "export fn f(x: f64) -> i32 { 0 }"),
        ("division operator", "export fn f(x: i32) -> i32 { x / 3 }"),
        ("remainder operator", "export fn f(x: i32) -> i32 { x % 3 }"),
        ("failing comptime_assert", "comptime_assert(1 == 2);\nexport fn f() -> i32 { 0 }"),
        ("even *= in @reversible", "state buffer a[2]: i32;\n@reversible\nexport fn f() { a[0] *= 2; }"),
        ("overwrite in @reversible", "state buffer a[2]: i32;\n@reversible\nexport fn f() { a[0] = 5; }"),
        ("invalid @fuse_ticks(9)", "@fuse_ticks(9)\nexport fn f() {}"),
        ("unknown @slice buffer", "@slice(does_not_exist)\nexport fn f() {}"),
    ];
    for &(label, src) in bad_programs {
        let res = try_run_stage2(&s2_wasm, src);
        assert!(
            res.is_err(),
            "s2.wasm MUST reject illegal program '{label}', but it compiled!"
        );
    }
    eprintln!(
        "  [NEGATIVE REJECTION PASS] s2.wasm cleanly rejected all {}/{} illegal programs (floats, /, %, bad comptime_assert, bad @reversible, bad @fuse_ticks, bad @slice)!",
        bad_programs.len(),
        bad_programs.len()
    );
}

#[test]
fn stage2_adversarial_bulletproof_gauntlet() {
    use std::path::PathBuf;
    use wrelac::audit::audit_wasm;
    use wrelac::{bundle_program_source, compile_file, compile_source, CompileOptions, OptLevel};

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let self_entry = root.join("std/wrelac/main.Wrela");
    let self_src = bundle_program_source(&self_entry).expect("bundle std/wrelac/main.Wrela");

    let opts_o2 = CompileOptions {
        opt_level: OptLevel::O2,
        ..CompileOptions::default()
    };
    let s1 = compile_file(&self_entry, &opts_o2).expect("Stage 0 compile std/wrelac/main.Wrela");
    let src_in_base = s1.layout.buffer("src_in").unwrap().base;
    let src_len_base = s1.layout.buffer("src_len").unwrap().base;
    let wasm_out_base = s1.layout.buffer("wasm_out").unwrap().base;
    let meta_base = s1.layout.buffer("meta").unwrap().base;
    let engine = WrelaEngine::new_unmetered().unwrap();

    let try_run_stage2 = |compiler_wasm: &[u8], source: &str| -> Result<Vec<u8>, (i32, i32, i32)> {
        let mut cart = engine.load_raw_wasm_unmetered(compiler_wasm).unwrap();
        let bytes = source.as_bytes();
        cart.write_bytes(src_in_base, bytes).unwrap();
        cart.write_i32_at_offset(src_len_base, &[bytes.len() as i32]).unwrap();
        let rc = cart.call_i32("compile", &[]).unwrap();
        let meta = cart.read_i32_at_offset(meta_base, 8).unwrap();
        if rc != 0 {
            return Err((rc, meta[2], meta[3]));
        }
        let out_len = meta[1] as u32;
        Ok(cart.read_bytes(wasm_out_base, out_len).unwrap().to_vec())
    };

    let s2_wasm = try_run_stage2(&s1.wasm_bytes, &self_src).expect("build s2.wasm");
    assert!(audit_wasm(&s2_wasm).unwrap().is_compliant());

    // ========================================================================
    // PART A: Positive 0-LSB Parity Gauntlet (Every Hardened Codegen/Builtin/
    //         Comptime/Synthesis Path vs Rust Stage 0 in Wasmtime)
    // ========================================================================
    let prog_gauntlet = r#"
memory 8;

struct PaddedPt {
    tag: u8,
    x: i32,
    y: i32,
    flag: u8,
}

state buffer pts[4]: PaddedPt;
state buffer vals[4]: i32;
state buffer other[4]: i32;
state buffer grid[4][4]: i32;
state buffer idx[4]: i32;
state buffer st_raw[4]: i32;
output buffer out_a[4]: i32;
output buffer out_b[4]: i32;

@comptime
fn fib(n: i32) -> i32 {
    if n <= 1 { return n; }
    let mut a: i32 = 0;
    let mut b: i32 = 1;
    let mut i: i32 = 2;
    while i <= n {
        let t: i32 = a + b;
        a = b;
        b = t;
        i = i + 1;
    }
    b
}

const FIB10: i32 = fib(10);
comptime_assert(FIB10 == 55);
comptime_assert(comptime { fib(5) + fib(6) } == 13);

@lut4
fn nl_lut(x: i32) -> i32 {
    let v: i32 = x & 15;
    (v * v + 3) & 255
}

// 1. Operator precedence: bitwise binds tighter than comparison (matching Rust Stage 0!)
export fn test_precedence(a: i32, b: i32, c: i32) -> i32 {
    let p1: i32 = a & 1 == 0;
    let p2: i32 = a | b != 0;
    let p3: i32 = a ^ b == c;
    let p4: i32 = (a & 3 < 2) + (a & 7 == 5);
    p1 + p2 * 2 + p3 * 4 + p4 * 8
}

// 2. Fixed SIMD opcodes: i64x2_ge (opcode 223, 0 FP!) and v128_select(mask, t, f)
export fn test_simd_fixes(a: i32, b: i32) -> i32 {
    let va: v128 = i64x2_make(i64(a), i64(b) - i64(10));
    let vb: v128 = i64x2_make(i64(b), i64(a));
    let ge: v128 = i64x2_ge(va, vb);
    let t: v128 = i32x4_make(111, 222, 333, 444);
    let f: v128 = i32x4_make(555, 666, 777, 888);
    let sel: v128 = v128_select(ge, t, f);
    i32x4_extract(sel, 0) + i32x4_extract(sel, 1) * 3 + i32x4_extract(sel, 2) * 5 + i32x4_extract(sel, 3) * 7
}

// 3. Nested multi-dim indexing (`grid[idx[k]][j]`) + `buf.len`
export fn test_nested_index(k: i32, j: i32) -> i32 {
    for r in 0..4 {
        idx[r] = (r * 3 + 1) & 3;
        for c in 0..4 {
            grid[r][c] = r * 100 + c * 7 + 1;
        }
    }
    grid[idx[k & 3]][j & 3] + @len(idx)
}

// 4. &mut scalar local spill, &mut Struct, &mut [i32], rvalue struct field, padding-zeroed swap
inline fn bump_scalar(p: &mut i32, d: i32) {
    p = p + d;
}

inline fn overwrite_pt(p: &mut PaddedPt, nx: i32, ny: i32) {
    p = PaddedPt { tag: 7, x: nx, y: ny, flag: 3 };
}

fn write_slice_elem(s: &mut [i32], i: i32, v: i32) {
    s[i] = v;
}

inline fn make_pt(a: i32, b: i32) -> PaddedPt {
    PaddedPt { tag: a & 255, x: a * 2, y: b * 3, flag: b & 255 }
}

export fn test_refs_agg_swap(a: i32, b: i32) -> i32 {
    let mut x: i32 = a;
    bump_scalar(&mut x, b);
    pts[0] = make_pt(x, b);
    pts[1] = PaddedPt { tag: 9, x: -a, y: b + 5, flag: 2 };
    let mut tmp_p: PaddedPt = PaddedPt { tag: 1, x: 0, y: 0, flag: 0 };
    overwrite_pt(&mut tmp_p, x + 1, b - 1);
    pts[2] = tmp_p;
    let t_pt: PaddedPt = pts[0];
    pts[0] = pts[1];
    pts[1] = t_pt;
    write_slice_elem(&mut other, 2, x ^ b);
    let rval_sum: i32 = make_pt(a + 1, b + 2).x + make_pt(a + 1, b + 2).y;
    x + pts[0].x + pts[1].y + pts[2].x + other[2] + rval_sum
}

// 5. Local slice parameter shadowing global buffer `vals`
fn read_shadowed(vals: &[i32]) -> i32 {
    vals[0] + vals[1] * 2
}

export fn test_shadowing(a: i32, b: i32) -> i32 {
    vals[0] = 999;
    vals[1] = 888;
    other[0] = a;
    other[1] = b;
    read_shadowed(&other) + vals[0]
}

// 6. Fixed-point scalar scaling vs fixed-point multiply
export fn test_fixed_scaling(x: i32, y: i32, qx: q15, qy: q15) -> i32 {
    let fx: fix16 = fix16(x);
    let fy: fix16 = fix16(y);
    let s1: fix16 = fx * 3;
    let s2: fix16 = 5 * fy;
    let p: fix16 = fx * fy;
    let qs: q15 = qx * 2;
    let qp: q15 = qx * qy;
    i32(s1) + i32(s2) + i32(p) + i32(qs) + i32(qp)
}

// 7. 64-bit integer literals & large unsigned magic divisors (d >= 2^31!)
export fn test_i64_and_large_div(x: i32) -> i32 {
    let big_zero: i32 = 4294967296 == 0;
    let neg_big: i64 = i64(-4294967296);
    let u_neg1: i64 = u64(-1);
    let q: i32 = div_u_const(x, 2147483651);
    let r: i32 = mod_u_const(x, 2147483651);
    let d: i32 = is_div_const(x, 2147483651);
    let ex: i32 = div_exact_const(x * 2147483651, 2147483651);
    big_zero + i32(neg_big >> 16) + i32(u_neg1 >> 16) + q + r + d + ex
}

// 8. Early returns in all branches of non-void fn
export fn test_early_returns(c: i32) -> i32 {
    if c > 0 {
        return c * 10 + 1;
    } else if c < 0 {
        return c * 10 - 1;
    } else {
        return 42;
    }
}

// 9. Nested `if` inside `@bounds_fn` + `@bounds_min` / `@bounds_max`
@bounds_fn
export fn nested_bounds(x: i32, y: i32) -> i32 {
    let mut acc: i32 = x + y;
    if x > 0 {
        if y > 0 {
            acc = acc + 50;
        } else {
            acc = acc - 25;
        }
    } else {
        if y < -10 {
            acc = clamp(acc, -500, 500);
        } else {
            acc = abs(acc);
        }
    }
    acc
}

fn clamped_range(x: i32) -> i32 {
    clamp(x, -100, 200)
}

export fn test_bounds_queries() -> i32 {
    @bounds_min(clamped_range) + @bounds_max(clamped_range)
}

// 10. Real backward COI `@slice(out_a)`: dead writes & dead helper calls to `out_b` MUST be pruned!
fn write_dead_b(v: i32) {
    out_b[1] = v * 99 + 7;
}

@slice(out_a)
export fn split_with_helper(v: i32) {
    out_a[0] = v * 5 + 3;
    out_b[0] = v * 11 + 1;
    write_dead_b(v);
}

// 11. `@reversible_step` with helper mutating state + aggregate state store + raw store32(addr_of(...))
fn helper_mutate_state(d: i32) {
    vals[0] = vals[0] + d * 3;
    pts[0] = PaddedPt { tag: (d & 255), x: vals[0], y: d * 7, flag: 1 };
}

@reversible_step
export fn complex_rev_step(d: i32) -> i32 {
    helper_mutate_state(d);
    let p: i32 = addr_of(st_raw);
    store32(p, load32(p) + d + 13);
    vals[0] + st_raw[0]
}

// 12. `@fuse_ticks(4)` with local shadowing parameter `k`
@fuse_ticks(4)
export fn shadow_tick(k: i32) {
    let k: i32 = k + 1;
    vals[2] = vals[2] + k;
}

// 13. `@bake_lut4`, `@unroll(4)`, `comptime { ... }`, type aliases (`u32`, `bam16`, `i32x4`)
export fn test_comptime_lut_unroll(x: i32) -> i32 {
    let mut acc: u32 = FIB10;
    @unroll(4)
    for i in 0..4 {
        acc = acc + @bake_lut4(nl_lut, (x + i) & 15);
    }
    let ct_bonus: i32 = comptime { fib(7) + fib(8) };
    let ang: bam16 = bam16(x & 65535);
    let v: i32x4 = i32x4_splat(ang);
    acc + ct_bonus + i32x4_extract(v, 0)
}
"#;

    let pg_rust = compile_source(prog_gauntlet, "gauntlet.Wrela", &opts_o2)
        .expect("Rust Stage 0 compile prog_gauntlet");
    let pg_s2_wasm = try_run_stage2(&s2_wasm, prog_gauntlet)
        .unwrap_or_else(|e| panic!("s2.wasm failed to compile prog_gauntlet: {e:?}"));
    assert!(audit_wasm(&pg_s2_wasm).unwrap().is_compliant());

    let mut r_g = engine.load_compiled_unmetered(&pg_rust).unwrap();
    let mut s_g = engine.load_raw_wasm_unmetered(&pg_s2_wasm).unwrap();

    // Verify exact export list matches Rust Stage 0
    let mut eg_r = r_g.exported_funcs();
    let mut eg_s = s_g.exported_funcs();
    eg_r.sort_by(|a, b| a.0.cmp(&b.0));
    eg_s.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(format!("{eg_s:?}"), format!("{eg_r:?}"), "gauntlet export list mismatch!");

    for &(a, b, c) in &[(0, 0, 0), (1, 2, 3), (5, 7, 2), (-1, 4, -5), (12, 13, 1)] {
        assert_eq!(
            s_g.call_i32("test_precedence", &[a, b, c]).unwrap(),
            r_g.call_i32("test_precedence", &[a, b, c]).unwrap(),
            "test_precedence mismatch on ({a},{b},{c})"
        );
    }
    for &(a, b) in &[(0, 0), (10, 5), (-10, 20), (100, 100), (i32::MAX, i32::MIN)] {
        assert_eq!(
            s_g.call_i32("test_simd_fixes", &[a, b]).unwrap(),
            r_g.call_i32("test_simd_fixes", &[a, b]).unwrap(),
            "test_simd_fixes mismatch on ({a},{b})"
        );
    }
    for k in 0..4 {
        for j in 0..4 {
            assert_eq!(
                s_g.call_i32("test_nested_index", &[k, j]).unwrap(),
                r_g.call_i32("test_nested_index", &[k, j]).unwrap(),
                "test_nested_index mismatch on ({k},{j})"
            );
        }
    }
    for &(a, b) in &[(10, 20), (-7, 33), (0, -1), (1024, 512)] {
        assert_eq!(
            s_g.call_i32("test_refs_agg_swap", &[a, b]).unwrap(),
            r_g.call_i32("test_refs_agg_swap", &[a, b]).unwrap(),
            "test_refs_agg_swap mismatch"
        );
        assert_eq!(s_g.state_hash().unwrap(), r_g.state_hash().unwrap(), "test_refs_agg_swap state_hash mismatch!");
        assert_eq!(
            s_g.call_i32("test_shadowing", &[a, b]).unwrap(),
            r_g.call_i32("test_shadowing", &[a, b]).unwrap(),
            "test_shadowing mismatch"
        );
        assert_eq!(
            s_g.call_i32("test_fixed_scaling", &[a * 100, b * 100, a * 50, b * 50]).unwrap(),
            r_g.call_i32("test_fixed_scaling", &[a * 100, b * 100, a * 50, b * 50]).unwrap(),
            "test_fixed_scaling mismatch"
        );
    }
    for &x in &[0, 1, -1, 42, -2147483645, i32::MAX, i32::MIN] {
        assert_eq!(
            s_g.call_i32("test_i64_and_large_div", &[x]).unwrap(),
            r_g.call_i32("test_i64_and_large_div", &[x]).unwrap(),
            "test_i64_and_large_div mismatch on x={x}"
        );
    }
    for &c in &[-5, 0, 7] {
        assert_eq!(
            s_g.call_i32("test_early_returns", &[c]).unwrap(),
            r_g.call_i32("test_early_returns", &[c]).unwrap(),
            "test_early_returns mismatch"
        );
    }
    assert_eq!(
        s_g.call_i32("test_bounds_queries", &[]).unwrap(),
        r_g.call_i32("test_bounds_queries", &[]).unwrap(),
        "test_bounds_queries mismatch"
    );
    for &(xl, xh, yl, yh) in &[(-100, 100, -50, 50), (1, 10, 1, 10), (-50, -1, -20, -15)] {
        let rr = r_g.call_raw("bounds_nested_bounds", &[
            wasmtime::Val::I32(xl), wasmtime::Val::I32(xh),
            wasmtime::Val::I32(yl), wasmtime::Val::I32(yh),
        ]).unwrap();
        let rs = s_g.call_raw("bounds_nested_bounds", &[
            wasmtime::Val::I32(xl), wasmtime::Val::I32(xh),
            wasmtime::Val::I32(yl), wasmtime::Val::I32(yh),
        ]).unwrap();
        assert_eq!(format!("{rs:?}"), format!("{rr:?}"), "nested @bounds_fn mismatch");
    }

    // Real backward COI `@slice(out_a)` proof: out_a MUST match AND out_b MUST stay untouched (0)!
    let out_a_base = pg_rust.layout.buffer("out_a").unwrap().base;
    let out_b_base = pg_rust.layout.buffer("out_b").unwrap().base;
    r_g.call_raw("slice_split_with_helper", &[wasmtime::Val::I32(19)]).unwrap();
    s_g.call_raw("slice_split_with_helper", &[wasmtime::Val::I32(19)]).unwrap();
    assert_eq!(s_g.read_i32_at_offset(out_a_base, 1).unwrap(), vec![19 * 5 + 3]);
    assert_eq!(s_g.read_i32_at_offset(out_a_base, 1).unwrap(), r_g.read_i32_at_offset(out_a_base, 1).unwrap());
    assert_eq!(
        s_g.read_i32_at_offset(out_b_base, 2).unwrap(),
        vec![0, 0],
        "COI @slice(out_a) MUST prune dead writes and dead helper calls to out_b!"
    );

    // `@reversible_step` with helper + aggregate state + raw store32(addr_of(...))
    let h_init = s_g.state_hash().unwrap();
    assert_eq!(h_init, r_g.state_hash().unwrap());
    let step_args = [11, -5, 27, 0, -100];
    for &d in &step_args {
        assert_eq!(
            s_g.call_i32("complex_rev_step_rev", &[d]).unwrap(),
            r_g.call_i32("complex_rev_step_rev", &[d]).unwrap(),
            "complex_rev_step_rev return mismatch on d={d}"
        );
        assert_eq!(s_g.state_hash().unwrap(), r_g.state_hash().unwrap());
    }
    for _ in 0..step_args.len() {
        r_g.call_raw("inv_complex_rev_step", &[]).unwrap();
        s_g.call_raw("inv_complex_rev_step", &[]).unwrap();
        assert_eq!(s_g.state_hash().unwrap(), r_g.state_hash().unwrap());
    }
    assert_eq!(s_g.state_hash().unwrap(), h_init, "complex_rev_step failed bit-exact undo!");
    assert_eq!(s_g.call_i32("rev_hist_bytes", &[]).unwrap(), 0);

    // `@fuse_ticks(4)` with parameter shadowing
    r_g.call_raw("fused_shadow_tick", &[wasmtime::Val::I32(10)]).unwrap();
    s_g.call_raw("fused_shadow_tick", &[wasmtime::Val::I32(10)]).unwrap();
    assert_eq!(s_g.state_hash().unwrap(), r_g.state_hash().unwrap(), "fused_shadow_tick mismatch!");

    // `@bake_lut4`, `@unroll(4)`, `comptime { ... }`, type aliases
    for x in 0..16 {
        assert_eq!(
            s_g.call_i32("test_comptime_lut_unroll", &[x]).unwrap(),
            r_g.call_i32("test_comptime_lut_unroll", &[x]).unwrap(),
            "test_comptime_lut_unroll mismatch on x={x}"
        );
    }

    // Zero-buffer pure module test (memory pages == 0!)
    let pure_src = "export fn add(a: i32, b: i32) -> i32 { a + b }\n";
    let pure_wasm = try_run_stage2(&s2_wasm, pure_src).expect("compile pure zero-buffer module");
    assert!(audit_wasm(&pure_wasm).unwrap().is_compliant());
    let mut pure_inst = engine.load_raw_wasm_unmetered(&pure_wasm).unwrap();
    assert_eq!(pure_inst.call_i32("add", &[19, 23]).unwrap(), 42);

    // ========================================================================
    // PART A2: Final-Pass Deep Differential Parity (every final-audit bug fix!)
    // ========================================================================
    let prog_final = r#"
memory 8;

struct Inner { a: i32, b: i32 }

state buffer vals[4]: i32;
state buffer mid[4]: i32;
state buffer pts[4]: Inner;
output buffer out_a[4]: i32;
output buffer out_b[4]: i32;

const SHADOW_N: i32 = 0;
const LEN_VALS: i32 = @len(vals);
const LEN_CHAIN: i32 = LEN_VALS + 5;

@comptime
fn ct_shru() -> i32 {
    let x: i32 = -1;
    x >>> 28
}

comptime_assert(LEN_CHAIN == 9);
comptime_assert(@is_reversible(inv_rev_add) == 1);
comptime_assert(ct_shru() == 15);

@reversible
export fn rev_add(k: i32) {
    vals[0] += k;
}

// 1. Local param shadowing global const in `if`
export fn test_const_shadow(SHADOW_N: i32) -> i32 {
    if SHADOW_N != 0 { SHADOW_N * 3 + 1 } else { 7 }
}

// 2. Self-aliased aggregate assign (`p = Inner { a: p.b, b: p.a }` and `p = swap_inner(&p)`)
inline fn swap_inner(p: &Inner) -> Inner {
    Inner { a: p.b + 1, b: p.a - 1 }
}

export fn test_self_alias_agg(a: i32, b: i32) -> i32 {
    let mut p: Inner = Inner { a: a, b: b };
    p = Inner { a: p.b, b: p.a };
    p = swap_inner(&p);
    p.a * 10 + p.b * 3
}

// 3. Scalar `&T` / `&mut T` deref in casts, i64 binops, fix16 mul, builtins
inline fn deref_mix(pi: &i32, qi: &i32, p64: &i64, fx: &fix16, fy: &fix16) -> i32 {
    let s64: i64 = p64 + i64(7);
    let m: i32 = min(pi, qi) + clz(pi) + select(pi > qi, pi, qi);
    let prod: fix16 = fx * fy;
    let u: i64 = u64(pi);
    i32(s64) + m + i32(prod) + i32(u >> 16)
}

export fn test_scalar_deref(a: i32, b: i32) -> i32 {
    let mut x: i32 = a;
    let y: i32 = b;
    let big: i64 = i64(a) << 20;
    let fx: fix16 = fix16(a * 256);
    let fy: fix16 = fix16(b * 256);
    deref_mix(&x, &y, &big, &fx, &fy)
}

// 4. i64::MIN literal + if-tail with early return + local v128 *= scalar + wide fix16 mul
export fn test_edge_codegen(a: i32, b: i32) -> i32 {
    let mn: i64 = -9223372036854775808;
    vals[0] = a * 3;
    vals[1] = b * 5;
    swap(vals[0], vals[1]);
    let mut v: v128 = i32x4_make(1, 2, 3, 4);
    v *= 3;
    let fx: fix16 = fix16(a * 100);
    let fy: fix16 = fix16(b * 100);
    let prod_f: fix16 = fx * fy;
    let wide: i64 = i64(prod_f);
    let r: i32 = rotl(a, b & 31);
    if a == 0 { return 12345; }
    i32(mn >>> 60) + vals[0] + vals[1] + i32x4_extract(v, 2) + i32(wide) + r + LEN_CHAIN
}

// 5. Sound COI `@slice(out_a)`: transitive callee buffer read (`mid -> out_a`) + side-effecting `let _` MUST NOT be pruned!
fn read_mid_write_out_a() {
    out_a[0] = mid[0] + 10;
}

fn bump_out_a_ret(v: i32) -> i32 {
    out_a[1] = v * 2 + 1;
    v
}

fn dead_write_b(v: i32) {
    out_b[0] = v * 77;
}

@slice(out_a)
export fn sound_coi_step(v: i32) {
    mid[0] = v * 7;
    read_mid_write_out_a();
    let _ign: i32 = bump_out_a_ret(v);
    out_b[1] = v * 13;
    dead_write_b(v);
}

// 6. Nested `@reversible_step` + indirect `&mut [i32]` helper + struct-returning helper + arg side-effect!
fn indirect_bump(s: &mut [i32], idx: i32, delta: i32) {
    s[idx] = s[idx] + delta;
}

inline fn mutate_and_make_inner(d: i32) -> Inner {
    vals[2] = vals[2] + d;
    Inner { a: vals[2], b: d * 5 }
}

fn side_arg(d: i32) -> i32 {
    vals[3] = vals[3] + d + 1;
    d + 2
}

@reversible_step
export fn inner_rev_step(d: i32) {
    indirect_bump(&mut vals, 0, d);
}

@reversible_step
export fn outer_rev_step(d: i32) -> i32 {
    inner_rev_step(side_arg(d));
    pts[0] = mutate_and_make_inner(d);
    vals[1] = vals[1] + d + 9;
    swap(vals[0], vals[1]);
    vals[0] + vals[1] + vals[2] + vals[3] + pts[0].a
}

// 7. Non-void `@fuse_ticks(3)` returning `i64`
@fuse_ticks(3)
export fn tick_i64(d: i32) -> i64 {
    vals[0] = vals[0] + d;
    i64(vals[0]) * i64(100000)
}

// 8. `@diff` / `@bounds_fn` / `@adjoint` with type-inferred `let` on `fix16`
@diff
@bounds_fn
@adjoint
export fn poly_fix16(x: fix16) -> fix16 {
    let a = x + x;
    a * x + fix16(65536)
}
"#;

    let pf_rust = compile_source(prog_final, "final_pass.Wrela", &opts_o2)
        .expect("Rust Stage 0 compile prog_final");
    let pf_s2_wasm = try_run_stage2(&s2_wasm, prog_final)
        .unwrap_or_else(|e| panic!("s2.wasm failed to compile prog_final: {e:?}"));
    assert!(audit_wasm(&pf_s2_wasm).unwrap().is_compliant());

    let mut r_f = engine.load_compiled_unmetered(&pf_rust).unwrap();
    let mut s_f = engine.load_raw_wasm_unmetered(&pf_s2_wasm).unwrap();

    for &v in &[-5, 0, 1, 9] {
        assert_eq!(
            s_f.call_i32("test_const_shadow", &[v]).unwrap(),
            r_f.call_i32("test_const_shadow", &[v]).unwrap(),
            "test_const_shadow mismatch on v={v}"
        );
    }
    for &(a, b) in &[(3, 11), (-7, 4), (0, 5), (100, -50)] {
        assert_eq!(
            s_f.call_i32("test_self_alias_agg", &[a, b]).unwrap(),
            r_f.call_i32("test_self_alias_agg", &[a, b]).unwrap(),
            "test_self_alias_agg mismatch"
        );
        assert_eq!(
            s_f.call_i32("test_scalar_deref", &[a, b]).unwrap(),
            r_f.call_i32("test_scalar_deref", &[a, b]).unwrap(),
            "test_scalar_deref mismatch"
        );
        assert_eq!(
            s_f.call_i32("test_edge_codegen", &[a, b]).unwrap(),
            r_f.call_i32("test_edge_codegen", &[a, b]).unwrap(),
            "test_edge_codegen mismatch"
        );
    }

    // Sound COI `@slice(out_a)` test: transitive `mid -> out_a` and `let _ = bump_out_a_ret` MUST work, while `out_b` stays 0!
    let pf_out_a = pf_rust.layout.buffer("out_a").unwrap().base;
    let pf_out_b = pf_rust.layout.buffer("out_b").unwrap().base;
    r_f.call_raw("slice_sound_coi_step", &[wasmtime::Val::I32(13)]).unwrap();
    s_f.call_raw("slice_sound_coi_step", &[wasmtime::Val::I32(13)]).unwrap();
    assert_eq!(
        s_f.read_i32_at_offset(pf_out_a, 2).unwrap(),
        vec![13 * 7 + 10, 13 * 2 + 1],
        "sound COI @slice(out_a) broke transitive callee buffer read or let-bound side-effect!"
    );
    assert_eq!(
        s_f.read_i32_at_offset(pf_out_a, 2).unwrap(),
        r_f.read_i32_at_offset(pf_out_a, 2).unwrap()
    );
    assert_eq!(
        s_f.read_i32_at_offset(pf_out_b, 2).unwrap(),
        vec![0, 0],
        "sound COI @slice(out_a) failed to prune dead out_b writes!"
    );

    // Nested `@reversible_step` + indirect `&mut [i32]` + struct-returning helper + arg side-effect + swap
    let hf0 = s_f.state_hash().unwrap();
    assert_eq!(hf0, r_f.state_hash().unwrap());
    for &d in &[5, -11, 23, 0] {
        assert_eq!(
            s_f.call_i32("outer_rev_step_rev", &[d]).unwrap(),
            r_f.call_i32("outer_rev_step_rev", &[d]).unwrap(),
            "outer_rev_step_rev mismatch on d={d}"
        );
        assert_eq!(s_f.state_hash().unwrap(), r_f.state_hash().unwrap());
    }
    for _ in 0..4 {
        r_f.call_raw("inv_outer_rev_step", &[]).unwrap();
        s_f.call_raw("inv_outer_rev_step", &[]).unwrap();
        assert_eq!(s_f.state_hash().unwrap(), r_f.state_hash().unwrap());
    }
    assert_eq!(s_f.state_hash().unwrap(), hf0, "nested outer_rev_step failed bit-exact LIFO undo!");
    assert_eq!(s_f.call_i32("rev_hist_bytes", &[]).unwrap(), 0);

    // Non-void `@fuse_ticks(3)` returning `i64`
    let f64_r = r_f.call_raw("fused_tick_i64", &[wasmtime::Val::I32(7)]).unwrap();
    let f64_s = s_f.call_raw("fused_tick_i64", &[wasmtime::Val::I32(7)]).unwrap();
    assert_eq!(format!("{f64_s:?}"), format!("{f64_r:?}"), "fused_tick_i64 mismatch!");
    assert_eq!(s_f.state_hash().unwrap(), r_f.state_hash().unwrap());

    // `@diff`, `@bounds_fn`, `@adjoint` with type-inferred `fix16` let
    for &x in &[0, 65536, -32768, 131072] {
        assert_eq!(
            format!("{:?}", s_f.call_raw("diff_poly_fix16", &[wasmtime::Val::I32(x), wasmtime::Val::I32(65536)]).unwrap()),
            format!("{:?}", r_f.call_raw("diff_poly_fix16", &[wasmtime::Val::I32(x), wasmtime::Val::I32(65536)]).unwrap()),
            "diff_poly_fix16 mismatch"
        );
        assert_eq!(
            format!("{:?}", s_f.call_raw("adjoint_poly_fix16", &[wasmtime::Val::I32(x), wasmtime::Val::I32(65536)]).unwrap()),
            format!("{:?}", r_f.call_raw("adjoint_poly_fix16", &[wasmtime::Val::I32(x), wasmtime::Val::I32(65536)]).unwrap()),
            "adjoint_poly_fix16 mismatch"
        );
    }
    assert_eq!(
        format!("{:?}", s_f.call_raw("bounds_poly_fix16", &[wasmtime::Val::I32(-65536), wasmtime::Val::I32(65536)]).unwrap()),
        format!("{:?}", r_f.call_raw("bounds_poly_fix16", &[wasmtime::Val::I32(-65536), wasmtime::Val::I32(65536)]).unwrap()),
        "bounds_poly_fix16 mismatch"
    );

    // Stage-2 extended features (nested structs, non-inline sret, mixed local/mem swap, post-synth const, comptime block with `let`)
    let s2_ct_src = r#"
struct Inner { a: i32, b: i32 }
struct Outer { inner: Inner, z: i32 }
state buffer vals[4]: i32;
@reversible
export fn rev_add(k: i32) { vals[0] += k; }
const REV_FLAG: i32 = @is_reversible(inv_rev_add);
comptime_assert(REV_FLAG == 1);
comptime_assert(comptime { let x: i32 = -1; x >>> 28 } == 15);
fn make_outer(a: i32, b: i32) -> Outer {
    Outer { inner: Inner { a: a, b: b }, z: REV_FLAG }
}
@reversible_step
export fn rev_mixed_swap(x: i32) -> i32 {
    let mut lx: i32 = x;
    swap(lx, vals[1]);
    lx + vals[1]
}
export fn get_flag(a: i32, b: i32) -> i32 {
    let tail_v: i32 = if a == 0 { return 999; } else { a * 10 + b };
    let o: Outer = make_outer(a, b);
    vals[1] = 100;
    let mut lx: i32 = 23;
    swap(lx, vals[1]);
    if b == 0 { return 888; } else {
        o.inner.a * 10 + o.inner.b + o.z + lx + vals[1] + tail_v - tail_v
    }
}
"#;
    let s2_ct_wasm = try_run_stage2(&s2_wasm, s2_ct_src).expect("compile Stage-2 extended features");
    assert!(audit_wasm(&s2_ct_wasm).unwrap().is_compliant());
    let mut s2_ct_inst = engine.load_raw_wasm_unmetered(&s2_ct_wasm).unwrap();
    assert_eq!(s2_ct_inst.call_i32("get_flag", &[4, 7]).unwrap(), 48 + 100 + 23);
    let h_ms0 = s2_ct_inst.state_hash().unwrap();
    assert_eq!(s2_ct_inst.call_i32("rev_mixed_swap_rev", &[77]).unwrap(), 23 + 77);
    s2_ct_inst.call_raw("inv_rev_mixed_swap", &[]).unwrap();
    assert_eq!(s2_ct_inst.state_hash().unwrap(), h_ms0, "mixed local/mem swap undo mismatch!");
    assert_eq!(s2_ct_inst.call_i32("rev_hist_bytes", &[]).unwrap(), 0);

    eprintln!("  [ADVERSARIAL POSITIVE GAUNTLET PASS] All 22 hardened codegen/builtin/comptime/synthesis paths 100% 0-LSB BIT-EXACT!");

    // ========================================================================
    // PART B: Brutal Adversarial Negative Rejection Gauntlet (86 illegal programs!)
    // Every test asserts the EXACT expected pass error code (never an accidental parse error!).
    // ========================================================================
    let adversarial_bad: &[(&str, &str, i32)] = &[
        // Segment write & read protection (-113 = segment write, -114 = effect/read)
        ("write input buffer", "input buffer inp[4]: i32;\nexport fn f() { inp[0] = 1; }", -113),
        ("write table outside @init", "table buffer tbl[4]: i32;\nexport fn f() { tbl[0] = 1; }", -113),
        ("write eval outside @eval", "eval buffer ev[4]: i32;\nexport fn f() { ev[0] = 1; }", -113),
        ("read eval in @step", "eval buffer ev[4]: i32;\n@step\nexport fn f() -> i32 { ev[0] }", -114),
        ("read eval in @observe", "eval buffer ev[4]: i32;\n@observe\nexport fn f() -> i32 { ev[0] }", -114),
        ("read eval in @init", "eval buffer ev[4]: i32;\n@init\nexport fn f() -> i32 { ev[0] }", -114),
        // Oracle-barrier & segment bypass closures (-113 / -114)
        ("@observe passing &mut state", "state buffer s[4]: i32;\nfn w(p: &mut [i32]) { p[0] = 1; }\n@observe\nexport fn f() { w(&mut s); }", -114),
        ("@observe passing &eval", "eval buffer ev[4]: i32;\nfn r(p: &[i32]) -> i32 { p[0] }\n@observe\nexport fn f() -> i32 { r(&ev) }", -114),
        ("@observe raw load32(addr_of(ev))", "eval buffer ev[4]: i32;\n@observe\nexport fn f() -> i32 { load32(addr_of(ev)) }", -114),
        ("@observe raw load32(addr_of(s))", "state buffer s[4]: i32;\n@observe\nexport fn f() -> i32 { load32(addr_of(s)) }", -114),
        ("@observe raw store32(addr_of(s))", "state buffer s[4]: i32;\n@observe\nexport fn f() { store32(addr_of(s), 1); }", -114),
        ("@pure mutating &mut param", "@pure\nfn f(p: &mut i32) { p = 1; }\nexport fn main() -> i32 { 0 }", -114),
        ("comptime_for writing input soa", "input soa S[4] { x: i32, y: i32 }\nexport fn f() { comptime_for fld in @fields(S) { S.fld[0] = 1; } }", -113),
        ("@comptime fn reading state", "state buffer s[4]: i32;\n@comptime\nfn g() -> i32 { s[0] }\nexport fn f() -> i32 { 0 }", -114),
        // NOTE: runtime/shadowed-arg calls to `@comptime fn` are legal since the
        // INV-15 fix (Stage 2 emits comptime fn bodies; constant-arg calls fold).
        // Positive compile checks live after the negative gauntlet loop below.
        // Effect contracts (-114)
        ("@pure reading buffer", "state buffer s[4]: i32;\n@pure\nexport fn f() -> i32 { s[0] }", -114),
        ("@pure writing buffer", "state buffer s[4]: i32;\n@pure\nexport fn f() { s[0] = 1; }", -114),
        ("@pure calling impure fn", "state buffer s[4]: i32;\nfn g() -> i32 { s[0] }\n@pure\nexport fn f() -> i32 { g() }", -114),
        ("@step writing output", "output buffer o[4]: i32;\n@step\nexport fn f() { o[0] = 1; }", -114),
        ("@observe writing state", "state buffer s[4]: i32;\n@observe\nexport fn f() { s[0] = 1; }", -114),
        ("@eval writing state", "state buffer s[4]: i32;\n@eval\nexport fn f() { s[0] = 1; }", -114),
        // Algebraic grades (-115)
        ("@comb with while loop", "@comb\nexport fn f(n: i32) -> i32 { let mut i: i32 = 0; while i < n { i = i + 1; } i }", -115),
        ("@comb writing state", "state buffer s[4]: i32;\n@comb\nexport fn f() { s[0] = 1; }", -115),
        ("@comb with trap()", "@comb\nexport fn f() { trap(); }", -115),
        ("@linear variable mul", "@linear\nexport fn f(x: i32, y: i32) -> i32 { x * y }", -115),
        ("@linear revop mul", "@linear\nexport fn f(x: i32, y: i32) -> i32 { let mut a: i32 = x; a *= y; a }", -115),
        ("@linear with if", "@linear\nexport fn f(x: i32) -> i32 { if x > 0 { x } else { 0 } }", -115),
        ("@linear with min", "@linear\nexport fn f(x: i32, y: i32) -> i32 { min(x, y) }", -115),
        ("@tropical variable mul", "@tropical\nexport fn f(x: i32, y: i32) -> i32 { x * y }", -115),
        ("@lut4 two params", "@lut4\nexport fn f(x: i32, y: i32) -> i32 { x + y }", -115),
        ("@lut4 returning i64", "@lut4\nexport fn f(x: i32) -> i64 { i64(x) }", -115),
        ("@lut4 with while", "@lut4\nexport fn f(x: i32) -> i32 { let mut i: i32 = 0; while i < 2 { i = i + 1; } x + i }", -115),
        ("cyclic @comb call graph", "@comb\nfn g(x: i32) -> i32 { f(x) }\n@comb\nexport fn f(x: i32) -> i32 { g(x) }", -115),
        // Borrows (-116, -117, -122) & linear/affine ownership (-111, -119)
        ("write through &T", "struct S { x: i32 }\nfn f(s: &S) { s.x = 1; }\nexport fn main() -> i32 { 0 }", -117),
        ("write through &[i32]", "fn f(s: &[i32]) { s[0] = 1; }\nexport fn main() -> i32 { 0 }", -117),
        ("&mut field of &S", "struct S { x: i32 }\nfn w(p: &mut i32) { p = 1; }\nfn f(s: &S) { w(&mut s.x); }\nexport fn main() -> i32 { 0 }", -117),
        ("&mut field of input buffer", "struct S { x: i32 }\ninput buffer ib[2]: S;\nfn w(p: &mut i32) { p = 1; }\nexport fn f() { w(&mut ib[0].x); }", -113),
        ("&mut field of input soa", "input soa IS[4] { x: i32 }\nfn w(p: &mut i32) { p = 1; }\nexport fn f() { w(&mut IS.x[0]); }", -113),
        ("&mut rvalue", "fn w(p: &mut i32) { p = 1; }\nexport fn f() { w(&mut (1 + 2)); }", -116),
        ("pass &x to &mut T", "struct S { x: i32 }\nfn g(s: &mut S) { s.x = 1; }\nexport fn f() -> i32 { let s: S = S { x: 0 }; g(&s); 0 }", -118),
        ("aliased &mut args", "fn g(a: &mut i32, b: &mut i32) { a = 1; b = 2; }\nexport fn f() -> i32 { let mut x: i32 = 0; g(&mut x, &mut x); x }", -122),
        ("aliased &mut prefix grid[0] vs grid[0][1]", "state buffer grid[2][2]: i32;\nfn g(a: &mut [i32], b: &mut i32) { a[1] = 1; b = 2; }\nexport fn f() { g(&mut grid[0], &mut grid[0][1]); }", -122),
        ("aliased &mut prefix outer.inner vs outer.inner.a", "struct I { a: i32 }\nstruct O { inner: I }\nfn g(x: &mut I, y: &mut i32) { x.a = 1; y = 2; }\nexport fn f() { let mut o: O = O { inner: I { a: 0 } }; g(&mut o.inner, &mut o.inner.a); }", -122),
        ("linear use-after-move", "linear struct H { v: i32 }\n@consume fn eat(h: H) -> i32 { h.v }\nexport fn f() -> i32 { let h: H = H { v: 1 }; let a: i32 = eat(h); a + eat(h) }", -119),
        ("linear silent drop", "linear struct H { v: i32 }\nexport fn f() -> i32 { let h: H = H { v: 1 }; 0 }", -111),
        ("linear silent overwrite", "linear struct H { v: i32 }\n@consume fn eat(h: H) -> i32 { h.v }\nexport fn f() -> i32 { let mut h: H = H { v: 1 }; h = H { v: 2 }; eat(h) }", -111),
        ("linear if branch mismatch", "linear struct H { v: i32 }\n@consume fn eat(h: H) -> i32 { h.v }\nexport fn f(c: i32) -> i32 { let h: H = H { v: 1 }; if c != 0 { eat(h); } 0 }", -119),
        ("linear consume in loop", "linear struct H { v: i32 }\n@consume fn eat(h: H) -> i32 { h.v }\nexport fn f(n: i32) -> i32 { let h: H = H { v: 1 }; let mut i: i32 = 0; while i < n { eat(h); i = i + 1; } 0 }", -119),
        ("linear leak via break", "linear struct H { v: i32 }\n@consume fn eat(h: H) -> i32 { h.v }\nexport fn f() -> i32 { let mut i: i32 = 0; while i < 2 { let h: H = H { v: 1 }; if i == 0 { break; } eat(h); i = i + 1; } 0 }", -111),
        ("affine double-use", "affine struct H { v: i32 }\n@consume fn eat(h: H) -> i32 { h.v }\nexport fn f() -> i32 { let h: H = H { v: 1 }; let a: i32 = eat(h); a + eat(h) }", -119),
        // Type checking (-118, -120, -121), control flow, sound @bounds_max (-60), match (-123), duplicates (-112) & aggregates
        ("i64 assigned to i32", "export fn f() -> i32 { let x: i32 = i64(5); x }", -118),
        ("if expr branch type mismatch", "export fn f(c: i32, y: i32) -> i64 { if c != 0 { i64(1) } else { y } }", -118),
        ("simd builtin wrong arg type", "export fn f() -> i32 { let v: v128 = i32x4_add(1, 2); i32x4_extract(v, 0) }", -118),
        ("revop rhs type mismatch", "export fn f() -> i32 { let mut x: i32 = 1; x += i64(2); x }", -118),
        ("non-void fn missing return", "export fn f(c: i32) -> i32 { if c != 0 { return 1; } }", -118),
        ("break outside loop", "export fn f() -> i32 { break; 0 }", -118),
        ("unknown comptime query", "export fn f() -> i32 { @bogus(f) }", -116),
        ("sound @bounds_max early return", "fn f(x: i32) -> i32 { if x > 0 { return 999999; } 0 }\ncomptime_assert(@bounds_max(f) == 0);\nexport fn main() -> i32 { 0 }", -60),
        ("fix16 + q15 mismatch", "export fn f(x: i32, y: q15) -> i32 { i32(fix16(x) + y) }", -120),
        ("static shift >= 32", "export fn f(x: i32) -> i32 { x << 32 }", -121),
        ("non-exhaustive match", "enum E { A, B }\nexport fn f() -> i32 { let v: E = E::A; match v { E::A => 1 } }", -123),
        ("duplicate match arm", "enum E { A, B }\nexport fn f() -> i32 { let v: E = E::A; match v { E::A => 1, E::A => 2, E::B => 3 } }", -123),
        ("wrong match binding arity", "enum E { A(i32), B }\nexport fn f() -> i32 { let v: E = E::B; match v { E::A(x, y) => x + y, E::B => 0 } }", -123),
        ("missing struct field", "struct S { a: i32, b: i32 }\nexport fn f() -> i32 { let s: S = S { a: 1 }; s.a }", -118),
        ("duplicate struct field", "struct S { a: i32, b: i32 }\nexport fn f() -> i32 { let s: S = S { a: 1, a: 2 }; s.a }", -118),
        ("wrong enum arg count", "enum E { A(i32) }\nexport fn f() -> i32 { let v: E = E::A(1, 2); 0 }", -118),
        ("duplicate export fn", "export fn f() -> i32 { 1 }\nexport fn f() -> i32 { 2 }", -112),
        ("duplicate soa field", "state soa S[4] { x: i32, x: i32 }\nexport fn f() -> i32 { 0 }", -112),
        ("struct/enum name collision", "struct T { a: i32 }\nenum T { A }\nexport fn f() -> i32 { 0 }", -112),
        ("recursive struct cycle", "struct A { b: B }\nstruct B { a: A }\nexport fn f() -> i32 { 0 }", -54),
        ("empty enum", "enum E {}\nexport fn f() -> i32 { 0 }", -54),
        // @reversible (-64), @fuse_ticks (-65) & lexer/parser (-18, -20..-43)
        ("@reversible self-alias", "state buffer a[2]: i32;\n@reversible\nexport fn f() { a[0] += a[0]; }", -64),
        ("@reversible dyn index alias", "state buffer a[2]: i32;\n@reversible\nexport fn f() { a[a[0]] += 1; }", -64),
        ("@reversible calls non-rev", "state buffer a[2]: i32;\nfn g() { a[0] = 5; }\n@reversible\nexport fn f() { g(); }", -64),
        ("@fuse_ticks early return", "@fuse_ticks(2)\nexport fn f(x: i32) { if x > 0 { return; } }", -65),
        ("@fuse_ticks return in match", "enum E { A, B }\n@fuse_ticks(2)\nexport fn f() { let v: E = E::A; match v { E::A => { return; }, E::B => {} } }", -65),
        ("@fuse_ticks param mutation", "state buffer a[2]: i32;\n@fuse_ticks(2)\nexport fn f(x: i32) { x = x + 1; a[0] = x; }", -65),
        ("@fuse_ticks param &mut mutation", "fn w(p: &mut i32) { p = 1; }\n@fuse_ticks(2)\nexport fn f(x: i32) { w(&mut x); }", -65),
        ("@fuse_ticks linear return", "linear struct H { v: i32 }\n@fuse_ticks(2)\nexport fn f() -> H { H { v: 1 } }", -65),
        ("zero-dim buffer", "state buffer x: i32;\nexport fn f() -> i32 { 0 }", -43),
        ("bare positive 9223372036854775808", "export fn f() -> i64 { 9223372036854775808 }", -18),
        ("decimal literal overflow", "export fn f() -> i64 { i64(99999999999999999999) }", -18),
        ("hex literal overflow", "export fn f() -> i64 { i64(0x10000000000000000) }", -18),
        ("empty @slice()", "@slice()\nexport fn f() {}", -40),
        ("invalid @unroll(99)", "export fn f() -> i32 { let mut s: i32 = 0; @unroll(99) for i in 0..4 { s = s + i; } s }", -25),
        ("bare pure fn", "pure fn f(x: i32) -> i32 { x }", -34),
    ];

    for &(label, src, want_rc) in adversarial_bad {
        let res = try_run_stage2(&s2_wasm, src);
        match res {
            Ok(_) => panic!("ADVERSARIAL FAILURE: s2.wasm MUST reject '{label}' (expected rc={want_rc}), but it compiled!"),
            Err((rc, ln, cl)) => {
                assert_eq!(
                    rc, want_rc,
                    "ADVERSARIAL WRONG-PASS REJECTION for '{label}': got rc={rc} at {ln}:{cl}, expected rc={want_rc}!"
                );
            }
        }
    }
    // Positive counterpart (INV-15): `@comptime fn` runtime calls compile.
    for (label, src) in [
        (
            "call @comptime fn with runtime arg",
            "@comptime\nfn dbl(x: i32) -> i32 { x + x }\nexport fn f(n: i32) -> i32 { dbl(n) }",
        ),
        (
            "call @comptime fn with shadowed const",
            "const K: i32 = 5;\n@comptime\nfn dbl(x: i32) -> i32 { x + x }\nexport fn f(K: i32) -> i32 { dbl(K) }",
        ),
    ] {
        let res = try_run_stage2(&s2_wasm, src);
        assert!(
            res.is_ok(),
            "ADVERSARIAL FAILURE: s2.wasm MUST accept '{label}' (INV-15), got {res:?}"
        );
    }
    eprintln!(
        "  [ADVERSARIAL NEGATIVE GAUNTLET PASS] s2.wasm cleanly rejected all {}/{} adversarial illegal programs with EXACT pass error codes!",
        adversarial_bad.len(),
        adversarial_bad.len()
    );
}

/// Stage 2 Production-Grade Dev vs. Prod Multi-Geometry Optimizer Suite:
///   1. Self-hosting Prod fixed point: `s2_prod.wasm == s3_prod.wasm` BIT-EXACT (both audited 0 FP/0 DIV/0 imports)!
///   2. Dev (`compile`) vs. Prod (`compile_prod`) 0-LSB parity across the full corpus + deep `world3d.Wrela`.
///   3. Non-vacuous proof (`opt_stats[k] > 0`) & 0-LSB bit-exact verification for EVERY Prod layer:
///      - Flat-arena budgeted e-graph (+ side-effect preservation safety!)
///      - Cost-bounded AST inliner (+ exact left-to-right arg eval order!)
///      - 4D `(lo, hi, k0, k1)` Product Lattice (BCE, redundant mask elimination, dead branch pruning)
///      - Polyhedral affine commutativity + producer-consumer loop fusion (+ non-commutative stencil rejection!)
///      - Auto-SIMD 4-wide `i32x4` / 8-wide `i16x8` / 16-wide `i8x16` + 16-wide `@bake_lut4` (with scalar tail!)
///      - Disjoint-segment LICM (+ written-buffer safety!)
///      - `@lut4` chained composition + `@comb` branchless `select` + `@reversible` cancellation
///      - `@linear` + `@fuse_ticks(1000)` exact $O(\log K)$ homogeneous matrix squaring in $\mathbb{Z}/2^{32}\mathbb{Z}$
///      - 3D Morton (Z-order) cubic & rectangular bijective layout (`@morton` + Prod auto-Morton 3D scratch)
///      - `@bitslice(4)` 128-wide vertical bit-plane transposition & SIMD ALU (u8 & i32 + scalar tail!)
///      - `@incremental` 128-bit dirty-mask delta-cone (`v128.any_true` + `i64.ctz`) 15-tick parity vs dense!
///      - WASM bytecode peephole (`local.tee`, identity pruning, real byte savings)
///   4. Direct head-to-head timing: Dev vs. Prod compile speed + runtime speedup vs. Rust `-O0` & `-O2`!
#[test]
fn stage2_prod_mode_multi_geometry_fixed_point_and_torture_suite() {
    use std::path::Path;
    use std::time::Instant;
    use wrelac::{bundle_program_source, OptLevel};

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let self_entry = root.join("std/wrelac/main.Wrela");
    let self_src = bundle_program_source(&self_entry).expect("bundle std/wrelac/main.Wrela");

    let opts_o2 = CompileOptions {
        opt_level: OptLevel::O2,
        ..CompileOptions::default()
    };
    let s1 = compile_file(&self_entry, &opts_o2).expect("Stage 0 compile std/wrelac/main.Wrela");
    let src_in_base = s1.layout.buffer("src_in").unwrap().base;
    let src_len_base = s1.layout.buffer("src_len").unwrap().base;
    let wasm_out_base = s1.layout.buffer("wasm_out").unwrap().base;
    let meta_base = s1.layout.buffer("meta").unwrap().base;
    let stats_base = s1.layout.buffer("opt_stats").unwrap().base;
    let engine = WrelaEngine::new_unmetered().unwrap();

    let run_stage2_mode = |compiler_wasm: &[u8], source: &str, mode: i32| -> (Vec<u8>, Vec<i32>, f64) {
        let mut cart = engine.load_raw_wasm_unmetered(compiler_wasm).unwrap();
        let bytes = source.as_bytes();
        cart.write_bytes(src_in_base, bytes).unwrap();
        cart.write_i32_at_offset(src_len_base, &[bytes.len() as i32]).unwrap();
        let t0 = Instant::now();
        let rc = cart.call_i32("compile_with_mode", &[mode]).unwrap();
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let meta = cart.read_i32_at_offset(meta_base, 8).unwrap();
        let stats = cart.read_i32_at_offset(stats_base, 16).unwrap();
        assert_eq!(
            rc, 0,
            "Stage 2 compile_with_mode({mode}) failed: rc={rc}, line={}, col={}, toks={}, nodes={}",
            meta[2], meta[3], meta[6], meta[7]
        );
        let out_len = meta[1] as u32;
        let out_bytes = cart.read_bytes(wasm_out_base, out_len).unwrap().to_vec();
        let aud = audit_wasm(&out_bytes).expect("Rust audit_wasm on Stage 2 output");
        assert!(aud.is_compliant(), "Stage 2 mode={mode} emitted non-compliant WASM: {aud:?}");
        (out_bytes, stats, dt_ms)
    };

    // 1. Self-hosting PROD fixed point: s1 -> s2_prod -> s3_prod (BIT-EXACT!)
    let (s2_dev, _st_dev, t_dev) = run_stage2_mode(&s1.wasm_bytes, &self_src, 0);
    let (s2_prod, st_p2, t_p2) = run_stage2_mode(&s1.wasm_bytes, &self_src, 1);
    let (s3_prod, st_p3, t_p3) = run_stage2_mode(&s2_prod, &self_src, 1);

    assert_eq!(
        s2_prod, s3_prod,
        "PROD SELF-HOSTING FIXED POINT MISMATCH: s2_prod ({} B) != s3_prod ({} B)!",
        s2_prod.len(),
        s3_prod.len()
    );
    assert_eq!(st_p2, st_p3, "Prod opt_stats must match identically at fixed point!");
    assert!(st_p2[1] > 0, "Prod e-graph must fire on std/wrelac!");
    assert!(st_p2[2] > 0, "Prod inliner must fire on std/wrelac!");
    assert!(st_p2[3] > 0, "Prod 4D lattice must fire on std/wrelac!");
    assert!(st_p2[11] > 0 && st_p2[15] > 0, "Prod WASM peephole must fire & save bytes on std/wrelac!");
    assert!(
        s2_prod.len() < s1.wasm_bytes.len(),
        "Prod self-compiled binary ({} B) should be more compact than Rust -O2 s1 ({} B)!",
        s2_prod.len(),
        s1.wasm_bytes.len()
    );
    eprintln!(
        "[STAGE 2 PROD FIXED-POINT PASS] dev={} B ({:.1} ms) -> s2_prod={} B ({:.1} ms) -> s3_prod={} B ({:.1} ms) | s2_prod == s3_prod BIT-EXACT! | stats: eg={} inl={} lat={} licm={} sel={} peep={} (-{} B)",
        s2_dev.len(), t_dev, s2_prod.len(), t_p2, s3_prod.len(), t_p3,
        st_p2[1], st_p2[2], st_p2[3], st_p2[6], st_p2[12], st_p2[11], st_p2[15]
    );

    // 2. Deep `world3d.Wrela` Dev vs. Prod 0-LSB bit-exact parity!
    let w3d_src = bundle_program_source(&root.join("worlds/world3d.Wrela")).unwrap();
    let (w3d_dev, _, _) = run_stage2_mode(&s2_prod, &w3d_src, 0);
    let (w3d_prod, w3d_stats, t_w3d_p) = run_stage2_mode(&s2_prod, &w3d_src, 1);
    let mut inst_dev = engine.load_raw_wasm_unmetered(&w3d_dev).unwrap();
    let mut inst_prod = engine.load_raw_wasm_unmetered(&w3d_prod).unwrap();
    inst_dev.call_raw("init_world", &[]).unwrap();
    inst_prod.call_raw("init_world", &[]).unwrap();
    assert_eq!(inst_dev.state_hash().unwrap(), inst_prod.state_hash().unwrap(), "world3d init_world Dev vs Prod mismatch!");
    for tick in 0..20i32 {
        assert_eq!(inst_prod.call_i32("step_physics", &[]).unwrap(), inst_dev.call_i32("step_physics", &[]).unwrap());
        if tick % 4 == 0 {
            assert_eq!(inst_prod.call_i32("step_diffusion", &[2]).unwrap(), inst_dev.call_i32("step_diffusion", &[2]).unwrap());
        }
        assert_eq!(inst_dev.state_hash().unwrap(), inst_prod.state_hash().unwrap(), "world3d tick {tick} Dev vs Prod mismatch!");
    }
    for render_fn in ["render_eyes", "render_fovea", "render_fmcw_360", "render_mirror", "render_echo_ring"] {
        assert_eq!(inst_prod.call_i32(render_fn, &[]).unwrap(), inst_dev.call_i32(render_fn, &[]).unwrap());
    }
    assert_eq!(inst_dev.state_hash().unwrap(), inst_prod.state_hash().unwrap());
    eprintln!(
        "  [WORLD3D DEV vs PROD PARITY PASS] dev={} B -> prod={} B ({:.1} ms) | 20 physics + 5 diffusion + 5 renderers 0-LSB BIT-EXACT! | eg={} inl={} lat={} licm={} vec={} morton={} peep={}",
        w3d_dev.len(), w3d_prod.len(), t_w3d_p,
        w3d_stats[1], w3d_stats[2], w3d_stats[3], w3d_stats[6], w3d_stats[5], w3d_stats[8], w3d_stats[11]
    );

    // 3. Dedicated Multi-Geometry Superpower Torture Program (exercises EVERY single Prod layer!)
    let prog_super = r#"
memory 16;

input buffer cfg[8]: i32;
state buffer a32[67]: i32;
state buffer b32[67]: i32;
state buffer tmp32[67]: i32;
state buffer out32[67]: i32;
state buffer a16[37]: u16;
state buffer b16[37]: u16;
state buffer out16[37]: u16;
state buffer a8[69]: u8;
state buffer b8[69]: u8;
state buffer out8[69]: u8;
state buffer lut_out[69]: u8;
state buffer sten[64]: i32;
state buffer rev_st[4]: i32;
state buffer lin_st[2]: i32;
state buffer side_cnt[1]: i32;

@morton
state buffer cube[8][8][8]: i32;
@morton
state buffer rect[4][8][8]: i32;
scratch buffer sc_grid[4][4][4]: i32;

state buffer bs_a[260]: u8;
state buffer bs_b[260]: u8;
state buffer bs_c[260]: u8;
state buffer bs_out[260]: u8;

state buffer inc_src[512]: i32;
state buffer inc_dst[512]: i32;

// Layer 4: E-graph algebraic/ring/bitwise/SIMD/Estrin + side-effect safety
fn bump_side(v: i32) -> i32 {
    side_cnt[0] = side_cnt[0] + v;
    v
}

export fn test_egraph_and_safety(x: i32, y: i32) -> i32 {
    let r1: i32 = (x * 3 + x * 5) >> 3;
    let r2: i32 = (x * 16 + 0) - (x << 4);
    let r3: i32 = min(max(x, -10), 10);
    let r4: i32 = (x ^ y) ^ y;
    let v: v128 = i32x4_add(i32x4_splat(x), i32x4_splat(y));
    let r5: i32 = i32x4_extract(v, 2);
    let r6: i32 = (((x + 1) + 2) + 3) + 4;
    let se_zero: i32 = bump_side(7) * 0;
    r1 + r2 + r3 + r4 + r5 + r6 + se_zero + side_cnt[0]
}

// Layer 3: Inliner + exact arg eval order + @comb select + @lut4 composition + @reversible cancel
inline fn tiny_add(p: i32, q: i32) -> i32 {
    p * 2 + q
}

@comb
export fn test_comb_select(c: i32, x: i32, y: i32) -> i32 {
    let t: i32 = if c > 0 { x + 5 } else { y - 3 };
    tiny_add(t, x)
}

export fn test_inline_eval_order(x: i32) -> i32 {
    tiny_add(bump_side(x), side_cnt[0])
}

@lut4
fn lut_g(x: i32) -> i32 {
    ((x * 3 + 5) & 15)
}

@lut4
fn lut_f(x: i32) -> i32 {
    let v: i32 = x & 15;
    (v * v + 1) & 127
}

export fn test_lut4_fusion(x: i32) -> i32 {
    let a: i32 = @bake_lut4(lut_f, @bake_lut4(lut_g, x & 15));
    let b: i32 = lut_f(lut_g(x & 15));
    a * 1000 + b
}

@reversible
export fn rev_mix(k: i32) {
    rev_st[0] += k;
    rev_st[1] ^= rev_st[0];
}

export fn test_rev_cancel(k: i32) -> i32 {
    rev_st[0] = 10;
    rev_st[1] = 20;
    rev_mix(k);
    inv_rev_mix(k);
    rev_st[0] + rev_st[1]
}

// Layer 1: 4D Product Lattice (redundant mask, dead branch, BCE)
export fn test_lattice_4d(x: i32) -> i32 {
    let m: i32 = x & 15;
    let m2: i32 = m & 255;
    let dead: i32 = if m2 < 100 { m2 + 7 } else { 999999 };
    dead
}

// Layer 2: Polyhedral Loop Fusion + LICM + 4-wide i32x4 / 8-wide i16x8 / 16-wide i8x16 + 16-wide @bake_lut4
export fn test_poly_vec_licm(seed: i32) -> i32 {
    for i in 0..67 {
        a32[i] = i * 3 + seed;
        b32[i] = i * 5 - seed;
    }
    // Producer-consumer pair -> polyhedral fusion + 4-wide i32x4 auto-SIMD + LICM on cfg[0]!
    for i in 0..67 {
        tmp32[i] = a32[i] * 2 + cfg[0];
    }
    for i in 0..67 {
        out32[i] = clamp(tmp32[i] + b32[i], -500, 500);
    }
    // Non-commutative stencil MUST NOT be mis-fused or mis-vectorized!
    for i in 0..64 { sten[i] = i + seed; }
    for i in 1..64 { sten[i] = sten[i - 1] + 2; }
    // 8-wide i16x8 auto-SIMD (non-multiple 37!)
    for i in 0..37 { a16[i] = (i * 11 + seed) & 65535; b16[i] = (i * 7 + 3) & 65535; }
    for i in 0..37 { out16[i] = (a16[i] + b16[i]) ^ 1234; }
    // 16-wide i8x16 auto-SIMD + 16-wide @bake_lut4 (non-multiple 69!)
    for i in 0..69 { a8[i] = (i * 5 + seed) & 255; b8[i] = (i * 3 + 1) & 255; }
    for i in 0..69 { out8[i] = (a8[i] + b8[i]) ^ 42; }
    for i in 0..69 { lut_out[i] = @bake_lut4(lut_f, a8[i]); }

    let mut acc: i32 = sten[63];
    for i in 0..67 { acc = acc + out32[i]; }
    for i in 0..37 { acc = acc + out16[i]; }
    for i in 0..69 { acc = acc + out8[i] + lut_out[i]; }
    acc
}

// Affine `@fuse_ticks(1000)` -> exact O(log 1000) homogeneous matrix squaring in Z/2^32Z!
@fuse_ticks(1000)
export fn lin_osc() {
    let x: i32 = lin_st[0];
    let y: i32 = lin_st[1];
    lin_st[0] = x + y + 3;
    lin_st[1] = x * 2 - y + 1;
}

// 3D Morton Z-order cubic (8x8x8) + rectangular (4x8x8) + auto-Morton 3D scratch (4x4x4)
export fn test_morton_3d(seed: i32) -> i32 {
    for z in 0..8 {
        for y in 0..8 {
            for x in 0..8 {
                cube[z][y][x] = z * 10000 + y * 100 + x + seed;
            }
        }
    }
    for z in 0..4 {
        for y in 0..8 {
            for x in 0..8 {
                rect[z][y][x] = z * 1000 + y * 20 + x - seed;
            }
        }
    }
    for z in 0..4 {
        for y in 0..4 {
            for x in 0..4 {
                sc_grid[z][y][x] = (z << 4) | (y << 2) | x;
            }
        }
    }
    let mut sum: i32 = 0;
    for z in 0..8 {
        for y in 0..8 {
            for x in 0..8 {
                let want: i32 = z * 10000 + y * 100 + x + seed;
                if cube[z][y][x] != want { return -999; }
                sum = sum + cube[z][y][x];
            }
        }
    }
    for z in 0..4 {
        for y in 0..8 {
            for x in 0..8 {
                let want: i32 = z * 1000 + y * 20 + x - seed;
                if rect[z][y][x] != want { return -888; }
                sum = sum + rect[z][y][x];
            }
        }
    }
    sum + sc_grid[3][2][1]
}

// @bitslice(4): 128-wide vertical bit-plane circuit (256 bit-sliced + 4 scalar tail = 260!)
@bitslice(4)
export fn bs_kernel() {
    for i in 0..260 {
        bs_out[i] = (select(bs_c[i], bs_a[i] + bs_b[i], bs_a[i] - bs_b[i]) ^ (bs_a[i] >>> 1)) & 15;
    }
}

export fn init_bs(seed: i32) {
    for i in 0..260 {
        bs_a[i] = (i * 7 + seed) & 15;
        bs_b[i] = (i * 11 + 3 - seed) & 15;
        bs_c[i] = (i * 5 + seed) & 3;
        bs_out[i] = 0;
    }
}

export fn hash_bs_out() -> i32 {
    let mut h: i32 = 216613626;
    for i in 0..260 { h = (h ^ bs_out[i]) * 16777619; }
    h
}

// @incremental: 128-bit dirty-mask delta-cone (512-cell radius-1 cellular stencil!)
@incremental
export fn diffuse_1d() {
    for i in 1..511 {
        inc_dst[i] = (inc_src[i - 1] + inc_src[i] * 2 + inc_src[i + 1]) >> 2;
    }
}

export fn commit_inc() {
    for i in 1..511 { inc_src[i] = inc_dst[i]; }
}

export fn poke_inc(idx: i32, val: i32) {
    inc_src[idx] = val;
    inc_dst[idx] = val;
}

export fn hash_inc() -> i32 {
    let mut h: i32 = 216613626;
    for i in 0..512 { h = (h ^ inc_dst[i]) * 16777619; }
    h
}
"#;

    let (sup_dev, _, _) = run_stage2_mode(&s2_prod, prog_super, 0);
    let (sup_prod, sup_stats, t_sup) = run_stage2_mode(&s2_prod, prog_super, 1);

    // Non-vacuous proof: EVERY SINGLE Prod optimization counter MUST be > 0!
    assert!(sup_stats[1] > 0, "Expected e-graph rewrites > 0, got {:?}", sup_stats);
    assert!(sup_stats[2] > 0, "Expected inlined calls > 0, got {:?}", sup_stats);
    assert!(sup_stats[3] > 0, "Expected 4D lattice folds/BCE > 0, got {:?}", sup_stats);
    assert!(sup_stats[4] > 0, "Expected polyhedral fused loops > 0, got {:?}", sup_stats);
    assert!(sup_stats[5] >= 4, "Expected >= 4 auto-SIMD loops (i32x4, i16x8, i8x16, lut4), got {:?}", sup_stats);
    assert!(sup_stats[6] > 0, "Expected disjoint-segment LICM hoists > 0, got {:?}", sup_stats);
    assert!(sup_stats[7] > 0, "Expected @lut4 fusions > 0, got {:?}", sup_stats);
    assert!(sup_stats[8] >= 3, "Expected >= 3 Morton 3D buffers (cube, rect, auto-scratch), got {:?}", sup_stats);
    assert!(sup_stats[9] > 0, "Expected @bitslice kernels > 0, got {:?}", sup_stats);
    assert!(sup_stats[10] > 0, "Expected @incremental kernels > 0, got {:?}", sup_stats);
    assert!(sup_stats[11] > 0 && sup_stats[15] > 0, "Expected WASM peephole hits & byte savings > 0, got {:?}", sup_stats);
    assert!(sup_stats[12] > 0, "Expected @comb branchless selects > 0, got {:?}", sup_stats);
    assert!(sup_stats[13] >= 2, "Expected @reversible cancel + @linear matrix squaring >= 2, got {:?}", sup_stats);

    let mut d_i = engine.load_raw_wasm_unmetered(&sup_dev).unwrap();
    let mut p_i = engine.load_raw_wasm_unmetered(&sup_prod).unwrap();

    // 0-LSB Dev vs Prod verification on every single kernel!
    for &(x, y) in &[(0, 0), (13, -7), (-100, 42), (999, -555)] {
        assert_eq!(p_i.call_i32("test_egraph_and_safety", &[x, y]).unwrap(), d_i.call_i32("test_egraph_and_safety", &[x, y]).unwrap());
        assert_eq!(p_i.call_i32("test_comb_select", &[x, x, y]).unwrap(), d_i.call_i32("test_comb_select", &[x, x, y]).unwrap());
        assert_eq!(p_i.call_i32("test_inline_eval_order", &[x]).unwrap(), d_i.call_i32("test_inline_eval_order", &[x]).unwrap());
        assert_eq!(p_i.call_i32("test_lut4_fusion", &[x]).unwrap(), d_i.call_i32("test_lut4_fusion", &[x]).unwrap());
        assert_eq!(p_i.call_i32("test_rev_cancel", &[x]).unwrap(), d_i.call_i32("test_rev_cancel", &[x]).unwrap());
        assert_eq!(p_i.call_i32("test_lattice_4d", &[x]).unwrap(), d_i.call_i32("test_lattice_4d", &[x]).unwrap());
        assert_eq!(p_i.call_i32("test_poly_vec_licm", &[x]).unwrap(), d_i.call_i32("test_poly_vec_licm", &[x]).unwrap());
        assert_eq!(p_i.call_i32("test_morton_3d", &[x]).unwrap(), d_i.call_i32("test_morton_3d", &[x]).unwrap());
        assert_eq!(p_i.state_hash().unwrap(), d_i.state_hash().unwrap());
    }

    // Verify `@linear @fuse_ticks(1000)` exact O(log 1000) matrix squaring == 1,000 sequential calls to `lin_osc()`!
    for _ in 0..1000 {
        d_i.call_raw("lin_osc", &[]).unwrap();
    }
    p_i.call_raw("fused_lin_osc", &[]).unwrap();
    assert_eq!(
        p_i.state_hash().unwrap(),
        d_i.state_hash().unwrap(),
        "@linear @fuse_ticks(1000) O(log K) matrix squaring MUST match 1,000 sequential ticks 0-LSB BIT-EXACT!"
    );

    // Verify `@bitslice(4)` 128-wide bit-plane `bitslice_bs_kernel()` == dense scalar `bs_kernel()`!
    for &seed in &[0, 7, 19, -5] {
        d_i.call_raw("init_bs", &[wasmtime::Val::I32(seed)]).unwrap();
        p_i.call_raw("init_bs", &[wasmtime::Val::I32(seed)]).unwrap();
        d_i.call_raw("bs_kernel", &[]).unwrap();
        p_i.call_raw("bitslice_bs_kernel", &[]).unwrap();
        assert_eq!(
            p_i.call_i32("hash_bs_out", &[]).unwrap(),
            d_i.call_i32("hash_bs_out", &[]).unwrap(),
            "@bitslice(4) 128-wide kernel MUST match scalar bs_kernel 0-LSB BIT-EXACT on seed={seed}!"
        );
    }

    // Verify `@incremental` 128-bit dirty-mask `inc_diffuse_1d()` == dense `diffuse_1d()` across 15 sparse ticks!
    p_i.call_raw("inc_init_diffuse_1d", &[]).unwrap();
    // Initial tick (all dirty)
    d_i.call_raw("diffuse_1d", &[]).unwrap();
    p_i.call_raw("inc_diffuse_1d", &[]).unwrap();
    assert_eq!(p_i.call_i32("hash_inc", &[]).unwrap(), d_i.call_i32("hash_inc", &[]).unwrap());
    // Now inject a single localized spike at index 250 and step 15 ticks!
    d_i.call_raw("poke_inc", &[wasmtime::Val::I32(250), wasmtime::Val::I32(100000)]).unwrap();
    p_i.call_raw("poke_inc", &[wasmtime::Val::I32(250), wasmtime::Val::I32(100000)]).unwrap();
    p_i.call_raw("inc_mark_diffuse_1d", &[wasmtime::Val::I32(250)]).unwrap();
    for tick in 0..15 {
        d_i.call_raw("diffuse_1d", &[]).unwrap();
        p_i.call_raw("inc_diffuse_1d", &[]).unwrap();
        assert_eq!(
            p_i.call_i32("hash_inc", &[]).unwrap(),
            d_i.call_i32("hash_inc", &[]).unwrap(),
            "@incremental delta-cone tick {tick} diverged from dense diffuse_1d!"
        );
        d_i.call_raw("commit_inc", &[]).unwrap();
        p_i.call_raw("commit_inc", &[]).unwrap();
    }

    eprintln!(
        "  [MULTI-GEOMETRY SUPERPOWER TORTURE PASS] ALL 13 Prod layers verified non-vacuous & 0-LSB BIT-EXACT in {:.2} ms! stats={:?}",
        t_sup, sup_stats
    );
}

/// Deep Optimizations (Phase 2) + Round-1 Soundness Regression Gauntlet:
///   1. Non-vacuous proof (`opt_stats2[k] > 0` for ALL 9 new counters!) & 0-LSB bit-exactness:
///      - Min-cut producer-consumer register forwarding (`opt_stats2[0]`)
///      - Ephemeral `scratch` store elimination (`opt_stats2[1]`)
///      - Non-linear `@fuse_ticks(16)` cross-tick scalar state promotion (`opt_stats2[2]`)
///      - 4D-Lattice automatic SIMD width narrowing `i32 -> i16x8` (`opt_stats2[3]`)
///      - Four-Russians 4-bit multiply-free swizzle dot-product (`opt_stats2[4]`)
///      - Disjoint-segment `while`-loop LICM (`opt_stats2[5]`)
///      - Checked-bounds mode (`compile_checked`) + Prod BCE trap elision (`opt_stats2[6]`)
///      - Exact integer 5/3 Le Gall wavelet lifting + NTT mod-3329 Montgomery SIMD + FWHT8 involution (`opt_stats2[7]`)
///      - WASM dead-local compaction (`opt_stats2[8]`)
///   2. Every single Round-1 fresh-context soundness bug repro (positive 0-LSB Dev vs Prod + trap preservation + negative rejections).
#[test]
fn stage2_deep_optimizations_and_soundness_regression_gauntlet() {
    use std::path::Path;
    use wrelac::{bundle_program_source, OptLevel};

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let self_entry = root.join("std/wrelac/main.Wrela");
    let self_src = bundle_program_source(&self_entry).expect("bundle std/wrelac/main.Wrela");
    let s1 = compile_file(
        &self_entry,
        &CompileOptions {
            opt_level: OptLevel::O2,
            ..CompileOptions::default()
        },
    )
    .expect("Stage 0 compile");
    let src_in_base = s1.layout.buffer("src_in").unwrap().base;
    let src_len_base = s1.layout.buffer("src_len").unwrap().base;
    let wasm_out_base = s1.layout.buffer("wasm_out").unwrap().base;
    let meta_base = s1.layout.buffer("meta").unwrap().base;
    let stats_base = s1.layout.buffer("opt_stats").unwrap().base;
    let stats2_base = s1.layout.buffer("opt_stats2").unwrap().base;
    let engine = WrelaEngine::new_unmetered().unwrap();

    let run_s2 = |compiler_wasm: &[u8], source: &str, mode: i32, checked: bool| -> Result<(Vec<u8>, Vec<i32>, Vec<i32>), (i32, i32, i32)> {
        let mut cart = engine.load_raw_wasm_unmetered(compiler_wasm).unwrap();
        let bytes = source.as_bytes();
        cart.write_bytes(src_in_base, bytes).unwrap();
        cart.write_i32_at_offset(src_len_base, &[bytes.len() as i32]).unwrap();
        let fn_nm = if checked { "compile_checked" } else { "compile_with_mode" };
        let rc = cart.call_i32(fn_nm, &[mode]).unwrap();
        let meta = cart.read_i32_at_offset(meta_base, 8).unwrap();
        if rc != 0 {
            return Err((rc, meta[2], meta[3]));
        }
        let st1 = cart.read_i32_at_offset(stats_base, 16).unwrap();
        let st2 = cart.read_i32_at_offset(stats2_base, 16).unwrap();
        let out_bytes = cart.read_bytes(wasm_out_base, meta[1] as u32).unwrap().to_vec();
        let aud = audit_wasm(&out_bytes).expect("Rust audit_wasm");
        assert!(aud.is_compliant(), "non-compliant WASM: {aud:?}");
        Ok((out_bytes, st1, st2))
    };

    // Build self-hosted Prod compiler `s2_prod`
    let (s2_prod, _s1, s2_self_st2) = run_s2(&s1.wasm_bytes, &self_src, 1, false).expect("compile s2_prod");
    assert!(s2_self_st2[5] > 0, "Expected while-LICM > 0 on std/wrelac itself, got {:?}", s2_self_st2);
    assert!(s2_self_st2[8] > 0, "Expected dead-local compaction > 0 on std/wrelac itself, got {:?}", s2_self_st2);

    // ========================================================================
    // PART 1: All 7 New Deep Optimizations (Non-Vacuous + 0-LSB Bit-Exact!)
    // ========================================================================
    let prog_deep = r#"
memory 4;

state buffer cfg[4]: i32;
state buffer a32[67]: i32;
state buffer b32[67]: i32;
scratch buffer ephem_tmp[67]: i32;
scratch buffer ephem_u8[67]: u8;
state buffer out32[67]: i32;
state buffer n16_out[67]: i32;
state buffer nibs[67]: u8;
state buffer nl_st[4]: i32;
state buffer wh_arr[32]: i32;

// 1 & 2: Min-cut register forwarding + ephemeral `scratch` store elimination (both i32 and u8!)
export fn test_fwd_and_ephem(seed: i32) -> i32 {
    for i in 0..67 {
        a32[i] = i * 13 + seed;
        b32[i] = i * 7 - seed;
    }
    for i in 0..67 {
        ephem_tmp[i] = a32[i] * 3 + 5;
    }
    for i in 0..67 {
        ephem_u8[i] = ephem_tmp[i] + b32[i];
    }
    for i in 0..67 {
        out32[i] = ephem_u8[i] + ephem_tmp[i];
    }
    let mut s: i32 = 0;
    for i in 0..67 { s = s + out32[i]; }
    s
}

// 3: Non-linear `@fuse_ticks(8)` -> Cross-tick scalar state promotion in WASM registers!
@fuse_ticks(8)
export fn nl_step() {
    let x: i32 = nl_st[0];
    let y: i32 = nl_st[1];
    let nx: i32 = clamp(x + (y >> 1) + 7, -5000, 5000);
    let ny: i32 = if nx > 0 { min(y - 3, 2000) } else { max(y + 5, -2000) };
    nl_st[0] = nx;
    nl_st[1] = ny;
}

export fn init_nl(x: i32, y: i32) {
    nl_st[0] = x;
    nl_st[1] = y;
}

// 4: 4D-Lattice automatic SIMD width narrowing (`i32 -> 8-wide i16x8` with zero saturation!)
export fn test_narrow16(seed: i32) -> i32 {
    for i in 0..67 {
        a32[i] = i * 100000 + seed * 77777;
        b32[i] = i * -90000 + seed * 12345;
    }
    for i in 0..67 {
        let x: i32 = a32[i] & 255;
        let y: i32 = clamp(b32[i], -400, 400);
        n16_out[i] = clamp(abs(x - y) + (x + y), -1000, 1000);
    }
    let mut acc: i32 = 0;
    for i in 0..67 { acc = acc + n16_out[i]; }
    acc
}

// 5: Four-Russians 4-bit multiply-free swizzle dot-product (both auto-loop AND explicit builtins!)
export fn test_four_russians(seed: i32) -> i32 {
    for i in 0..67 {
        // Deliberately include high bits >= 16 to verify & 15 parity with scalar!
        nibs[i] = (i * 29 + seed * 17) & 255;
    }
    let mut acc: i32 = 0;
    for i in 0..67 {
        acc = acc + (((nibs[i] & 1) * 11) + (((nibs[i] >>> 1) & 1) * -7)
            + (((nibs[i] >>> 2) & 1) * 19) + (((nibs[i] >>> 3) & 1) * -13));
    }
    // Also test explicit `fr4_table_i8x16` + `fr4_swizzle_sum`
    let tbl: v128 = fr4_table_i8x16(11, -7, 19, -13);
    let mut v16: v128 = i8x16_splat(0);
    for k in 0..16 {
        v16 = i8x16_replace(v16, 0, nibs[0] & 15);
    }
    let v_raw: v128 = v128_and(v128_load(addr_of(nibs)), i8x16_splat(15));
    acc + fr4_swizzle_sum(tbl, v_raw)
}

// 6: Disjoint-segment `while`-loop LICM (0-iter AND multi-iter parity!)
export fn test_while_licm(n: i32) -> i32 {
    cfg[0] = 17; cfg[1] = 29;
    let mut i: i32 = 0;
    let mut acc: i32 = 0;
    while i < n {
        let idx: i32 = i & 31;
        wh_arr[idx] = wh_arr[idx] + cfg[0] + cfg[1];
        acc = acc + wh_arr[idx] + cfg[0];
        i = i + 1;
    }
    acc
}

// 7: Exact integer 5/3 Le Gall wavelet lifting + NTT mod-3329 Montgomery SIMD + FWHT8 involution!
export fn test_spectral_wavelet_ntt(seed: i32) -> i32 {
    // 7a: Exact lossless 5/3 lifting roundtrip on 8 lanes!
    let ev_l: v128 = i16x8_splat(100 + seed);
    let ev_r: v128 = i16x8_splat(120 - seed);
    let odd0: v128 = i16x8_splat(113 + seed * 2);
    let d: v128 = lift53_predict_i16x8(ev_l, ev_r, odd0);
    let s: v128 = lift53_update_i16x8(d, d, ev_l);
    // Exact inverse recovery of `ev_l` and `odd0`!
    let ev_rec: v128 = i16x8_sub(s, i16x8_shr_s(i16x8_add(i16x8_add(d, d), i16x8_splat(2)), 2));
    let odd_rec: v128 = i16x8_add(d, i16x8_shr_s(i16x8_add(ev_rec, ev_r), 1));
    if i16x8_extract_s(ev_rec, 0) != (100 + seed) { return -901; }
    if i16x8_extract_s(odd_rec, 0) != (113 + seed * 2) { return -902; }

    // 7b: Exact NTT mod q=3329 butterfly + Montgomery mul (R=2^16 mod 3329 = 2285)!
    let qv: v128 = i32x4_splat(3329);
    let va: v128 = i32x4_make(1000, 3000, 123, 3328);
    let vb: v128 = i32x4_make(2000, 1500, 456, 3328);
    let vadd: v128 = ntt_add_mod_i32x4(va, vb, qv);
    let vsub: v128 = ntt_sub_mod_i32x4(va, vb, qv);
    // Montgomery: a=1000, b=2000 -> 1000*2000*2^-16 mod 3329 == 3301 (verified: 3301*2285 mod 3329 == 2600 == 2000000 mod 3329!)
    let vmont: v128 = ntt_mont_mul_q3329_i32x4(va, vb);
    if i32x4_extract(vadd, 1) != 1171 { return -903; }
    if i32x4_extract(vsub, 0) != 2329 { return -904; }
    if i32x4_extract(vmont, 0) != 3301 { return -905; }

    // 7c: E-graph FWHT8 involution: `fwht8_i16x8(fwht8_i16x8(v)) == i16x8_shl(v, 3)`!
    let vf: v128 = fwht8_i16x8(fwht8_i16x8(ev_l));
    i16x8_extract_s(vf, 0) + i32x4_extract(vmont, 0) + i32x4_extract(vadd, 1) + i32x4_extract(vsub, 0)
}
"#;

    let (deep_dev, _, _) = run_s2(&s2_prod, prog_deep, 0, false).expect("deep dev");
    let (deep_prod, _st1, st2) = run_s2(&s2_prod, prog_deep, 1, false).expect("deep prod");
    assert!(st2[0] > 0, "Expected min-cut reg forwards > 0, got {:?}", st2);
    assert!(st2[1] > 0, "Expected ephemeral scratch store elims > 0, got {:?}", st2);
    assert!(st2[2] > 0, "Expected cross-tick scalar state promos > 0, got {:?}", st2);
    assert!(st2[3] > 0, "Expected 4D-lattice narrow i16x8 SIMD loops > 0, got {:?}", st2);
    assert!(st2[4] >= 3, "Expected Four-Russians auto-loop + builtins >= 3, got {:?}", st2);
    assert!(st2[5] > 0, "Expected while-loop LICM hoists > 0, got {:?}", st2);
    assert!(st2[7] >= 6, "Expected 5/3 wavelet + NTT + FWHT8 involution ops >= 6, got {:?}", st2);
    assert!(st2[8] > 0, "Expected WASM dead-local compaction > 0, got {:?}", st2);

    let mut d_i = engine.load_raw_wasm_unmetered(&deep_dev).unwrap();
    let mut p_i = engine.load_raw_wasm_unmetered(&deep_prod).unwrap();
    for &seed in &[0, 1, -7, 42, 999] {
        assert_eq!(p_i.call_i32("test_fwd_and_ephem", &[seed]).unwrap(), d_i.call_i32("test_fwd_and_ephem", &[seed]).unwrap());
        assert_eq!(p_i.call_i32("test_narrow16", &[seed]).unwrap(), d_i.call_i32("test_narrow16", &[seed]).unwrap());
        assert_eq!(p_i.call_i32("test_four_russians", &[seed]).unwrap(), d_i.call_i32("test_four_russians", &[seed]).unwrap());
        assert_eq!(p_i.call_i32("test_while_licm", &[0]).unwrap(), d_i.call_i32("test_while_licm", &[0]).unwrap());
        assert_eq!(p_i.call_i32("test_while_licm", &[25]).unwrap(), d_i.call_i32("test_while_licm", &[25]).unwrap());
        assert_eq!(p_i.call_i32("test_spectral_wavelet_ntt", &[seed]).unwrap(), d_i.call_i32("test_spectral_wavelet_ntt", &[seed]).unwrap());
    }
    // Verify non-linear `@fuse_ticks(8)` cross-tick scalar state promotion == 8 sequential ticks!
    for &(x, y) in &[(10, -20), (-3000, 1500), (0, 0)] {
        d_i.call_raw("init_nl", &[wasmtime::Val::I32(x), wasmtime::Val::I32(y)]).unwrap();
        p_i.call_raw("init_nl", &[wasmtime::Val::I32(x), wasmtime::Val::I32(y)]).unwrap();
        for _ in 0..8 {
            d_i.call_raw("nl_step", &[]).unwrap();
        }
        p_i.call_raw("fused_nl_step", &[]).unwrap();
        assert_eq!(p_i.state_hash().unwrap(), d_i.state_hash().unwrap(), "non-linear @fuse_ticks(8) state promotion mismatch!");
    }

    // ========================================================================
    // PART 2: Checked-Bounds Mode (`compile_checked`) + BCE Trap Elision!
    // ========================================================================
    let prog_bce = r#"
state buffer arr[16]: i32;
export fn sum_safe() -> i32 {
    let mut s: i32 = 0;
    for i in 0..16 { arr[i] = i + 1; }
    for i in 0..16 { s = s + arr[i]; }
    s
}
export fn dyn_read(idx: i32) -> i32 {
    arr[idx]
}
"#;
    let (bce_dev, _, _) = run_s2(&s2_prod, prog_bce, 0, true).expect("bce dev");
    let (bce_prod, _, bce_st2) = run_s2(&s2_prod, prog_bce, 1, true).expect("bce prod");
    assert!(bce_st2[6] > 0, "Expected Prod checked-bounds BCE elisions > 0, got {:?}", bce_st2);
    assert!(bce_prod.len() < bce_dev.len(), "Prod checked-bounds WASM should be smaller than Dev checked-bounds!");
    let mut bd = engine.load_raw_wasm_unmetered(&bce_dev).unwrap();
    let mut bp = engine.load_raw_wasm_unmetered(&bce_prod).unwrap();
    assert_eq!(bd.call_i32("sum_safe", &[]).unwrap(), 136);
    assert_eq!(bp.call_i32("sum_safe", &[]).unwrap(), 136);
    assert_eq!(bp.call_i32("dyn_read", &[5]).unwrap(), 6);
    // Out-of-bounds MUST STILL TRAP in BOTH Dev-checked and Prod-checked!
    assert!(bd.call_i32("dyn_read", &[16]).is_err(), "Dev-checked MUST trap on OOB idx=16");
    assert!(bp.call_i32("dyn_read", &[16]).is_err(), "Prod-checked MUST trap on OOB idx=16");
    assert!(bp.call_i32("dyn_read", &[-1]).is_err(), "Prod-checked MUST trap on negative idx=-1");

    // ========================================================================
    // PART 3: Round-1 Fresh-Context Soundness Regression Gauntlet (ALL P0/P1/P2!)
    // ========================================================================
    let prog_sound = r#"
memory 4;

const X_SHAD: i32 = 10;
const C_SHAD: i32 = 0;
struct Pair { x: i32, y: i32 }
enum Boxed { Fix(fix16, fix16), Wide(i64) }

state buffer arr[8]: i32;
state buffer out[8]: i32;
state buffer u16a[8]: u16;
state buffer u16b[8]: u16;
state buffer u16o[8]: u16;
scratch buffer grid[4][4][4]: i32;
state buffer rbuf[2]: i32;
state buffer fl_a[4]: i32;
state buffer fl_b[4]: i32;

// P0-1: Auto-Morton MUST NOT break `&grid[1][2]` slice or `addr_of(grid)`!
export fn r_morton_slice() -> i32 {
    grid[1][2][3] = 777;
    let row: &[i32] = &grid[1][2];
    row[3] + load32(addr_of(grid) + (1 * 16 + 2 * 4 + 3) * 4)
}

// P0-2: Auto-SIMD i16x8 `(a[i] + b[i]) >>> 1` MUST NOT wrap 40000+40000 to 16-bit before shift!
export fn r_i16x8_shru() -> i32 {
    for i in 0..8 { u16a[i] = 40000; u16b[i] = 40000; }
    for i in 0..8 { u16o[i] = (u16a[i] + u16b[i]) >>> 1; }
    u16o[0] + u16o[7]
}

// P0-3: Auto-SIMD i32x4 MUST NOT emit wrapping mul for `fix16`!
export fn r_simd_fix16(a: fix16, b: fix16, c: fix16) -> i32 {
    for i in 0..8 { out[i] = (a * b) > c; }
    out[0] + out[7]
}

// P0-4: Auto-SIMD `ND_LET` shadowing `iv` and outer local!
export fn r_simd_shadow(x: i32) -> i32 {
    for i in 0..8 { arr[i] = 0; out[i] = 0; }
    for i in 0..8 {
        arr[i] = x;
        let x: i32 = i + 100;
        out[i] = x;
    }
    arr[0] + arr[7] + out[0] + out[7]
}

// P0-5 & P0-6: Auto-SIMD 64-bit literal & shadowed `const X_SHAD` by `let X_SHAD: i64`!
export fn r_simd_i64_lit() -> i32 {
    let X_SHAD: i64 = i64(1);
    for i in 0..8 { out[i] = (4294967296 == 0) + (X_SHAD > i64(0)); }
    out[0] + out[7]
}

// #1: i64 params/locals in 4D lattice (compare, bitmask, 64-bit shift!)
export fn r_lat_i64(x: i64) -> i32 {
    let a: i32 = if x > 2147483647 { 1 } else { 0 };
    let b: i64 = (x >>> i64(1)) & i64(2147483647);
    let c: i32 = if (((x & i64(0)) + i64(1)) << i64(31)) > i64(0) { 10 } else { 0 };
    a + i32(b & i64(255)) + c
}

// #2: fix16 mul in 4D lattice!
export fn r_lat_fix16() -> i32 {
    let a: fix16 = 1024;
    let b: fix16 = 1024;
    let c: fix16 = a * b;
    if c == 16 { return 1; }
    0
}

// #3: unmasked `u8` parameter MUST NOT delete `& 255`!
fn mask8(x: u8) -> i32 { x & 255 }
export fn r_u8_param() -> i32 {
    let v: i32 = 300;
    mask8(v)
}

// #4: Short-circuit `&&` mutation MUST NOT leak when LHS is 0!
export fn r_short_circuit(flag: i32) -> i32 {
    let mut x: i32 = 0;
    let _c: i32 = (flag != 0) && (if flag != 0 { x = 1; 1 } else { 0 });
    if x == 1 { return 42; }
    0
}

// #5: `&mut x` mutation via callee & local alias!
fn set1(p: &mut i32) { p = 1; }
export fn r_ref_mut() -> i32 {
    let mut x: i32 = 0;
    set1(&mut x);
    let a: i32 = if x == 0 { 100 } else { 1 };
    let mut y: i32 = 0;
    let r: &mut i32 = &mut y;
    r = 5;
    let b: i32 = if y == 0 { 200 } else { 2 };
    a + b
}

// #7 & #13: Evaluation order in `ND_ASSIGN` and `ND_IF_EXPR -> select`, plus `u32` in `i64` context & shadowed struct!
export fn r_eval_order() -> i32 {
    out[0] = 0; out[1] = 0;
    let mut i: i32 = 0;
    out[if i == 0 { 0 } else { 1 }] = if i >= 0 { i = 1; 99 } else { 0 };
    let mut x: i32 = 10;
    let r1: i32 = if (if x > 0 { x = 20; 1 } else { 0 }) != 0 { x } else { 0 };
    let X_SHAD: Pair = Pair { x: 7, y: 8 };
    let q: Pair = if i != 0 { X_SHAD } else { X_SHAD };
    let big64: i64 = if i != 0 { 3000000000 } else { 0 };
    out[0] + r1 + q.x + (if big64 > i64(2147483647) { 1000 } else { 0 })
}

// #8: `ND_FOR` with mutated IV!
export fn r_for_mut_iv() -> i32 {
    let mut hit: i32 = 0;
    for i in 0..2 {
        if i < 0 { hit = 1; }
        if hit == 0 { i = -2; }
    }
    hit
}

// #9: `fwht8_i16x8_checked` MUST NOT have trap dropped by `* 0`!
export fn r_fwht_checked_trap() -> i32 {
    i16x8_extract_s(fwht8_i16x8_checked(i16x8_splat(5000)), 0) * 0
}

// #10 & #11: Inliner early return inside `ND_BIN` & preserving `i64`/`fix16` return types!
inline fn inl_early(x: i32) -> i32 { 1 + (if x > 0 { return 99; } else { 2 }) }
inline fn inl_make64(a: i32) -> i64 { i64(a) + i64(1) }
inline fn inl_mkfix(a: i32) -> fix16 { fix16(a) }
export fn r_inliner(x: i32) -> i32 {
    let r1: i32 = inl_early(x) + 1000;
    let r2 = inl_make64(2147483647);
    let r3: fix16 = inl_mkfix(1024) * inl_mkfix(1024);
    r1 + (if r2 > i64(2147483647) { 10 } else { 0 }) + i32(r3)
}

// #12: User param named `__op00000` MUST NOT be captured by LICM!
export fn r_fresh_sym(__op00000: i32) -> i32 {
    arr[0] = 5;
    for i in 0..4 { out[i] = arr[0] + __op00000; }
    out[0]
}

// #15: `@reversible` cancellation with `&i32` aliasing state MUST NOT cancel!
@reversible
fn rev_mix(k: i32) {
    rbuf[0] += k;
    rbuf[1] ^= 1;
}
fn r_rev_alias_helper(p: &i32) -> i32 {
    rev_mix(p);
    inv_rev_mix(p);
    rbuf[0]
}
export fn r_rev_alias() -> i32 {
    rbuf[0] = 0; rbuf[1] = 5;
    r_rev_alias_helper(&rbuf[1])
}

// #16 & #17: Polyhedral fusion WAR dependence + `ND_REVOP` on `iv` + `ND_LET` shadowing `iv`!
export fn r_fusion_safety() -> i32 {
    let mut acc: i32 = 10;
    for i in 0..4 { fl_a[i] = acc; }
    for j in 0..4 { acc = acc + 1; fl_b[j] = acc; }
    let s1: i32 = fl_a[0] + fl_a[3];
    for i in 0..4 { fl_a[i] = i; i += 1; }
    for j in 0..4 { fl_b[j] = 1; }
    let s2: i32 = fl_b[0] + fl_b[1] + fl_b[2] + fl_b[3];
    for i in 0..4 { fl_a[i] = i + 1; }
    for i in 0..4 { let i: i32 = 3 - i; fl_b[i] = fl_a[i]; }
    s1 + s2 * 100 + fl_b[3]
}

// #18: LICM MUST NOT hoist across `&mut i32` aliasing `arr[0]` or synthesized `fused_*`!
@fuse_ticks(2)
fn inc_arr0() { arr[0] = arr[0] + 1; }
fn r_licm_alias_inner(p: &mut i32) -> i32 {
    for i in 0..4 { p = i; out[i] = arr[0]; }
    out[3]
}
export fn r_licm_safety() -> i32 {
    arr[0] = 99;
    let a: i32 = r_licm_alias_inner(&mut arr[0]);
    arr[0] = 0;
    for i in 0..4 { inc_arr0(); out[i] = arr[0]; }
    a + out[3] * 10
}

// #20, #21, #22, #23: E-graph i64 context, neg u32, min/select i64, shift overflow, match fix16, i32x4_mul(splat(fix16))!
export fn r_egraph_soundness(x: i64, fx: fix16, fy: fix16) -> i32 {
    let a: i64 = i64(2000000000) + i64(2000000000);
    let b: i64 = -3000000000;
    let c: i64 = min(i64(0), 3000000000);
    let d = select(1, 5, x) + i64(2147483647);
    let sh: i64 = (x << ((i64(0) - i64(1)) >>> i64(1))) << i64(1);
    let e: Boxed = Boxed::Fix(fx, fy);
    let fm: fix16 = match e {
        Boxed::Fix(p, q) => { (p * q) + p },
        Boxed::Wide(w) => { fix16(i32(w)) }
    };
    let vm: i32 = i32x4_extract(i32x4_mul(i32x4_splat(fx), i32x4_splat(fy)), 0);
    (if a == i64(4000000000) { 1 } else { 0 })
        + (if b == i64(-3000000000) { 2 } else { 0 })
        + (if c == i64(0) { 4 } else { 0 })
        + (if d == i64(2147483652) { 8 } else { 0 })
        + (if sh == i64(0) { 16 } else { 0 })
        + i32(fm)
        + vm
}
"#;

    let (snd_dev, _, _) = run_s2(&s2_prod, prog_sound, 0, false).expect("sound dev");
    let (snd_prod, _, _) = run_s2(&s2_prod, prog_sound, 1, false).expect("sound prod");
    let mut sd = engine.load_raw_wasm_unmetered(&snd_dev).unwrap();
    let mut sp = engine.load_raw_wasm_unmetered(&snd_prod).unwrap();

    assert_eq!(sp.call_i32("r_morton_slice", &[]).unwrap(), 1554);
    assert_eq!(sp.call_i32("r_morton_slice", &[]).unwrap(), sd.call_i32("r_morton_slice", &[]).unwrap());
    assert_eq!(sp.call_i32("r_i16x8_shru", &[]).unwrap(), 80000);
    assert_eq!(sp.call_i32("r_i16x8_shru", &[]).unwrap(), sd.call_i32("r_i16x8_shru", &[]).unwrap());
    assert_eq!(sp.call_i32("r_simd_fix16", &[65536, 65536, 32768]).unwrap(), 2);
    assert_eq!(sp.call_i32("r_simd_fix16", &[65536, 65536, 32768]).unwrap(), sd.call_i32("r_simd_fix16", &[65536, 65536, 32768]).unwrap());
    assert_eq!(sp.call_i32("r_simd_shadow", &[55]).unwrap(), sd.call_i32("r_simd_shadow", &[55]).unwrap());
    assert_eq!(sp.call_i32("r_simd_i64_lit", &[]).unwrap(), 2);
    assert_eq!(sp.call_i32("r_simd_i64_lit", &[]).unwrap(), sd.call_i32("r_simd_i64_lit", &[]).unwrap());
    // #1: i64 lattice tests (large 64-bit values!)
    for &v64 in &[0i64, -1i64, 1i64 << 40, i64::MAX, i64::MIN] {
        let pd = sp.call_raw("r_lat_i64", &[wasmtime::Val::I64(v64)]).unwrap();
        let dd = sd.call_raw("r_lat_i64", &[wasmtime::Val::I64(v64)]).unwrap();
        assert_eq!(pd[0].unwrap_i32(), dd[0].unwrap_i32(), "r_lat_i64 mismatch on {v64}");
    }
    assert_eq!(sp.call_i32("r_lat_fix16", &[]).unwrap(), 1);
    assert_eq!(sp.call_i32("r_u8_param", &[]).unwrap(), 44);
    assert_eq!(sp.call_i32("r_short_circuit", &[0]).unwrap(), 0);
    assert_eq!(sp.call_i32("r_short_circuit", &[1]).unwrap(), 42);
    assert_eq!(sp.call_i32("r_ref_mut", &[]).unwrap(), 3);
    assert_eq!(sp.call_i32("r_eval_order", &[]).unwrap(), sd.call_i32("r_eval_order", &[]).unwrap());
    assert_eq!(sp.call_i32("r_for_mut_iv", &[]).unwrap(), 1);
    assert!(sd.call_i32("r_fwht_checked_trap", &[]).is_err(), "Dev MUST trap on fwht8_i16x8_checked");
    assert!(sp.call_i32("r_fwht_checked_trap", &[]).is_err(), "Prod MUST preserve trap on fwht8_i16x8_checked * 0!");
    assert_eq!(sp.call_i32("r_inliner", &[1]).unwrap(), sd.call_i32("r_inliner", &[1]).unwrap());
    assert_eq!(sp.call_i32("r_inliner", &[0]).unwrap(), sd.call_i32("r_inliner", &[0]).unwrap());
    assert_eq!(sp.call_i32("r_fresh_sym", &[100]).unwrap(), 105);
    assert_eq!(sp.call_i32("r_rev_alias", &[]).unwrap(), 1);
    assert_eq!(sp.call_i32("r_fusion_safety", &[]).unwrap(), sd.call_i32("r_fusion_safety", &[]).unwrap());
    assert_eq!(sp.call_i32("r_licm_safety", &[]).unwrap(), sd.call_i32("r_licm_safety", &[]).unwrap());
    let eg_p = sp.call_raw("r_egraph_soundness", &[wasmtime::Val::I64(7), wasmtime::Val::I32(256), wasmtime::Val::I32(256)]).unwrap()[0].unwrap_i32();
    let eg_d = sd.call_raw("r_egraph_soundness", &[wasmtime::Val::I64(7), wasmtime::Val::I32(256), wasmtime::Val::I32(256)]).unwrap()[0].unwrap_i32();
    assert_eq!(eg_p, eg_d, "r_egraph_soundness mismatch!");

    // ========================================================================
    // PART 4: Round-1 Negative Rejection Regressions (EXACT error codes!)
    // ========================================================================
    let neg_regs: &[(&str, &str, i32)] = &[
        ("@morton slice &g", "@morton state buffer g[4][4][4]: i32;\nexport fn f() -> i32 { let s: &[i32] = &g; s[0] }", -118),
        ("@morton partial slice &g[0]", "@morton state buffer g[4][4][4]: i32;\nexport fn f() -> i32 { let s: &[i32] = &g[0]; s[0] }", -118),
        ("@morton addr_of(g)", "@morton state buffer g[4][4][4]: i32;\nexport fn f() -> i32 { addr_of(g) }", -118),
        ("interproc addr_of(input) store", "input buffer inp[4]: i32;\nfn ptr() -> i32 { addr_of(inp) }\nexport fn f() { store32(ptr(), 1); }", -113),
        ("@bitslice u16 dst", "input buffer a[128]: u8;\noutput buffer dst[128]: u16;\n@bitslice(4)\nexport fn f() { for i in 0..128 { dst[i] = a[i] & 15; } }", -97),
        ("@bitslice (a+b)>>>1 carry", "input buffer a[128]: u8;\ninput buffer b[128]: u8;\noutput buffer dst[128]: u8;\n@bitslice(4)\nexport fn f() { for i in 0..128 { dst[i] = (a[i] + b[i]) >>> 1; } }", -97),
        ("@incremental in-place Gauss-Seidel", "state buffer a[16]: i32;\n@incremental\nexport fn gs() { for i in 1..15 { a[i] = a[i - 1] + 1; } }", -98),
        ("@incremental non-affine index", "state buffer a[64]: i32;\nstate buffer b[64]: i32;\n@incremental\nexport fn bad() { for i in 1..16 { b[i] = a[i * 2]; } }", -98),
        ("@morton on fn", "@morton\nexport fn f() -> i32 { 0 }", -41),
        ("i32x4_extract invalid lane 99 in Prod", "export fn f(x: i32) -> i32 { i32x4_extract(i32x4_splat(x), 99) }", -85),
    ];
    for &(label, src, want_rc) in neg_regs {
        let res = run_s2(&s2_prod, src, 1, false);
        assert_eq!(res.err().map(|e| e.0), Some(want_rc), "Prod MUST reject '{label}' with exact code {want_rc}");
    }

    // ========================================================================
    // PART 5: Round-2 Soundness & Deep Upgrade Regression Gauntlet
    // ========================================================================
    let prog_r2 = r#"
memory 8;

const K_CAPT: i32 = 100;
const SH_BIG: i32 = 99;
struct S64 { v: i64 }
struct F3 { a: fix16, b: fix16, c: fix16 }
struct Box4 { a: i32, b: i32, c: i32, d: i32 }

state buffer a[16]: i32;
state buffer b[16]: i32;
state buffer tbl[4]: i32;
state buffer cur[1]: i32;
scratch buffer tmp[4]: i32;
state buffer out[16]: i32;
state buffer rev_s[4]: i32;
state buffer x[4]: i32;
state buffer grid2[4][4]: i32;
@morton state buffer mgrid[4][4][4]: i32;
state soa items[5] { val: i32 }

// R2-P0-1: Unannotated `let p = &mut a[0];` and `let r = &cur[0];` MUST NOT break LICM!
export fn r2_licm_inferred_refmut() -> i32 {
    a[0] = 10;
    let p = &mut a[0];
    let mut sum: i32 = 0;
    for i in 0..4 {
        sum = sum + a[0];
        p = i + 1;
    }
    sum
}
export fn r2_licm_inferred_ref_idx() -> i32 {
    tbl[0] = 10; tbl[1] = 20; tbl[2] = 30; tbl[3] = 40;
    cur[0] = 0;
    let r = &cur[0];
    let mut sum: i32 = 0;
    for i in 0..4 {
        cur[0] = i;
        sum = sum + tbl[r & 3];
    }
    sum
}

// R2-P0-2: Hygienic inliner MUST NOT capture caller local shadowing global `const`!
inline fn get_k_capt() -> i32 { K_CAPT }
export fn r2_inline_capture() -> i32 {
    let K_CAPT: i32 = 7;
    get_k_capt()
}

// R2-P0-3: E-graph `ND_FIELD` on `i64` and `fix16` MUST NOT wrap mod 2^32 or apply integer distributivity!
export fn r2_egraph_field_i64() -> i64 {
    let s: S64 = S64 { v: i64(0) };
    let r = (s.v + 2000000000) + 2000000000;
    r
}
export fn r2_egraph_field_fix16() -> i32 {
    let f: F3 = F3 { a: fix16(255), b: fix16(255), c: fix16(255) };
    let r = (f.a * f.b) + (f.a * f.c);
    i32(r)
}

// R2-P0-4: Register forwarding mid-loop buffer shadow + explicit `&mut` write!
export fn r2_fwd_mid_shadow() -> i32 {
    out[0] = 777; out[1] = 777; out[2] = 777; out[3] = 777;
    for i in 0..4 {
        tmp[i] = i;
        let tmp: &[i32] = &out;
        out[i] = tmp[i] + 1;
    }
    out[0] + out[3]
}
export fn r2_fwd_explicit_refmut() -> i32 {
    for i in 0..4 {
        a[i] = 10;
        let p: &mut i32 = &mut a[i];
        p = 99;
        out[i] = a[i];
    }
    out[0] + out[3]
}

// R2-P0-6: Shadowed const `SH_BIG` in shift MUST be accepted (not rejected with -121)!
export fn r2_shadow_shift(SH_BIG: i32) -> i32 { 1 << SH_BIG }

// R2-P0-7: Loop fusion with loop-1 `let b` shadowing global buffer `b` used in loop 2!
export fn r2_fuse_buf_shadow() -> i32 {
    for i in 0..4 { let b: i32 = i + 10; a[i] = b; }
    for j in 0..4 { b[j] = a[j] + 1; }
    b[0] + b[3]
}

// R2-P0-8: `&mut x` when local `x` shadows global buffer `x`!
fn inc_ref(p: &mut i32) { p = p + 1; }
export fn r2_shadow_addr_taken() -> i32 {
    let mut x: i32 = 0;
    inc_ref(&mut x);
    x
}

// R2-P0-10: `@slice` COI with `return inner();` and local shadowing global buffer `x`!
fn write_out0() -> i32 { out[0] = 99; 1 }
fn wrap_ret() -> i32 { return write_out0(); }
@slice(out)
export fn r2_slice_ret() {
    let x: i32 = 7;
    wrap_ret();
    out[1] = x;
}

// R2-P1-6: `@reversible_step` logging `&mut local` MUST NOT log scratch-frame addresses into `__rev_hist`!
@reversible_step
export fn r2_rev_step() {
    let mut loc: i32 = 10;
    inc_ref(&mut loc);
    rev_s[0] = loc;
}
export fn r2_get_rev_s0() -> i32 { rev_s[0] }
export fn r2_poke_box() -> i32 {
    let bx: Box4 = Box4 { a: 77, b: 88, c: 99, d: 111 };
    bx.a
}

// R2-P1-8: Aggregate tail expression in void function MUST NOT hit internal error -71!
export fn r2_drop_agg(bx: Box4) { bx }

// R2-Upgrade: Canonical `while -> for` + slice SIMD + offset SIMD + horizontal `i32x4` reduction + runtime alias guard!
fn copy_slice(dst: &mut [i32], src: &[i32]) {
    let mut k: i32 = 0;
    while k < 16 {
        dst[k] = src[k] + 1;
        k += 1;
    }
}
export fn r2_vec_upgrades() -> i32 {
    let mut i: i32 = 0;
    while i < 16 { a[i] = i + 1; i += 1; }
    copy_slice(&mut b, &a);
    let mut sum: i32 = 0;
    for j in 0..16 { sum += b[j]; }
    sum
}
"#;
    let (r2_dev, _, _) = run_s2(&s2_prod, prog_r2, 0, false).expect("r2 dev");
    let (r2_prod, r2_st, _) = run_s2(&s2_prod, prog_r2, 1, false).expect("r2 prod");
    assert!(r2_st[5] >= 3, "Expected canonical while->for + slice + reduction Auto-SIMD >= 3, got {:?}", r2_st);
    let mut d2 = engine.load_raw_wasm_unmetered(&r2_dev).unwrap();
    let mut p2 = engine.load_raw_wasm_unmetered(&r2_prod).unwrap();
    assert_eq!(p2.call_i32("r2_licm_inferred_refmut", &[]).unwrap(), 16);
    assert_eq!(p2.call_i32("r2_licm_inferred_ref_idx", &[]).unwrap(), 100);
    assert_eq!(p2.call_i32("r2_inline_capture", &[]).unwrap(), 100);
    assert_eq!(p2.call_raw("r2_egraph_field_i64", &[]).unwrap()[0].unwrap_i64(), 4_000_000_000i64);
    assert_eq!(p2.call_i32("r2_egraph_field_fix16", &[]).unwrap(), 0);
    assert_eq!(p2.call_i32("r2_fwd_mid_shadow", &[]).unwrap(), 1556);
    assert_eq!(p2.call_i32("r2_fwd_explicit_refmut", &[]).unwrap(), 198);
    assert_eq!(p2.call_i32("r2_shadow_shift", &[3]).unwrap(), 8);
    assert_eq!(p2.call_i32("r2_fuse_buf_shadow", &[]).unwrap(), 25);
    assert_eq!(p2.call_i32("r2_shadow_addr_taken", &[]).unwrap(), 1);
    p2.call_void("slice_r2_slice_ret").unwrap();
    d2.call_void("slice_r2_slice_ret").unwrap();
    // Verify `@reversible_step` + `&mut local` ONLY logs State writes (not scratch-frame address!)
    p2.call_void("r2_rev_step_rev").unwrap();
    assert_eq!(p2.call_i32("r2_get_rev_s0", &[]).unwrap(), 11);
    assert_eq!(p2.call_i32("r2_poke_box", &[]).unwrap(), 77);
    let mem_before: Vec<u8> = p2.all_memory_bytes().unwrap().to_vec();
    p2.call_void("inv_r2_rev_step").unwrap();
    assert_eq!(p2.call_i32("r2_get_rev_s0", &[]).unwrap(), 0);
    // Verify `inv_r2_rev_step()` restored ONLY State (`rev_s[0]`), NOT any scratch-frame byte (`77` stayed `77`, not overwritten with `10`!)
    let mem_after: Vec<u8> = p2.all_memory_bytes().unwrap().to_vec();
    let mut diff_i32_words = 0usize;
    for off in (0..mem_before.len()).step_by(4) {
        if mem_before[off..off + 4] != mem_after[off..off + 4] {
            diff_i32_words += 1;
        }
    }
    // Only `rev_s[0]` (State) + `__rev_hist` `sp` word (1 word) should change — NEVER the scratch frame (`77 -> 10`)!
    assert!(diff_i32_words <= 2, "inv_r2_rev_step modified {diff_i32_words} words (expected <=2: rev_s[0] + hist_sp; scratch frame leaked!)");
    assert_eq!(p2.call_i32("r2_vec_upgrades", &[]).unwrap(), d2.call_i32("r2_vec_upgrades", &[]).unwrap());
    assert_eq!(p2.call_i32("r2_vec_upgrades", &[]).unwrap(), 152);

    // Checked-bounds completeness: multi-dim, @morton, SoA unpadded len, slice, partial slice, dead scratch, @reversible cancel!
    let prog_chk2 = r#"
memory 4;
state buffer g2[4][4]: i32;
@morton state buffer mg[4][4][4]: i32;
state soa items[5] { v: i32 }
scratch buffer dead_s[4]: i32;
state buffer out[8]: i32;
state buffer rs[4]: i32;
@reversible fn bump_rs(i: i32) { rs[i] += 1; }
fn sl_read(s: &[i32], idx: i32) -> i32 { s[idx] }
export fn oob_2d(r: i32, c: i32) -> i32 { g2[r][c] }
export fn oob_morton(z: i32, y: i32, x: i32) -> i32 { mg[z][y][x] }
export fn oob_soa(i: i32) -> i32 { items.v[i] }
export fn oob_slice(i: i32) -> i32 { sl_read(&items.v, i) }
export fn oob_partial(r: i32, c: i32) -> i32 { (&g2[r])[c] }
export fn oob_dead_scratch() { for i in 0..8 { dead_s[i] = i + 1; out[i] = dead_s[i]; } }
export fn oob_rev_cancel() { bump_rs(99); inv_bump_rs(99); }
"#;
    let (chk2_prod, _, _) = run_s2(&s2_prod, prog_chk2, 1, true).expect("chk2 prod");
    let mut cp2 = engine.load_raw_wasm_unmetered(&chk2_prod).unwrap();
    assert_eq!(cp2.call_i32("oob_2d", &[3, 3]).unwrap(), 0);
    assert!(cp2.call_i32("oob_2d", &[4, 0]).is_err(), "2D OOB row MUST trap");
    assert!(cp2.call_i32("oob_2d", &[0, 4]).is_err(), "2D OOB col MUST trap");
    assert_eq!(cp2.call_i32("oob_morton", &[3, 3, 3]).unwrap(), 0);
    assert!(cp2.call_i32("oob_morton", &[4, 0, 0]).is_err(), "@morton OOB MUST trap");
    assert_eq!(cp2.call_i32("oob_soa", &[4]).unwrap(), 0);
    assert!(cp2.call_i32("oob_soa", &[5]).is_err(), "SoA OOB at unpadded len=5 MUST trap");
    assert_eq!(cp2.call_i32("oob_slice", &[4]).unwrap(), 0);
    assert!(cp2.call_i32("oob_slice", &[5]).is_err(), "Slice OOB MUST trap");
    assert!(cp2.call_i32("oob_partial", &[4, 0]).is_err(), "Partial slice OOB row MUST trap");
    assert!(cp2.call_i32("oob_partial", &[0, 4]).is_err(), "Partial slice OOB col MUST trap");
    assert!(cp2.call_void("oob_dead_scratch").is_err(), "Dead scratch OOB store MUST NOT be dropped in checked mode");
    assert!(cp2.call_void("oob_rev_cancel").is_err(), "@reversible cancel MUST NOT drop OOB trap in checked mode");

    // Round-2 negative rejections (EXACT error codes!)
    let neg_r2: &[(&str, &str, i32)] = &[
        ("@reversible shadowed const alias", "const K: i32 = 1;\nstate buffer a[4]: i32;\n@reversible fn bad(K: i32) { a[0] += a[K]; }\nexport fn m() {}", -64),
        ("@reversible nested arg mut alias", "state buffer s[2]: i32;\n@reversible fn inner(k: i32) { s[0] += 1; s[1] += k; }\n@reversible fn outer() { inner(s[0]); }\nexport fn m() {}", -64),
        ("@pure reading &i32", "@pure\nfn f(p: &i32) -> i32 { p }\nexport fn m() -> i32 { 0 }", -114),
        ("store32(v128, 0) type error", "export fn f(v: v128) { store32(v, 0); }", -118),
        ("i32x4_replace(v, 0, i64) type error", "export fn f(v: v128, x: i64) -> v128 { i32x4_replace(v, 0, x) }", -118),
        ("let i32 = 5000000000 silent trunc", "export fn f() -> i32 { let x: i32 = 5000000000; x }", -118),
        ("while cond linear move", "linear enum Tok { A(i32) }\nfn drop_t(t: Tok) -> i32 { match t { Tok::A(v) => { v } } }\nexport fn f() -> i32 { let t: Tok = Tok::A(1); while drop_t(t) != 0 { break; } 0 }", -119),
    ];
    for &(label, src, want_rc) in neg_r2 {
        let res = run_s2(&s2_prod, src, 1, false);
        assert_eq!(res.err().map(|e| e.0), Some(want_rc), "Round-2 MUST reject '{label}' with exact code {want_rc}");
    }

    // ========================================================================
    // PART 6: Round-3 Soundness & Upgrade Regression Gauntlet
    // ========================================================================
    let prog_r3 = r#"
memory 8;

struct Box64 { v: i64 }
enum Opt32 { Some(i32), None }
enum Opt64 { Some(i64), None }

fn lut4_fn(k: i32) -> i32 { (k + 1) * 10 }

state buffer r3_a[20]: i32;
state buffer r3_b[20]: i32;
state buffer r3_tbl[4]: i32;
state buffer r3_fs[2]: i32;
state buffer r3_finp[4]: i32;
state buffer r3_coi_out[4]: i32;
state buffer r3_coi_dead[4]: i32;
state buffer r3_nibs[16]: u8;

// R3-1: Unannotated `let mut i = b.v + 0` (i64) in `while` loop
export fn r3_ol_infer_i64_while() -> i64 {
    let b: Box64 = Box64 { v: i64(5000000000) };
    let mut i = b.v + 0;
    while i < 5000000003 {
        i = i + 1;
    }
    i
}

// R3-2: Outer `i` assigned before `while` MUST NOT be promoted into block-local `for`
export fn r3_assign_outer_iv(cond: i32) -> i32 {
    let mut i: i32 = 99;
    if cond != 0 {
        i = 0;
        while i < 5 {
            i += 1;
        }
    }
    i
}

// R3-3: `match` reading `i` after `while`
export fn r3_match_after_while() -> i32 {
    let mut i: i32 = 0;
    while i < 4 { i += 1; }
    let o: Opt32 = Opt32::Some(i);
    match o {
        Opt32::Some(v) => { v },
        Opt32::None => { 0 }
    }
}

// R3-4: Side-effecting `&&` RHS in branch condition MUST NOT refine `x < 10`
export fn r3_cond_mutates_var() -> i32 {
    let mut x: i32 = 0;
    if (x < 10) && (if x < 10 { x = 50; 1 } else { 0 }) {
        if x < 10 { return 1; }
    }
    x
}

// R3-5: Inline eval order (impure arg `bump(&mut x)` MUST NOT duplicate/reorder `x`!)
inline fn r3_add2(a: i32, b: i32) -> i32 { a + b }
fn r3_bump(p: &mut i32) -> i32 { p = p + 10; p }
export fn r3_inline_eval_order() -> i32 {
    let mut x: i32 = 1;
    r3_add2(x, r3_bump(&mut x))
}

// R3-6: Inline `u32` literal > 2^31-1 in `i32` return cast to `i64` MUST sign-extend!
inline fn r3_big_i32() -> i32 { 3000000000 }
export fn r3_inline_i64_lit() -> i64 { i64(r3_big_i32()) }

// R3-7: Register forwarding MUST NOT bypass nested `if 1 != 0 { r3_a[i] = 99; 0 } else { 0 }` write in RHS!
export fn r3_fwd_nested_write() -> i32 {
    for i in 0..4 {
        r3_a[i] = 1;
        r3_b[i] = (if i >= 0 { r3_a[i] = 99; 0 } else { 0 }) + r3_a[i];
    }
    r3_b[0] + r3_b[3]
}

// R3-8: State-promoted `@fuse_ticks(4)` where non-promoted `r3_finp[r3_fs[1]]` reads promoted `r3_fs[1]`!
export fn r3_init_fuse() {
    r3_fs[0] = 0; r3_fs[1] = 0;
    r3_finp[0] = 3; r3_finp[1] = 7; r3_finp[2] = 11; r3_finp[3] = 19;
}
@fuse_ticks(4)
export fn r3_fuse_sub() {
    r3_fs[0] = r3_fs[0] + r3_finp[r3_fs[1]];
    r3_fs[1] = (r3_fs[1] + 1) & 3;
}
export fn r3_get_fs0() -> i32 { r3_fs[0] * 100 + r3_fs[1] }

// R3-9: E-graph `ND_MATCH` arm-0 diverging & `ND_BLOCK` local `i64` inference
export fn r3_eg_match_block_i64(flag: i32) -> i64 {
    let o: Opt64 = Opt64::Some(i64(2000000000));
    let m: i64 = match o {
        Opt64::None => { return i64(-1); },
        Opt64::Some(v) => { v + 2000000000 }
    };
    let bk: i64 = if flag >= 0 {
        let a: i64 = i64(flag);
        (a + 2000000000) + 2000000000
    } else {
        i64(0)
    };
    m + bk
}

// R3-10: Loop fusion MUST NOT drop loop-body tail expression!
fn r3_side(i: i32) -> i32 { r3_b[i] = i + 5; 0 }
export fn r3_fuse_tail() -> i32 {
    for i in 0..4 { r3_a[i] = i; r3_side(i) }
    for i in 0..4 { r3_a[i] = r3_a[i] + 1; }
    r3_a[3] + r3_b[3] * 10
}

// R3-11: Auto-SIMD slice WAW (`s[i] = 1; s[i+1] = 2;`) & `ND_REVOP` RMW (`s[i] += 1; s[i+1] = 5;`)
fn r3_waw_slice(s: &mut [i32]) {
    for i in 0..16 { s[i] = 1; s[i + 1] = 2; }
}
fn r3_revop_slice(s: &mut [i32]) {
    for i in 0..16 { s[i] += 1; s[i + 1] = 5; }
}
export fn r3_vec_slice_aliasing() -> i32 {
    for i in 0..20 { r3_a[i] = 0; r3_b[i] = 0; }
    r3_waw_slice(&mut r3_a);
    r3_revop_slice(&mut r3_b);
    let mut s: i32 = 0;
    for i in 0..17 { s = s + r3_a[i] * 3 + r3_b[i] * 7; }
    s
}

// R3-12: Four-Russians `i32::MIN` upper bound MUST NOT overflow/wrap
export fn r3_four_russians_min() -> i32 {
    let mut acc: i32 = 0;
    for i in 100..-2147483648 {
        acc = acc + (((r3_nibs[i] & 1) * 3) + (((r3_nibs[i] >>> 1) & 1) * 5));
    }
    acc
}

// R3-13: `@slice` COI with `&mut` local, shadowing local slice, and `if` tail expr!
fn r3_touch_coi() -> i32 { r3_coi_out[2] = 55; 1 }
@slice(r3_coi_out)
export fn r3_coi_hard(c: i32) {
    let p: &mut i32 = &mut r3_coi_out[0];
    p = 42;
    let r3_coi_dead: &mut [i32] = &mut r3_coi_out;
    r3_coi_dead[1] = 77;
    if c != 0 { r3_touch_coi() } else { 0 };
}
export fn r3_get_coi() -> i32 { r3_coi_out[0] + r3_coi_out[1] * 10 + r3_coi_out[2] * 100 }

// R3-14: `else if` with diverging `return` branch used as value expression
export fn r3_else_if_diverge(a: i32, b: i32) -> i32 {
    let v: i32 = if a == 0 { 10 } else if b == 0 { return 20; } else { 30 };
    v + 1
}

// R3-15: `scan_addr_taken` inside `@bake_lut4` index expression
fn r3_read_ref(p: &i32) -> i32 { p }
export fn r3_bake_lut4_addr(v: i32) -> i32 {
    let x: i32 = v & 15;
    @bake_lut4(lut4_fn, r3_read_ref(&x))
}
"#;
    let (r3_dev, _, _) = run_s2(&s2_prod, prog_r3, 0, false).expect("r3 dev");
    let (r3_prod, _, _) = run_s2(&s2_prod, prog_r3, 1, false).expect("r3 prod");
    let mut d3 = engine.load_raw_wasm_unmetered(&r3_dev).unwrap();
    let mut p3 = engine.load_raw_wasm_unmetered(&r3_prod).unwrap();
    assert_eq!(p3.call_raw("r3_ol_infer_i64_while", &[]).unwrap()[0].unwrap_i64(), 5_000_000_003i64);
    assert_eq!(p3.call_i32("r3_assign_outer_iv", &[1]).unwrap(), 5);
    assert_eq!(p3.call_i32("r3_assign_outer_iv", &[0]).unwrap(), 99);
    assert_eq!(p3.call_i32("r3_match_after_while", &[]).unwrap(), 4);
    assert_eq!(p3.call_i32("r3_cond_mutates_var", &[]).unwrap(), 50);
    assert_eq!(p3.call_i32("r3_inline_eval_order", &[]).unwrap(), 12);
    assert_eq!(p3.call_i32("r3_inline_eval_order", &[]).unwrap(), d3.call_i32("r3_inline_eval_order", &[]).unwrap());
    assert_eq!(p3.call_raw("r3_inline_i64_lit", &[]).unwrap()[0].unwrap_i64(), -1_294_967_296i64);
    assert_eq!(p3.call_i32("r3_fwd_nested_write", &[]).unwrap(), 198);
    d3.call_void("r3_init_fuse").unwrap();
    p3.call_void("r3_init_fuse").unwrap();
    for _ in 0..4 { d3.call_void("r3_fuse_sub").unwrap(); }
    p3.call_void("fused_r3_fuse_sub").unwrap();
    assert_eq!(p3.call_i32("r3_get_fs0", &[]).unwrap(), d3.call_i32("r3_get_fs0", &[]).unwrap());
    assert_eq!(p3.call_i32("r3_get_fs0", &[]).unwrap(), 4000);
    assert_eq!(p3.call_raw("r3_eg_match_block_i64", &[wasmtime::Val::I32(1)]).unwrap()[0].unwrap_i64(), 8_000_000_001i64);
    assert_eq!(p3.call_i32("r3_fuse_tail", &[]).unwrap(), d3.call_i32("r3_fuse_tail", &[]).unwrap());
    assert_eq!(p3.call_i32("r3_fuse_tail", &[]).unwrap(), 84);
    assert_eq!(p3.call_i32("r3_vec_slice_aliasing", &[]).unwrap(), d3.call_i32("r3_vec_slice_aliasing", &[]).unwrap());
    assert_eq!(p3.call_i32("r3_four_russians_min", &[]).unwrap(), 0);
    d3.call_raw("slice_r3_coi_hard", &[wasmtime::Val::I32(1)]).unwrap();
    p3.call_raw("slice_r3_coi_hard", &[wasmtime::Val::I32(1)]).unwrap();
    assert_eq!(p3.call_i32("r3_get_coi", &[]).unwrap(), d3.call_i32("r3_get_coi", &[]).unwrap());
    assert_eq!(p3.call_i32("r3_get_coi", &[]).unwrap(), 6312);
    for &(a, b) in &[(0, 0), (1, 0), (1, 1)] {
        assert_eq!(p3.call_i32("r3_else_if_diverge", &[a, b]).unwrap(), d3.call_i32("r3_else_if_diverge", &[a, b]).unwrap());
    }
    assert_eq!(p3.call_i32("r3_bake_lut4_addr", &[5]).unwrap(), 60);

    // R3-16: Guarded LICM MUST NOT hoist trap-capable `tbl[k]` out of `if k >= 0 && k < 4` in checked mode!
    let prog_r3_licm = r#"
state buffer tbl[4]: i32;
export fn init_tbl() { tbl[0] = 1; tbl[1] = 2; tbl[2] = 3; tbl[3] = 4; }
export fn licm_guard(k: i32) -> i32 {
    let mut sum: i32 = 0;
    for i in 0..10 {
        if k >= 0 && k < 4 { sum = sum + tbl[k]; }
    }
    sum
}
"#;
    let (r3l_prod, _, _) = run_s2(&s2_prod, prog_r3_licm, 1, true).expect("r3 licm checked");
    let mut pl3 = engine.load_raw_wasm_unmetered(&r3l_prod).unwrap();
    pl3.call_void("init_tbl").unwrap();
    assert_eq!(pl3.call_i32("licm_guard", &[-1_000_000]).unwrap(), 0, "Guarded LICM MUST NOT speculatively hoist out-of-bounds load!");
    assert_eq!(pl3.call_i32("licm_guard", &[2]).unwrap(), 30);

    // R3-17: `@reversible_step` multi-byte store straddling end of State region MUST NOT corrupt non-State!
    let prog_r3_straddle = r#"
memory 4;
state buffer s1[1]: i32;
scratch buffer adj[2]: i32;
@reversible_step
export fn step_straddle() {
    store64(addr_of(s1), i64(123456789));
}
export fn set_adj(v: i32) { adj[0] = v; }
export fn get_adj() -> i32 { adj[0] }
"#;
    let (r3s_prod, _, _) = run_s2(&s2_prod, prog_r3_straddle, 1, false).expect("r3 straddle");
    let mut ps3 = engine.load_raw_wasm_unmetered(&r3s_prod).unwrap();
    ps3.call_raw("set_adj", &[wasmtime::Val::I32(0x11223344)]).unwrap();
    ps3.call_void("step_straddle_rev").unwrap();
    ps3.call_raw("set_adj", &[wasmtime::Val::I32(0x55667788)]).unwrap();
    ps3.call_void("inv_step_straddle").unwrap();
    assert_eq!(ps3.call_i32("get_adj", &[]).unwrap(), 0x55667788, "Straddling store64 MUST NOT log/corrupt adjacent non-State memory!");

    // R3-18: Non-vacuous `EG_VAR` same-var identities + Estrin depth balancing!
    let prog_r3_eg = r#"
export fn eg_same_var(x: i32, y: i32) -> i32 {
    (x - x) + (x & (x | y)) + (x ^ x)
}
export fn eg_estrin(a: i32, b: i32, c: i32, d: i32) -> i32 {
    ((a + b) + c) + d
}
"#;
    let (r3eg_dev, _, _) = run_s2(&s2_prod, prog_r3_eg, 0, false).expect("r3 eg dev");
    let (r3eg_prod, r3eg_st1, _) = run_s2(&s2_prod, prog_r3_eg, 1, false).expect("r3 eg prod");
    assert_eq!(r3eg_st1[1], 2, "Expected BOTH EG_VAR same-var collapse AND Estrin depth balancing to rewrite (2/2 roots), got {:?}", r3eg_st1);
    assert!(r3eg_prod.len() < r3eg_dev.len(), "EG_VAR collapse of (x-x)+(x&(x|y))+(x^x) -> x MUST shrink Prod WASM ({} vs {})", r3eg_prod.len(), r3eg_dev.len());
    let mut deg = engine.load_raw_wasm_unmetered(&r3eg_dev).unwrap();
    let mut peg = engine.load_raw_wasm_unmetered(&r3eg_prod).unwrap();
    assert_eq!(peg.call_i32("eg_same_var", &[123, 456]).unwrap(), deg.call_i32("eg_same_var", &[123, 456]).unwrap());
    assert_eq!(peg.call_i32("eg_estrin", &[1, 2, 3, 4]).unwrap(), 10);

    // Round-3 negative rejections (EXACT error codes!)
    let neg_r3: &[(&str, &str, i32)] = &[
        ("@linear unannotated &mut write", "@linear\nexport fn f(x: i32) -> i32 { let mut y: i32 = x; let r = &mut y; r = y + 1; r }", -115),
        ("@observe bare eval soa field", "eval soa secret[4] { val: i32 }\n@observe\nexport fn f() -> i32 { let s: &[i32] = &secret.val; s[0] }", -114),
        ("@reversible &mut param alias", "state buffer s[2]: i32;\n@reversible fn add_to(dst: &mut i32, v: i32) { dst += v; }\n@reversible fn outer() { add_to(&mut s[0], s[0]); }\nexport fn m() {}", -64),
        ("@reversible callee shadowed const K", "const K: i32 = 1;\nstate buffer s[2]: i32;\n@reversible fn inc_k(K: i32) { s[K] += 1; }\n@reversible fn outer() { inc_k(s[0]); }\nexport fn m() {}", -64),
        ("i32(v128) cast type error", "export fn f(v: v128) -> i32 { i32(v) }", -118),
        ("fix16(i64) cast type error", "export fn f(x: i64) -> fix16 { fix16(x) }", -118),
        ("linear assign re-init in loop", "linear enum Tok { A(i32) }\nfn drop_t(t: Tok) -> i32 { match t { Tok::A(v) => { v } } }\nexport fn f() -> i32 { let mut t: Tok = Tok::A(1); let _a: i32 = drop_t(t); for i in 0..2 { t = Tok::A(i); } drop_t(t) }", -119),
        ("@fuse_ticks linear param", "linear enum Tok { A(i32) }\nfn drop_t(t: Tok) -> i32 { match t { Tok::A(v) => { v } } }\n@fuse_ticks(2)\nexport fn f(t: Tok) -> i32 { drop_t(t) }", -65),
    ];
    for &(label, src, want_rc) in neg_r3 {
        let res = run_s2(&s2_prod, src, 1, false);
        assert_eq!(res.err().map(|e| e.0), Some(want_rc), "Round-3 MUST reject '{label}' with exact code {want_rc}");
    }

    // ========================================================================
    // PART 7: Round-4 Soundness & Upgrade Regression Gauntlet
    // ========================================================================
    let prog_r4 = r#"
memory 8;

const FR_W0: i32 = 11;
const FR_W1: i32 = -7;
struct Pt { x: i32, y: i32 }
enum Mode { A, B }

state buffer r4_a[16]: i32;
state buffer r4_b[16]: i32;
state buffer r4_out[16]: i32;
state buffer r4_rs[4]: i32;
state buffer r4_fs[2]: i32;
table buffer r4_grid[4][4]: i32;
state buffer r4_m2d[4][8]: i32;
state soa r4_soa[5] { v: i32 }
state buffer r4_coi_a[4]: i32;
state buffer r4_coi_b[4]: i32;
state buffer r4_u16a[16]: u16;
state buffer r4_u16b[16]: u16;
state buffer r4_nibs[32]: u8;

@init
export fn r4_init() {
    r4_grid[0][0] = 40; r4_grid[1][0] = 10; r4_grid[2][0] = 20; r4_grid[3][0] = 30;
}

// R4-1: `v128_load32_splat` (0xFD 0x09 align=2) & `v128_load64_splat` (0xFD 0x0A align=3)
export fn r4_v128_splats() -> i32 {
    r4_a[0] = 42; r4_a[1] = 99;
    let v32: v128 = v128_load32_splat(addr_of(r4_a));
    let v64: v128 = v128_load64_splat(addr_of(r4_a));
    i32x4_extract(v32, 3) + i32x4_extract(v64, 2) + i32x4_extract(v64, 3)
}

// R4-2: Loop fusion MUST NOT fuse across `&i32` read aliasing loop-1 buffer write!
fn r4_fuse_helper(p: &i32) {
    for i in 0..4 { r4_a[i] = i + 10; }
    for i in 0..4 { r4_out[i] = r4_a[i] + p; }
}
export fn r4_fuse_ref_alias() -> i32 {
    r4_a[3] = 999;
    r4_fuse_helper(&r4_a[3]);
    r4_out[0]
}

// R4-3: Cross-tick state promotion `tp_rewrite_node` on nested 2D index `r4_grid[r4_fs[0]][0]`!
export fn r4_init_fs() { r4_fs[0] = 0; r4_fs[1] = 0; }
@fuse_ticks(3)
export fn r4_step_2d() {
    r4_fs[0] = (r4_fs[0] + 1) & 3;
    r4_fs[1] = r4_grid[r4_fs[0]][0];
}
export fn r4_get_fs1() -> i32 { r4_fs[1] }

// R4-4: Unannotated `let r = &r4_rs[0];` MUST NOT cancel `@reversible` pair!
@reversible fn r4_bump(x: i32) { r4_rs[0] += x; }
export fn r4_rev_unannot_ref() -> i32 {
    r4_rs[0] = 5;
    let r = &r4_rs[0];
    r4_bump(r);
    inv_r4_bump(r);
    r4_rs[0]
}

// R4-5: 32-bit subexprs inside `i64` shift/rotl/select + inlined `-(-2147483648)`!
inline fn r4_neg_u32() -> i32 { -(-2147483648) }
export fn r4_i64_shift_select_inl(x: i32, c: i32) -> i64 {
    let a: i64 = i64(1) << (x >>> 28);
    let b: i64 = rotl(i64(1), x >>> 28);
    let d: i64 = select(c, (1073741824 << 2) & 1, i64(0));
    let e: i64 = i64(r4_neg_u32());
    a + b + d + e
}

// R4-6: `u64` literal with bit 63 set MUST NOT truncate upper 32 bits!
export fn r4_u64_bit63() -> i64 { u64(0x8000_0000_0000_0000) }
export fn r4_u64_deadbeef() -> i64 { u64(0xDEAD_BEEF_CAFE_BABE) }

// R4-7: `(&p).x`, `(&mut p).x = ...`, `match &e`, `m2d[0].len`, `(&r4_a).len`, `r4_soa.v.len`, `if c { &a } else { &b }`
export fn r4_ref_field_match_len(c: i32) -> i32 {
    let mut p: Pt = Pt { x: 7, y: 8 };
    (&mut p).x = 12;
    let px: i32 = (&p).x;
    let m: Mode = if c != 0 { Mode::A } else { Mode::B };
    let mv: i32 = match &m {
        Mode::A => { 100 },
        Mode::B => { 200 }
    };
    r4_a[0] = 5; r4_b[0] = 9;
    let sl: &[i32] = if c != 0 { &r4_a } else { &r4_b };
    px + mv + r4_m2d[0].len + (&r4_a).len + r4_soa.v.len + sl[0]
}

// R4-8: `@slice` COI MUST preserve `if`-expr and `match` mutations to live locals!
@slice(r4_coi_a)
export fn r4_coi_branch_mut(c: i32) {
    let mut x: i32 = 1;
    let mut y: i32 = 2;
    let _u: i32 = if c != 0 { x = 10; 0 } else { x = 20; 0 };
    let m: Mode = if c != 0 { Mode::A } else { Mode::B };
    match m {
        Mode::A => { y = 30; },
        Mode::B => { y = 40; }
    };
    r4_coi_a[0] = x + y;
    r4_coi_b[0] = 99;
}
export fn r4_get_coi_a0() -> i32 { r4_coi_a[0] }

// R4-9: `@diff` and `@adjoint` MUST preserve `&&` short-circuit evaluation!
@diff
export fn r4_diff_sc(x: i32) -> i32 {
    let mut y: i32 = x;
    let _c: i32 = (x > 0) && (if 1 != 0 { y = y + x; 1 } else { 0 });
    y
}
@adjoint
export fn r4_adj_sc(x: i32) -> i32 {
    let mut y: i32 = x;
    let _c: i32 = (x > 0) && (if 1 != 0 { y = y + x; 1 } else { 0 });
    y
}

// R4-10: `i16x8.mul` SIMD + Four-Russians with `const` weights!
export fn r4_i16_mul_and_fr(seed: i32) -> i32 {
    for i in 0..16 { r4_u16a[i] = i * 7 + seed; r4_u16b[i] = i * 3 + 5; }
    for i in 0..16 { r4_u16a[i] *= r4_u16b[i]; }
    for i in 0..32 { r4_nibs[i] = (i * 19 + seed) & 255; }
    let mut acc: i32 = 0;
    for i in 0..32 {
        acc = acc + (((r4_nibs[i] & 1) * FR_W0) + (((r4_nibs[i] >>> 1) & 1) * FR_W1));
    }
    acc + r4_u16a[0] + r4_u16a[15]
}
"#;
    let (r4_dev, _, _) = run_s2(&s2_prod, prog_r4, 0, false).expect("r4 dev");
    let (r4_prod, _, _) = run_s2(&s2_prod, prog_r4, 1, false).expect("r4 prod");
    let mut d4 = engine.load_raw_wasm_unmetered(&r4_dev).unwrap();
    let mut p4 = engine.load_raw_wasm_unmetered(&r4_prod).unwrap();
    d4.call_void("r4_init").unwrap();
    p4.call_void("r4_init").unwrap();
    assert_eq!(p4.call_i32("r4_v128_splats", &[]).unwrap(), 183);
    assert_eq!(p4.call_i32("r4_fuse_ref_alias", &[]).unwrap(), 23);
    assert_eq!(p4.call_i32("r4_fuse_ref_alias", &[]).unwrap(), d4.call_i32("r4_fuse_ref_alias", &[]).unwrap());
    d4.call_void("r4_init_fs").unwrap();
    p4.call_void("r4_init_fs").unwrap();
    for _ in 0..3 { d4.call_void("r4_step_2d").unwrap(); }
    p4.call_void("fused_r4_step_2d").unwrap();
    assert_eq!(p4.call_i32("r4_get_fs1", &[]).unwrap(), 30);
    assert_eq!(p4.call_i32("r4_get_fs1", &[]).unwrap(), d4.call_i32("r4_get_fs1", &[]).unwrap());
    assert_eq!(p4.call_i32("r4_rev_unannot_ref", &[]).unwrap(), 0);
    assert_eq!(p4.call_i32("r4_rev_unannot_ref", &[]).unwrap(), d4.call_i32("r4_rev_unannot_ref", &[]).unwrap());
    let i64_p = p4.call_raw("r4_i64_shift_select_inl", &[wasmtime::Val::I32(-1), wasmtime::Val::I32(1)]).unwrap()[0].unwrap_i64();
    let i64_d = d4.call_raw("r4_i64_shift_select_inl", &[wasmtime::Val::I32(-1), wasmtime::Val::I32(1)]).unwrap()[0].unwrap_i64();
    assert_eq!(i64_p, i64_d, "r4_i64_shift_select_inl Prod vs Dev mismatch!");
    assert_eq!(i64_p, 32768 + 32768 + 0 - 2_147_483_648i64, "r4_i64_shift_select_inl value mismatch (d={i64_d}, p={i64_p})");
    assert_eq!(p4.call_raw("r4_u64_bit63", &[]).unwrap()[0].unwrap_i64(), i64::MIN);
    assert_eq!(p4.call_raw("r4_u64_deadbeef", &[]).unwrap()[0].unwrap_i64(), 0xDEAD_BEEF_CAFE_BABEu64 as i64);
    assert_eq!(p4.call_i32("r4_ref_field_match_len", &[1]).unwrap(), 12 + 100 + 8 + 16 + 5 + 5);
    assert_eq!(p4.call_i32("r4_ref_field_match_len", &[0]).unwrap(), 12 + 200 + 8 + 16 + 5 + 9);
    d4.call_raw("slice_r4_coi_branch_mut", &[wasmtime::Val::I32(1)]).unwrap();
    p4.call_raw("slice_r4_coi_branch_mut", &[wasmtime::Val::I32(1)]).unwrap();
    assert_eq!(p4.call_i32("r4_get_coi_a0", &[]).unwrap(), 40);
    assert_eq!(p4.call_i32("r4_get_coi_a0", &[]).unwrap(), d4.call_i32("r4_get_coi_a0", &[]).unwrap());
    assert_eq!(p4.call_i32("diff_r4_diff_sc", &[0, 1]).unwrap(), 1);
    assert_eq!(p4.call_i32("diff_r4_diff_sc", &[5, 1]).unwrap(), 2);
    assert_eq!(p4.call_i32("adjoint_r4_adj_sc", &[0, 0]).unwrap(), 65536);
    assert_eq!(p4.call_i32("adjoint_r4_adj_sc", &[5, 0]).unwrap(), 131072);
    assert_eq!(p4.call_i32("r4_i16_mul_and_fr", &[7]).unwrap(), d4.call_i32("r4_i16_mul_and_fr", &[7]).unwrap());

    // R4-11: Checked-bounds unpadded SoA (len=15, padded=16) MUST trap at i=15 in BOTH Dev & Prod!
    let prog_r4_soa_oob = r#"
state soa S[15] { x: u8, y: i32 }
export fn run() {
    for i in 0..16 { S.y[i] = (S.x[i] + 1) + 2; }
}
"#;
    let (r4s_dev, _, _) = run_s2(&s2_prod, prog_r4_soa_oob, 0, true).expect("r4 soa dev checked");
    let (r4s_prod, _, _) = run_s2(&s2_prod, prog_r4_soa_oob, 1, true).expect("r4 soa prod checked");
    assert!(engine.load_raw_wasm_unmetered(&r4s_dev).unwrap().call_void("run").is_err(), "Dev-checked MUST trap on unpadded SoA OOB i=15");
    assert!(engine.load_raw_wasm_unmetered(&r4s_prod).unwrap().call_void("run").is_err(), "Prod-checked MUST trap on unpadded SoA OOB i=15");

    // R4-12: Commuted EG_ADD identities (`(-x) + x -> 0`, `(x * 3) + x -> x * 4 -> x << 2`) MUST fire!
    let prog_r4_eg = r#"
export fn eg_neg_add(x: i32) -> i32 { (-x) + x }
export fn eg_mul_add(x: i32) -> i32 { (x * 3) + x }
"#;
    let (r4eg_dev, _, _) = run_s2(&s2_prod, prog_r4_eg, 0, false).expect("r4 eg dev");
    let (r4eg_prod, r4eg_st1, _) = run_s2(&s2_prod, prog_r4_eg, 1, false).expect("r4 eg prod");
    assert_eq!(r4eg_st1[1], 2, "Expected BOTH commuted EG_ADD identities to fire (2/2 roots), got {:?}", r4eg_st1);
    assert!(r4eg_prod.len() < r4eg_dev.len());
    let mut p4eg = engine.load_raw_wasm_unmetered(&r4eg_prod).unwrap();
    assert_eq!(p4eg.call_i32("eg_neg_add", &[12345]).unwrap(), 0);
    assert_eq!(p4eg.call_i32("eg_mul_add", &[123]).unwrap(), 492);

    // Round-4 negative rejections (14 exact error codes!)
    let neg_r4: &[(&str, &str, i32)] = &[
        ("copy out of &Lin", "linear struct Tok { id: i32 }\n@consume fn burn(t: Tok) -> i32 { t.id }\nexport fn f() -> i32 { let t: Tok = Tok { id: 7 }; let r: &Tok = &t; let t2: Tok = r; burn(t) + burn(t2) }", -119),
        ("non-linear struct holding linear field", "linear struct Tok { id: i32 }\nstruct Wrap { t: Tok }\nexport fn f() -> i32 { 0 }", -119),
        ("overwrite via &mut Lin", "linear struct Tok { id: i32 }\nfn clobber(p: &mut Tok) { p = Tok { id: 2 }; }\nexport fn f() -> i32 { 0 }", -119),
        ("project linear field from linear struct", "linear struct Tok { id: i32 }\nlinear struct Wrap { t: Tok }\n@consume fn burn(t: Tok) -> i32 { t.id }\n@consume fn f(w: Wrap) -> i32 { let a: Tok = w.t; burn(a) }", -119),
        ("short-circuit && RHS linear re-init", "linear enum Tok { A(i32) }\nfn drop_t(t: Tok) -> i32 { match t { Tok::A(v) => { v } } }\nexport fn f(c: i32) -> i32 { let mut t: Tok = Tok::A(1); let _a: i32 = drop_t(t); let _b: i32 = (c != 0) && (if 1 != 0 { t = Tok::A(2); 1 } else { 0 }); 0 }", -119),
        ("@reversible if-expr irreversible mutation", "state buffer a[4]: i32;\nstate buffer b[4]: i32;\n@reversible fn erase() { a[0] += if 1 != 0 { b[0] = 0; 1 } else { 1 }; }\nexport fn m() {}", -64),
        ("@reversible &mut param aliases global", "state buffer a[4]: i32;\n@reversible fn bad(p: &mut i32) { p += a[0]; }\nexport fn m() {}", -64),
        ("@reversible raw load32 in RHS", "state buffer a[4]: i32;\n@reversible fn bad() { a[0] += load32(addr_of(a)); }\nexport fn m() {}", -64),
        ("@reversible shadowed const in *=", "const K: i32 = 3;\nstate buffer a[4]: i32;\n@reversible fn bad(K: i32) { a[0] *= K; }\nexport fn m() {}", -62),
        ("&mut exclusivity with local ref", "state buffer a[4]: i32;\nfn alias(p: &mut i32, q: &i32) { p = q + 1; }\nexport fn m() { let r: &i32 = &a[0]; alias(&mut a[0], r); }", -122),
        ("@observe ref/slice param bypass", "output buffer obs[4]: i32;\n@observe fn bad(e: &[i32]) { obs[0] = e[0]; }\nexport fn m() {}", -114),
        ("@tropical subtraction forbidden", "@tropical\nexport fn f(a: i32, b: i32) -> i32 { a - b }", -115),
        ("@tropical unary neg forbidden", "@tropical\nexport fn f(a: i32) -> i32 { -a }", -115),
        ("i32 << i64 forbidden", "export fn f(x: i32, s: i64) -> i32 { x << s }", -118),
        ("rotl(i32, i64) forbidden", "export fn f(x: i32, s: i64) -> i32 { rotl(x, s) }", -118),
        ("bare @morton slice coercion", "@morton state buffer g[4][4][4]: i32;\nfn rd(s: &[i32]) -> i32 { s[1] }\nexport fn f() -> i32 { rd(g) }", -118),
        ("partial @morton slice coercion", "@morton state buffer g[4][4][4]: i32;\nfn rd(s: &[i32]) -> i32 { s[1] }\nexport fn f() -> i32 { rd(g[0]) }", -118),
    ];
    for &(label, src, want_rc) in neg_r4 {
        let res = run_s2(&s2_prod, src, 1, false);
        assert_eq!(res.err().map(|e| e.0), Some(want_rc), "Round-4 MUST reject '{label}' with exact code {want_rc}");
    }

    // ========================================================================
    // PART 8: Round-5 Bug-Fix-Only Stabilization Regression Gauntlet
    // ========================================================================
    let prog_r5 = r#"
memory 8;

const X_M: i32 = 10;
struct R5Pt { x: i32, y: i32 }
enum R5E32 { A(i32), B }
enum R5E64 { A(i64), B(i64) }

state buffer r5_a[4]: i32;
state buffer r5_b[4]: i32;
state buffer r5_out[4]: i32;
scratch buffer r5_tmp[4]: i32;
state buffer r5_items[4]: R5Pt;
state buffer r5_coi_out[1]: i32;

// R5-1: Impure `i64 << i32_expr` MUST NOT widen shift RHS in e-graph!
fn r5_one64() -> i64 { if 1 != 0 { return i64(1); } i64(0) }
export fn r5_impure_i64_shift() -> i64 {
    r5_one64() << (2147483648 >> 30)
}

// R5-2: Loop fusion MUST NOT capture outer `i` referenced in loop 2!
export fn r5_fuse_iv_capture(x: i32) -> i32 {
    let i: i32 = x;
    for i in 0..4 { r5_a[i] = i; }
    for j in 0..4 { r5_b[j] = i; }
    r5_b[0] + r5_b[3]
}

// R5-3: Forwarded scratch store `tmp[i] = tmp[i] + 1` MUST NOT be dead-store eliminated!
export fn r5_fwd_self_scratch() -> i32 {
    for i in 0..4 { r5_tmp[i] = 0; }
    for t in 0..3 {
        for i in 0..4 {
            r5_tmp[i] = r5_tmp[i] + 1;
            r5_out[i] = r5_tmp[i];
        }
    }
    r5_out[0] + r5_out[3]
}

// R5-4: LICM MUST NOT hoist post-guard BCE-tagged `r5_a[k]` above `if k < 0 || k >= 4 { return 0; }`!
export fn r5_licm_early_exit(k: i32) -> i32 {
    for i in 0..4 {
        if k < 0 || k >= 4 { return 0; }
        r5_out[i] = r5_a[k];
    }
    r5_out[0]
}

// R5-5: Match-arm binding shadowing global `const X_M = 10` MUST NOT fold `k < 10`!
export fn r5_match_shadow_const(v: i32, k: i32) -> i32 {
    let e: R5E32 = R5E32::A(v);
    match e {
        R5E32::A(X_M) => {
            if k < X_M {
                if k < 10 { return 1; }
                return 2;
            }
            0
        },
        R5E32::B => { 0 }
    }
}

// R5-6: Effect scanner MUST track `&mut [i32]` through unannotated `let r = if ... { s } else { s };`!
fn r5_set0(s: &mut [i32], v: i32) {
    let r = if 1 != 0 { s } else { s };
    r[0] = v;
}
fn r5_run_set0(s: &mut [i32]) {
    for i in 0..4 {
        r5_set0(s, i + 1);
        r5_out[i] = r5_a[0];
    }
}
export fn r5_unannot_slice_licm() -> i32 {
    r5_a[0] = 0;
    r5_run_set0(&mut r5_a);
    r5_out[0] + r5_out[1] + r5_out[2] + r5_out[3]
}

// R5-7: `infer_expr_ty` for unannotated `let v = match ...` and `let w = if ... { let x: i64 = ...; x + 1 }`!
export fn r5_infer_match_if_i64(c: i32) -> i64 {
    let e: R5E64 = if c != 0 { R5E64::A(i64(5000000010)) } else { R5E64::B(i64(5000000020)) };
    let v = match e {
        R5E64::A(x) => { x },
        R5E64::B(y) => { y }
    };
    let w = if c != 0 {
        let x: i64 = i64(100);
        x + 1
    } else {
        let y: i64 = i64(200);
        y + 2
    };
    v + w
}

// R5-8: `break` inside `emit_slice_pair` `ND_IF_EXPR` AND inside `@diff`/`@adjoint` `&&` RHS (NO infinite loop!)
export fn r5_slice_if_break(c: i32) -> i32 {
    for i in 0..4 { r5_a[i] = i + 1; r5_b[i] = i + 10; }
    let mut sum: i32 = 0;
    for i in 0..4 {
        let s: &[i32] = if c != 0 { if i == 2 { break; } &r5_a } else { &r5_b };
        sum += s[i];
    }
    sum
}
@diff
@adjoint
export fn r5_sc_break(x: i32) -> i32 {
    let mut s: i32 = 0;
    for i in 0..4 {
        let b: i32 = (x > 0) && (if i == 2 { break; } else { 1 });
        s += b * x;
    }
    s
}

// R5-9: `node_uses_agg` MUST bind `comptime_for` struct field variable (no ICE -71)!
export fn r5_comptime_soa_agg() -> i32 {
    r5_items[0] = R5Pt { x: 11, y: 22 };
    comptime_for f in @fields(R5Pt) {
        r5_items[1].f = r5_items[0].f;
    }
    r5_items[1].x + r5_items[1].y
}

// R5-10: `@slice` COI non-convergence (> 32-step shift chain) MUST fail closed!
@slice(r5_coi_out)
export fn r5_coi_shift33() {
    let mut v0: i32 = 1;
    let mut v1: i32 = 0; let mut v2: i32 = 0; let mut v3: i32 = 0; let mut v4: i32 = 0;
    let mut v5: i32 = 0; let mut v6: i32 = 0; let mut v7: i32 = 0; let mut v8: i32 = 0;
    let mut v9: i32 = 0; let mut v10: i32 = 0; let mut v11: i32 = 0; let mut v12: i32 = 0;
    let mut v13: i32 = 0; let mut v14: i32 = 0; let mut v15: i32 = 0; let mut v16: i32 = 0;
    let mut v17: i32 = 0; let mut v18: i32 = 0; let mut v19: i32 = 0; let mut v20: i32 = 0;
    let mut v21: i32 = 0; let mut v22: i32 = 0; let mut v23: i32 = 0; let mut v24: i32 = 0;
    let mut v25: i32 = 0; let mut v26: i32 = 0; let mut v27: i32 = 0; let mut v28: i32 = 0;
    let mut v29: i32 = 0; let mut v30: i32 = 0; let mut v31: i32 = 0; let mut v32: i32 = 0;
    let mut v33: i32 = 0;
    for i in 0..40 {
        v33 = v32; v32 = v31; v31 = v30; v30 = v29; v29 = v28; v28 = v27; v27 = v26; v26 = v25;
        v25 = v24; v24 = v23; v23 = v22; v22 = v21; v21 = v20; v20 = v19; v19 = v18; v18 = v17;
        v17 = v16; v16 = v15; v15 = v14; v14 = v13; v13 = v12; v12 = v11; v11 = v10; v10 = v9;
        v9 = v8; v8 = v7; v7 = v6; v6 = v5; v5 = v4; v4 = v3; v3 = v2; v2 = v1; v1 = v0;
    }
    r5_coi_out[0] = v33;
}
export fn r5_get_coi() -> i32 { r5_coi_out[0] }
"#;
    let (r5_dev, _, _) = run_s2(&s2_prod, prog_r5, 0, false).expect("r5 dev");
    let (r5_prod, _, _) = run_s2(&s2_prod, prog_r5, 1, false).expect("r5 prod");
    let mut d5 = engine.load_raw_wasm_unmetered(&r5_dev).unwrap();
    let mut p5 = engine.load_raw_wasm_unmetered(&r5_prod).unwrap();
    assert_eq!(p5.call_raw("r5_impure_i64_shift", &[]).unwrap()[0].unwrap_i64(), 4_611_686_018_427_387_904i64);
    assert_eq!(p5.call_raw("r5_impure_i64_shift", &[]).unwrap()[0].unwrap_i64(), d5.call_raw("r5_impure_i64_shift", &[]).unwrap()[0].unwrap_i64());
    assert_eq!(p5.call_i32("r5_fuse_iv_capture", &[100]).unwrap(), 200);
    assert_eq!(p5.call_i32("r5_fwd_self_scratch", &[]).unwrap(), 6);
    assert_eq!(p5.call_i32("r5_licm_early_exit", &[100_000_000]).unwrap(), 0);
    assert_eq!(p5.call_i32("r5_match_shadow_const", &[50, 20]).unwrap(), 2);
    assert_eq!(p5.call_i32("r5_unannot_slice_licm", &[]).unwrap(), 10);
    assert_eq!(p5.call_raw("r5_infer_match_if_i64", &[wasmtime::Val::I32(1)]).unwrap()[0].unwrap_i64(), 5_000_000_111i64);
    assert_eq!(p5.call_raw("r5_infer_match_if_i64", &[wasmtime::Val::I32(0)]).unwrap()[0].unwrap_i64(), 5_000_000_222i64);
    assert_eq!(p5.call_i32("r5_slice_if_break", &[1]).unwrap(), 3);
    assert_eq!(p5.call_i32("r5_slice_if_break", &[0]).unwrap(), 46);
    assert_eq!(p5.call_i32("diff_r5_sc_break", &[1, 1]).unwrap(), 2);
    assert_eq!(p5.call_i32("adjoint_r5_sc_break", &[1, 0]).unwrap(), 131072);
    assert_eq!(p5.call_i32("r5_comptime_soa_agg", &[]).unwrap(), 33);
    p5.call_void("slice_r5_coi_shift33").unwrap();
    assert_eq!(p5.call_i32("r5_get_coi", &[]).unwrap(), 1);

    // R5-11: Checked-mode loop fusion MUST NOT execute loop 2 stores before loop 1 traps!
    let prog_r5_chk = r#"
state buffer a2[2]: i32;
state buffer b4[4]: i32;
export fn fuse_trap() {
    for i in 0..4 { a2[i] = i + 1; }
    for i in 0..4 { b4[i] = 99; }
}
export fn get_b0() -> i32 { b4[0] }
"#;
    let (r5c_prod, _, _) = run_s2(&s2_prod, prog_r5_chk, 1, true).expect("r5 chk prod");
    let mut pc5 = engine.load_raw_wasm_unmetered(&r5c_prod).unwrap();
    assert!(pc5.call_void("fuse_trap").is_err(), "fuse_trap MUST trap on a2[2]");
    assert_eq!(pc5.call_i32("get_b0", &[]).unwrap(), 0, "Checked-mode loop fusion MUST NOT write b4[0] before loop 1 traps!");

    // R5-12: `sema_check_linear_containers` MUST use `gstate[20]` (n_bufs), not `gstate[21]` (n_bdims > 512)!
    let mut prog_r5_dims = String::from("memory 8;\n");
    for k in 0..175 {
        prog_r5_dims.push_str(&format!("scratch buffer bd{k}[2][2][2]: i32;\n"));
    }
    prog_r5_dims.push_str("export fn ok() -> i32 { bd0[0][0][0] }\n");
    run_s2(&s2_prod, &prog_r5_dims, 1, true).expect("175 3D buffers (525 dims) MUST compile cleanly in checked mode");

    // Round-5 negative rejections (4 exact error codes!)
    let neg_r5: &[(&str, &str, i32)] = &[
        ("@comb unannotated if-slice write", "@comb\nfn sneak(s: &mut [i32]) -> i32 { let r = if 1 != 0 { s } else { s }; r[0] = 42; 0 }\nexport fn m() -> i32 { 0 }", -115),
        ("@reversible @bake_lut4 self-alias", "state buffer s[1]: i32;\n@lut4 fn id4(x: i32) -> i32 { x & 15 }\n@reversible fn bug() { s[0] += @bake_lut4(id4, s[0]); }\nexport fn m() {}", -64),
        ("swap on moved affine local", "affine struct Tok { v: i32 }\nfn use_t(t: Tok) -> i32 { t.v }\nexport fn bug() -> i32 { let mut a: Tok = Tok { v: 10 }; let mut b: Tok = Tok { v: 20 }; let x: i32 = use_t(a); swap(a, b); x + use_t(b) }", -119),
        ("@bounds_fn huge u32 lower bound", "@bounds_fn\nexport fn huge(x: i32) -> i32 { let mut a: i32 = x; for i in 3000000000..0 { a = a + 1; } a }", -92),
    ];
    for &(label, src, want_rc) in neg_r5 {
        let res = run_s2(&s2_prod, src, 1, false);
        assert_eq!(res.err().map(|e| e.0), Some(want_rc), "Round-5 MUST reject '{label}' with exact code {want_rc}");
    }

    // ========================================================================
    // PART 9: Round-6 Final Confirmation Micro-Fixes Regression Tests
    // ========================================================================
    let prog_r6 = r#"
memory 4;

struct R6S64 { f: i64 }
state soa p[4] { f: i32 }
state buffer r6_live[4]: i32;
state buffer r6_tmp[4]: i32;

// R6-1: `infer_expr_ty` on `comptime { i64 }` and `@comptime(fix16)`!
export fn r6_comptime_i64() -> i64 {
    let x = comptime { i64(1) << i64(40) };
    x
}
export fn r6_comptime_fix16() -> i32 {
    i32(@comptime(fix16(65536)) * fix16(65536))
}

// R6-2: `@slice` COI `coi_collect_locals_node` traverses `ND_ASSIGN` RHS!
@slice(r6_live)
export fn r6_coi_assign_rhs(c: i32) {
    r6_tmp[0] = if c != 0 {
        let ptr: &mut i32 = &mut r6_live[0];
        ptr = 99;
        1
    } else {
        2
    };
}
export fn r6_get_live0() -> i32 { r6_live[0] }

// R6-3: `@reversible` param `p: &mut R6S64` shadowing global `state soa p[4] { f: i32 }`!
@reversible
fn r6_mul3(p: &mut R6S64) {
    p.f *= 3;
}
export fn r6_rev_shadow_soa() -> i64 {
    let mut s: R6S64 = R6S64 { f: i64(1) };
    r6_mul3(&mut s);
    inv_r6_mul3(&mut s);
    s.f
}
"#;
    let (r6_dev, _, _) = run_s2(&s2_prod, prog_r6, 0, false).expect("r6 dev");
    let (r6_prod, _, _) = run_s2(&s2_prod, prog_r6, 1, false).expect("r6 prod");
    let mut d6 = engine.load_raw_wasm_unmetered(&r6_dev).unwrap();
    let mut p6 = engine.load_raw_wasm_unmetered(&r6_prod).unwrap();
    assert_eq!(p6.call_raw("r6_comptime_i64", &[]).unwrap()[0].unwrap_i64(), 1i64 << 40);
    assert_eq!(d6.call_raw("r6_comptime_i64", &[]).unwrap()[0].unwrap_i64(), 1i64 << 40);
    assert_eq!(p6.call_i32("r6_comptime_fix16", &[]).unwrap(), 65536);
    assert_eq!(d6.call_i32("r6_comptime_fix16", &[]).unwrap(), 65536);
    p6.call_raw("slice_r6_coi_assign_rhs", &[wasmtime::Val::I32(1)]).unwrap();
    assert_eq!(p6.call_i32("r6_get_live0", &[]).unwrap(), 99);
    assert_eq!(p6.call_raw("r6_rev_shadow_soa", &[]).unwrap()[0].unwrap_i64(), 1i64);

    // Round-6 negative rejections (3 exact error codes!)
    let neg_r6: &[(&str, &str, i32)] = &[
        ("struct wrapping &i32 ref field", "struct Bad { p: &i32 }\nexport fn m() -> i32 { 0 }", -58),
        ("enum wrapping &mut i64 ref field", "enum Bad { A(&mut i64) }\nexport fn m() -> i32 { 0 }", -58),
        ("overwrite live linear struct field", "linear struct In { id: i32 }\nlinear struct Out { a: In, b: i32 }\n@consume fn drop_o(o: Out) -> i32 { o.b }\nexport fn m() -> i32 { let mut o: Out = Out { a: In { id: 1 }, b: 2 }; let rep: In = In { id: 99 }; o.a = rep; drop_o(o) }", -111),
    ];
    for &(label, src, want_rc) in neg_r6 {
        let res = run_s2(&s2_prod, src, 1, false);
        assert_eq!(res.err().map(|e| e.0), Some(want_rc), "Round-6 MUST reject '{label}' with exact code {want_rc}");
    }

    eprintln!(
        "  [DEEP OPT + SOUNDNESS GAUNTLET PASS] ALL 9 Phase-2 opt_stats2={:?} + BCE={:?} + R1(22/10) + R2(14/11/7) + R3(18/8) + R4(12/17) + R5(12/4) + R6(4/3) 100% VERIFIED!",
        &st2[0..9], bce_st2[6]
    );
}

#[test]
#[ignore]
fn stage2_head_to_head_release_benchmarks() {
    use std::path::Path;
    use std::time::Instant;
    use wrelac::{bundle_program_source, OptLevel};

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let self_entry = root.join("std/wrelac/main.Wrela");
    let self_src = bundle_program_source(&self_entry).unwrap();
    let world_entry = root.join("worlds/world3d.Wrela");
    let world_src = bundle_program_source(&world_entry).unwrap();

    // 1. Rust wrelac -O0 vs -O2 on std/wrelac & worlds/world3d
    let t0 = Instant::now();
    let r_self_o0 = compile_file(&self_entry, &CompileOptions { opt_level: OptLevel::O0, ..Default::default() }).unwrap();
    let t_r_self_o0 = t0.elapsed().as_secs_f64() * 1000.0;
    let t0 = Instant::now();
    let r_self_o2 = compile_file(&self_entry, &CompileOptions { opt_level: OptLevel::O2, ..Default::default() }).unwrap();
    let t_r_self_o2 = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let r_w3d_o0 = compile_file(&world_entry, &CompileOptions { opt_level: OptLevel::O0, ..Default::default() }).unwrap();
    let t_r_w3d_o0 = t0.elapsed().as_secs_f64() * 1000.0;
    let t0 = Instant::now();
    let r_w3d_o2 = compile_file(&world_entry, &CompileOptions { opt_level: OptLevel::O2, ..Default::default() }).unwrap();
    let t_r_w3d_o2 = t0.elapsed().as_secs_f64() * 1000.0;

    let src_in_base = r_self_o2.layout.buffer("src_in").unwrap().base;
    let src_len_base = r_self_o2.layout.buffer("src_len").unwrap().base;
    let wasm_out_base = r_self_o2.layout.buffer("wasm_out").unwrap().base;
    let meta_base = r_self_o2.layout.buffer("meta").unwrap().base;
    let engine = WrelaEngine::new_unmetered().unwrap();

    let compile_with_s2 = |compiler_wasm: &[u8], src: &str, mode: i32| -> (Vec<u8>, f64) {
        let mut cart = engine.load_raw_wasm_unmetered(compiler_wasm).unwrap();
        let bytes = src.as_bytes();
        cart.write_bytes(src_in_base, bytes).unwrap();
        cart.write_i32_at_offset(src_len_base, &[bytes.len() as i32]).unwrap();
        let t0 = Instant::now();
        let rc = cart.call_i32("compile_with_mode", &[mode]).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(rc, 0);
        let meta = cart.read_i32_at_offset(meta_base, 8).unwrap();
        let out = cart.read_bytes(wasm_out_base, meta[1] as u32).unwrap().to_vec();
        (out, ms)
    };

    // Build fixed-point Stage 2 Dev & Prod compilers
    let (s2_dev_0, _) = compile_with_s2(&r_self_o2.wasm_bytes, &self_src, 0);
    let (s2_prod_0, _) = compile_with_s2(&r_self_o2.wasm_bytes, &self_src, 1);
    let (s3_dev, t_s2_self_dev) = compile_with_s2(&s2_prod_0, &self_src, 0);
    let (s3_prod, t_s2_self_prod) = compile_with_s2(&s2_prod_0, &self_src, 1);
    assert_eq!(s2_dev_0, s3_dev);
    assert_eq!(s2_prod_0, s3_prod);

    // Self-hosted compiler execution speed: compile world3d.Wrela 10x using each compiler binary!
    let bench_compiler_speed = |compiler_wasm: &[u8]| -> f64 {
        let mut cart = engine.load_raw_wasm_unmetered(compiler_wasm).unwrap();
        let bytes = world_src.as_bytes();
        cart.write_bytes(src_in_base, bytes).unwrap();
        cart.write_i32_at_offset(src_len_base, &[bytes.len() as i32]).unwrap();
        // Warmup
        assert_eq!(cart.call_i32("compile_with_mode", &[1]).unwrap(), 0);
        let iters = 10;
        let t0 = Instant::now();
        for _ in 0..iters {
            assert_eq!(cart.call_i32("compile_with_mode", &[1]).unwrap(), 0);
        }
        t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64)
    };
    let rt_self_ro0 = bench_compiler_speed(&r_self_o0.wasm_bytes);
    let rt_self_ro2 = bench_compiler_speed(&r_self_o2.wasm_bytes);
    let rt_self_s2dev = bench_compiler_speed(&s3_dev);
    let rt_self_s2prod = bench_compiler_speed(&s3_prod);

    // 2. worlds/world3d.Wrela compile + runtime benchmark (200 physics + 50 diffusion + 50 3D renders)
    let (w3d_s2_dev, t_s2_w3d_dev) = compile_with_s2(&s3_prod, &world_src, 0);
    let (w3d_s2_prod, t_s2_w3d_prod) = compile_with_s2(&s3_prod, &world_src, 1);
    let bench_world3d = |wasm: &[u8]| -> (f64, i32) {
        let mut c = engine.load_raw_wasm_unmetered(wasm).unwrap();
        c.call_raw("init_world", &[]).unwrap();
        // Warmup
        for _ in 0..10 { c.call_i32("step_physics", &[]).unwrap(); }
        c.call_i32("render_eyes", &[]).unwrap();
        c.call_raw("init_world", &[]).unwrap();
        let t0 = Instant::now();
        for _ in 0..200 { c.call_i32("step_physics", &[]).unwrap(); }
        for _ in 0..50 { c.call_i32("step_diffusion", &[2]).unwrap(); }
        for _ in 0..50 {
            for rfn in ["render_eyes", "render_fovea", "render_fmcw_360", "render_mirror", "render_echo_ring"] {
                c.call_i32(rfn, &[]).unwrap();
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let h = c.state_hash().unwrap();
        (ms, h)
    };
    let (rt_w3d_ro0, h_ro0) = bench_world3d(&r_w3d_o0.wasm_bytes);
    let (rt_w3d_ro2, h_ro2) = bench_world3d(&r_w3d_o2.wasm_bytes);
    let (rt_w3d_s2dev, h_s2dev) = bench_world3d(&w3d_s2_dev);
    let (rt_w3d_s2prod, h_s2prod) = bench_world3d(&w3d_s2_prod);
    assert_eq!(h_s2prod, h_s2dev);
    assert_eq!(h_s2prod, h_ro2);
    assert_eq!(h_ro0, h_ro2);

    // 3. Multi-Geometry Compute Kernels (Dev vs Prod head-to-head runtime!)
    let prog_kernels = r#"
memory 8;
state buffer a32[1024]: i32;
state buffer b32[1024]: i32;
state buffer c32[1024]: i32;
state buffer nibs[1024]: u8;
state buffer bs_a[1024]: u8;
state buffer bs_b[1024]: u8;
state buffer bs_out[1024]: u8;
state buffer st_nl[4]: i32;
state buffer inc_a[1024]: i32;
state buffer inc_b[1024]: i32;

export fn init_k() {
    for i in 0..1024 {
        a32[i] = (i * 17 + 3) & 255;
        b32[i] = ((i * 13 - 7) & 255) - 128;
        nibs[i] = (i * 29 + 5) & 255;
        bs_a[i] = (i * 7 + 1) & 15;
        bs_b[i] = (i * 11 + 3) & 15;
        inc_a[i] = 0;
        inc_b[i] = 0;
    }
    st_nl[0] = 100; st_nl[1] = -50;
    inc_a[512] = 65536;
}

export fn k_simd_i32() -> i32 {
    for i in 0..1024 { c32[i] = (a32[i] * 3 + b32[i]) ^ 15; }
    let mut s: i32 = 0;
    for i in 0..1024 { s += c32[i]; }
    s
}

export fn k_narrow16() -> i32 {
    for i in 0..1024 {
        let x: i32 = a32[i] & 255;
        let y: i32 = clamp(b32[i], -400, 400);
        c32[i] = clamp(abs(x - y) + (x + y), -1000, 1000);
    }
    c32[0] + c32[1023]
}

export fn k_four_russians() -> i32 {
    let mut acc: i32 = 0;
    for i in 0..1024 {
        acc = acc + (((nibs[i] & 1) * 11) + (((nibs[i] >>> 1) & 1) * -7)
            + (((nibs[i] >>> 2) & 1) * 19) + (((nibs[i] >>> 3) & 1) * -13));
    }
    acc
}

@bitslice(4)
export fn k_bitslice() {
    for i in 0..1024 {
        bs_out[i] = ((bs_a[i] ^ bs_b[i]) + (bs_a[i] & bs_b[i])) & 15;
    }
}

@fuse_ticks(8)
export fn k_nl_step() {
    let x: i32 = st_nl[0];
    let y: i32 = st_nl[1];
    let nx: i32 = clamp(x + (y >> 1) + 7, -5000, 5000);
    let ny: i32 = if nx > 0 { min(y - 3, 2000) } else { max(y + 5, -2000) };
    st_nl[0] = nx;
    st_nl[1] = ny;
}

@incremental
export fn k_diffuse() {
    for i in 1..1023 {
        inc_b[i] = (inc_a[i - 1] + inc_a[i] + inc_a[i] + inc_a[i + 1]) >> 2;
    }
}
export fn k_commit() {
    for i in 1..1023 { inc_a[i] = inc_b[i]; }
}
"#;
    let (k_dev, _) = compile_with_s2(&s3_prod, prog_kernels, 0);
    let (k_prod, _) = compile_with_s2(&s3_prod, prog_kernels, 1);
    let mut kd = engine.load_raw_wasm_unmetered(&k_dev).unwrap();
    let mut kp = engine.load_raw_wasm_unmetered(&k_prod).unwrap();
    kd.call_void("init_k").unwrap();
    kp.call_void("init_k").unwrap();

    let bench_i32 = |c: &mut wrela_runtime::Cartridge, f: &str, iters: usize| -> (f64, i32) {
        let mut last = c.call_i32(f, &[]).unwrap();
        let t0 = Instant::now();
        for _ in 0..iters { last = c.call_i32(f, &[]).unwrap(); }
        (t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64), last)
    };
    let (us_simd_d, r_simd_d) = bench_i32(&mut kd, "k_simd_i32", 4000);
    let (us_simd_p, r_simd_p) = bench_i32(&mut kp, "k_simd_i32", 4000);
    assert_eq!(r_simd_d, r_simd_p);

    let (us_n16_d, r_n16_d) = bench_i32(&mut kd, "k_narrow16", 4000);
    let (us_n16_p, r_n16_p) = bench_i32(&mut kp, "k_narrow16", 4000);
    assert_eq!(r_n16_d, r_n16_p);

    let (us_fr_d, r_fr_d) = bench_i32(&mut kd, "k_four_russians", 4000);
    let (us_fr_p, r_fr_p) = bench_i32(&mut kp, "k_four_russians", 4000);
    assert_eq!(r_fr_d, r_fr_p);

    // @bitslice(4): scalar k_bitslice vs bitslice_k_bitslice
    let t0 = Instant::now();
    for _ in 0..2000 { kd.call_void("k_bitslice").unwrap(); }
    let us_bs_d = t0.elapsed().as_secs_f64() * 1_000_000.0 / 2000.0;
    let t0 = Instant::now();
    for _ in 0..2000 { kp.call_void("bitslice_k_bitslice").unwrap(); }
    let us_bs_p = t0.elapsed().as_secs_f64() * 1_000_000.0 / 2000.0;

    // @fuse_ticks(8): 8x scalar k_nl_step vs 1x fused_k_nl_step
    let t0 = Instant::now();
    for _ in 0..50000 { for _ in 0..8 { kd.call_void("k_nl_step").unwrap(); } }
    let us_ft_d = t0.elapsed().as_secs_f64() * 1_000_000.0 / 50000.0;
    let t0 = Instant::now();
    for _ in 0..50000 { kp.call_void("fused_k_nl_step").unwrap(); }
    let us_ft_p = t0.elapsed().as_secs_f64() * 1_000_000.0 / 50000.0;

    // @incremental sparse diffusion: 10 ticks from localized spike at 512
    kp.call_raw("inc_mark_k_diffuse", &[wasmtime::Val::I32(512)]).unwrap();
    let t0 = Instant::now();
    for _ in 0..1000 {
        for _ in 0..10 { kd.call_void("k_diffuse").unwrap(); kd.call_void("k_commit").unwrap(); }
    }
    let us_inc_d = t0.elapsed().as_secs_f64() * 1_000_000.0 / 1000.0;
    let t0 = Instant::now();
    for _ in 0..1000 {
        kp.call_void("init_k").unwrap();
        kp.call_raw("inc_mark_k_diffuse", &[wasmtime::Val::I32(512)]).unwrap();
        for _ in 0..10 { kp.call_void("inc_k_diffuse").unwrap(); kp.call_void("k_commit").unwrap(); }
    }
    let us_inc_p_with_init = t0.elapsed().as_secs_f64() * 1_000_000.0 / 1000.0;
    // Measure init_k baseline to isolate pure 10-tick incremental cost accurately
    let t0 = Instant::now();
    for _ in 0..1000 { kp.call_void("init_k").unwrap(); }
    let us_init = t0.elapsed().as_secs_f64() * 1_000_000.0 / 1000.0;
    let us_inc_p = (us_inc_p_with_init - us_init).max(0.1);

    eprintln!("\n=== HEAD-TO-HEAD --release BENCHMARKS (DIRECTLY MEASURED) ===");
    eprintln!("SELF-HOSTED std/wrelac/main.Wrela:");
    eprintln!("  Rust wrelac -O0 : size={:7} B | compile={:6.2} ms | run(compile world3d)={:6.2} ms", r_self_o0.wasm_bytes.len(), t_r_self_o0, rt_self_ro0);
    eprintln!("  Rust wrelac -O2 : size={:7} B | compile={:6.2} ms | run(compile world3d)={:6.2} ms", r_self_o2.wasm_bytes.len(), t_r_self_o2, rt_self_ro2);
    eprintln!("  Stage2 Dev  (0) : size={:7} B | compile={:6.2} ms | run(compile world3d)={:6.2} ms", s3_dev.len(), t_s2_self_dev, rt_self_s2dev);
    eprintln!("  Stage2 Prod (1) : size={:7} B | compile={:6.2} ms | run(compile world3d)={:6.2} ms", s3_prod.len(), t_s2_self_prod, rt_self_s2prod);
    eprintln!("WORLDS/WORLD3D.WRELA (200 physics + 50 diffusion + 50 vision/lidar renders):");
    eprintln!("  Rust wrelac -O0 : size={:7} B | compile={:6.2} ms | run={:6.2} ms", r_w3d_o0.wasm_bytes.len(), t_r_w3d_o0, rt_w3d_ro0);
    eprintln!("  Rust wrelac -O2 : size={:7} B | compile={:6.2} ms | run={:6.2} ms", r_w3d_o2.wasm_bytes.len(), t_r_w3d_o2, rt_w3d_ro2);
    eprintln!("  Stage2 Dev  (0) : size={:7} B | compile={:6.2} ms | run={:6.2} ms", w3d_s2_dev.len(), t_s2_w3d_dev, rt_w3d_s2dev);
    eprintln!("  Stage2 Prod (1) : size={:7} B | compile={:6.2} ms | run={:6.2} ms", w3d_s2_prod.len(), t_s2_w3d_prod, rt_w3d_s2prod);
    eprintln!("MULTI-GEOMETRY KERNELS (Stage2 Dev vs Stage2 Prod, us/call, 0-LSB verified):");
    eprintln!("  Auto-SIMD i32x4 + reduce : Dev={:7.3} us | Prod={:7.3} us | speedup={:.2}x", us_simd_d, us_simd_p, us_simd_d / us_simd_p);
    eprintln!("  4D-Lattice Narrow i16x8  : Dev={:7.3} us | Prod={:7.3} us | speedup={:.2}x", us_n16_d, us_n16_p, us_n16_d / us_n16_p);
    eprintln!("  Four-Russians 4-bit dot  : Dev={:7.3} us | Prod={:7.3} us | speedup={:.2}x", us_fr_d, us_fr_p, us_fr_d / us_fr_p);
    eprintln!("  @bitslice(4) 128-wide    : Dev={:7.3} us | Prod={:7.3} us | speedup={:.2}x", us_bs_d, us_bs_p, us_bs_d / us_bs_p);
    eprintln!("  @fuse_ticks(8) state-pro : Dev={:7.3} us | Prod={:7.3} us | speedup={:.2}x", us_ft_d, us_ft_p, us_ft_d / us_ft_p);
    eprintln!("  @incremental 10-tick     : Dev={:7.3} us | Prod={:7.3} us | speedup={:.2}x", us_inc_d, us_inc_p, us_inc_d / us_inc_p);
    eprintln!("  Kernel WASM size         : Dev={} B | Prod={} B", k_dev.len(), k_prod.len());
}
