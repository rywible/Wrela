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
