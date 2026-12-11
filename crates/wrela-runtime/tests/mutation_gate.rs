//! Mutation gate: inject known IR-level bugs into a cloned module, emit wasm,
//! and require the detection stack used by the DST (IR verifier, opcode
//! auditor, wasmtime load, and differential execution vs the unmutated
//! baseline) to kill every mutant.
//!
//! This measures detector sensitivity directly. A mutant that passes the
//! verifier and auditor but computes a different answer is killed by the
//! differential check against baseline outputs (interpreter + wasm).

use wasmtime::Val;
use wrelac::ir::{Interpreter, IrBinOp, IrBlock, IrFunc, IrModule, IrOp, RtVal};
use wrelac::parser::parse_source;
use wrelac::{compile_ir_module, compile_source, lower_to_ir, CompileOptions, OptLevel};
use wrela_runtime::WrelaEngine;

const PROG: &str = "
@pure export fn entry(a: i32, b: i32) -> i32 {
    let t: i32 = (a + 7) * (b - 3);
    let u: i32 = t ^ (a << 2);
    if a == b { u + 100 } else { u - 17 }
}
";

const INPUTS: [(i32, i32); 5] = [(3, 4), (10, 20), (-5, 7), (0, 0), (100, -100)];

fn walk_ops_mut<F: FnMut(&mut IrOp)>(blk: &mut IrBlock, counter: &mut usize, target: usize, f: &mut F) -> bool {
    for op in &mut blk.ops {
        let idx = *counter;
        *counter += 1;
        if idx == target {
            f(op);
            return true;
        }
        let done = match op {
            IrOp::If { then_blk, else_blk, .. } => {
                walk_ops_mut(then_blk, counter, target, f) || walk_ops_mut(else_blk, counter, target, f)
            }
            IrOp::While { cond_blk, body, .. } => {
                walk_ops_mut(cond_blk, counter, target, f) || walk_ops_mut(body, counter, target, f)
            }
            IrOp::For { body, .. } => walk_ops_mut(body, counter, target, f),
            _ => false,
        };
        if done {
            return true;
        }
    }
    false
}

fn apply_mutation<F: FnMut(&mut IrOp)>(ir: &mut IrModule, target: usize, f: &mut F) -> bool {
    let mut counter = 0usize;
    for fun in &mut ir.funcs {
        if walk_ops_mut(&mut fun.body, &mut counter, target, &mut *f) {
            return true;
        }
    }
    false
}

fn swap_op(op: IrBinOp) -> Option<IrBinOp> {
    Some(match op {
        IrBinOp::Add => IrBinOp::Sub,
        IrBinOp::Sub => IrBinOp::Add,
        IrBinOp::Mul => IrBinOp::Add,
        IrBinOp::Eq => IrBinOp::Ne,
        IrBinOp::Ne => IrBinOp::Eq,
        IrBinOp::Shl => IrBinOp::ShrS,
        IrBinOp::And => IrBinOp::Or,
        IrBinOp::Or => IrBinOp::And,
        IrBinOp::Xor => IrBinOp::And,
        _ => return None,
    })
}

fn collect_sites(fun: &IrFunc) -> Vec<(usize, String)> {
    // Ordinal every op (including nested blocks) in the entry function.
    fn count_ops(blk: &IrBlock, out: &mut Vec<String>) {
        for op in &blk.ops {
            out.push(format!("{op:?}"));
            match op {
                IrOp::If { then_blk, else_blk, .. } => {
                    count_ops(then_blk, out);
                    count_ops(else_blk, out);
                }
                IrOp::While { cond_blk, body, .. } => {
                    count_ops(cond_blk, out);
                    count_ops(body, out);
                }
                IrOp::For { body, .. } => count_ops(body, out),
                _ => {}
            }
        }
    }
    let mut names = Vec::new();
    count_ops(&fun.body, &mut names);
    names.into_iter().enumerate().collect()
}

#[test]
fn ir_mutants_are_all_killed_by_verifier_audit_or_differential() {
    let opts_o0 = CompileOptions {
        opt_level: OptLevel::O0,
        bounds_checked: true,
        run_audit: true,
        ..CompileOptions::default()
    };
    let prog = parse_source(PROG, "mut.Wrela").expect("parse entry program");
    let (base_ir, _) = lower_to_ir(&prog, &opts_o0).expect("lower entry program");

    // Baseline must agree: Tier-0 interpreter == emitted wasm, per input.
    let baseline_wasm = compile_ir_module(base_ir.clone(), &opts_o0).expect("compile baseline IR");
    let engine = WrelaEngine::new_unmetered().expect("engine");
    let mut base_cart = engine
        .load_compiled_unmetered(&baseline_wasm)
        .expect("load baseline wasm");
    let mut interp = Interpreter::new(&base_ir);
    let mut baseline_out: Vec<i32> = Vec::new();
    for &(a, b) in &INPUTS {
        let via_interp = interp
            .call(&base_ir, "entry", &[RtVal::I32(a), RtVal::I32(b)])
            .expect("interpreter baseline run")
            .as_i32();
        let res = base_cart
            .call_raw("entry", &[Val::I32(a), Val::I32(b)])
            .expect("wasm baseline run");
        let via_wasm = match res.first() {
            Some(Val::I32(v)) => *v,
            other => panic!("baseline entry returned unexpected {other:?}"),
        };
        assert_eq!(via_interp, via_wasm, "interpreter/wasm baseline disagree at ({a},{b})");
        baseline_out.push(via_wasm);
    }

    let entry_fid = base_ir.fn_by_name("entry").expect("entry fn");
    let entry_fun = &base_ir.funcs[entry_fid.0 as usize];
    let sites = collect_sites(entry_fun);

    let mut total = 0usize;
    let mut killed = 0usize;
    let mut survivors: Vec<String> = Vec::new();

    for (idx, op_name) in &sites {
        // Mutant kind 1: bump a constant by one.
        if op_name.starts_with("ConstI32") {
            total += 1;
            let mut mutant = base_ir.clone();
            let applied = apply_mutation(&mut mutant, *idx, &mut |op: &mut IrOp| {
                if let IrOp::ConstI32(_, v) = op {
                    *v += 1;
                }
            });
            assert!(applied, "constant mutant site {idx} not applied");
            if mutant_killed(&engine, mutant, &baseline_out) {
                killed += 1;
            } else {
                survivors.push(format!("const+1 at op {idx}: {op_name}"));
            }
        }
        // Mutant kind 2: swap a binary operator for a confusable one.
        if let Some(new_op) = op_name
            .strip_prefix("Binary(")
            .and_then(|s| s.split(',').nth(1))
            .and_then(|tok| {
                let tok = tok.trim();
                [
                    IrBinOp::Add, IrBinOp::Sub, IrBinOp::Mul, IrBinOp::Eq, IrBinOp::Ne,
                    IrBinOp::Shl, IrBinOp::And, IrBinOp::Or, IrBinOp::Xor,
                ]
                .iter()
                .find(|o| format!("{o:?}") == tok)
                .copied()
            })
            .and_then(swap_op)
        {
            total += 1;
            let mut mutant = base_ir.clone();
            let applied = apply_mutation(&mut mutant, *idx, &mut |op: &mut IrOp| {
                if let IrOp::Binary(_, cur, _, _) = op {
                    *cur = new_op;
                }
            });
            assert!(applied, "operator mutant site {idx} not applied");
            if mutant_killed(&engine, mutant, &baseline_out) {
                killed += 1;
            } else {
                survivors.push(format!("op swap to {new_op:?} at op {idx}: {op_name}"));
            }
        }
    }

    assert!(total >= 6, "expected at least 6 mutants, generated {total}");
    assert!(
        survivors.is_empty(),
        "mutation score {killed}/{total}; survivors:\n{}",
        survivors.join("\n")
    );
    eprintln!("[MUTATION GATE PASS] {killed}/{total} IR mutants killed");
}

fn mutant_killed(engine: &WrelaEngine, mutant: IrModule, baseline_out: &[i32]) -> bool {
    let opts = CompileOptions {
        opt_level: OptLevel::O0,
        bounds_checked: true,
        run_audit: true,
        ..CompileOptions::default()
    };
    let compiled = match compile_ir_module(mutant, &opts) {
        Ok(c) => c,
        Err(_) => return true, // IR verifier rejected the mutant.
    };
    if let Some(rep) = &compiled.audit {
        if !rep.is_compliant() {
            return true; // Opcode auditor rejected the mutant.
        }
    }
    let mut cart = match engine.load_compiled_unmetered(&compiled) {
        Ok(c) => c,
        Err(_) => return true, // wasmtime rejected the mutant.
    };
    for (i, &(a, b)) in INPUTS.iter().enumerate() {
        match cart.call_raw("entry", &[Val::I32(a), Val::I32(b)]) {
            Ok(res) => match res.first() {
                Some(Val::I32(v)) if *v == baseline_out[i] => {}
                _ => return true, // Differential mismatch: mutant killed.
            },
            Err(_) => return true, // Trap where baseline computed: killed.
        }
    }
    false // Same answers on every input: survivor.
}

#[test]
fn wasm_constant_byte_flip_is_caught() {
    let opts = CompileOptions {
        opt_level: OptLevel::O0,
        bounds_checked: true,
        run_audit: false,
        ..CompileOptions::default()
    };
    let compiled = compile_source(PROG, "mut.Wrela", &opts).expect("compile baseline source");
    let engine = WrelaEngine::new_unmetered().expect("engine");
    let mut base = engine
        .load_compiled_unmetered(&compiled)
        .expect("load baseline");
    let mut baseline = Vec::new();
    for &(a, b) in &INPUTS {
        let res = base
            .call_raw("entry", &[Val::I32(a), Val::I32(b)])
            .expect("baseline run");
        baseline.push(match res.first() {
            Some(Val::I32(v)) => *v,
            other => panic!("unexpected baseline result {other:?}"),
        });
    }

    // i32.const 7 encodes as [0x41, 0x07]. Flip the immediate wherever it
    // occurs; at least the live occurrence must change behavior or be rejected.
    let needle = [0x41u8, 0x07u8];
    let mut tried = 0usize;
    let mut caught = 0usize;
    for off in 0..compiled.wasm_bytes.len().saturating_sub(1) {
        if compiled.wasm_bytes[off..off + 2] == needle {
            tried += 1;
            let mut bytes = compiled.wasm_bytes.clone();
            bytes[off + 1] = 0x08;
            let killed = match engine.load_raw_wasm_unmetered(&bytes) {
                Ok(mut cart) => {
                    let mut differs = false;
                    for (i, &(a, b)) in INPUTS.iter().enumerate() {
                        match cart.call_raw("entry", &[Val::I32(a), Val::I32(b)]) {
                            Ok(res) => {
                                if matches!(res.first(), Some(Val::I32(v)) if *v != baseline[i]) {
                                    differs = true;
                                }
                            }
                            Err(_) => differs = true,
                        }
                    }
                    differs
                }
                Err(_) => true,
            };
            if killed {
                caught += 1;
            }
        }
    }
    assert!(tried >= 1, "i32.const 7 not found in emitted wasm");
    assert!(caught >= 1, "no wasm constant flip was caught ({caught}/{tried})");
    eprintln!("[MUTATION GATE PASS] wasm constant flips caught {caught}/{tried}");
}
