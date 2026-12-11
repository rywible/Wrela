use std::collections::HashMap;
use std::path::PathBuf;

use wasm_encoder::{
    CodeSection, ExportKind, ExportSection, Function, FunctionSection, ImportSection, Instruction,
    Module, TypeSection, ValType,
};
use wrelac::ast::BufferSegment;
use wrelac::audit::audit_wasm;
use wrelac::desugar::{magic_signed_i32, magic_unsigned_u32, mod_inv_u32, mod_inv_u64, MemoryLayout};
use wrelac::egraph::Profile;
use wrelac::{compile_file, compile_in_memory, compile_source, CompileOptions, OptLevel};

fn repo_path(rel: &str) -> PathBuf {
    // Relocation-safe runtime discovery: prefer walking up from CWD / exe before compile-time fallback.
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
fn compiles_and_audits_pure_kernels_with_egraph_reduction() {
    let opts = CompileOptions {
        profile: Profile::Cpu,
        ..CompileOptions::default()
    };
    let out = compile_file(&repo_path("examples/kernels.Wrela"), &opts)
        .expect("kernels.Wrela should compile cleanly");

    let rep = out.audit.expect("audit report missing");
    assert!(rep.is_compliant());
    assert_eq!(rep.forbidden_fp, 0);
    assert_eq!(rep.forbidden_div, 0);
    assert!(rep.imports.is_empty());

    let trilerp = out
        .pure_kernels
        .iter()
        .find(|k| k.name == "trilerp_3d")
        .expect("trilerp_3d missing");
    assert_eq!(trilerp.base_muls, 14);
    assert_eq!(trilerp.opt_muls, 7);

    let scale255 = out
        .pure_kernels
        .iter()
        .find(|k| k.name == "scale_255")
        .expect("scale_255 missing");
    assert_eq!(scale255.base_muls, 1);
    assert_eq!(scale255.opt_muls, 0);

    let diff_sq = out
        .pure_kernels
        .iter()
        .find(|k| k.name == "difference_of_squares")
        .expect("difference_of_squares missing");
    assert_eq!(diff_sq.base_muls, 2);
    assert_eq!(diff_sq.opt_muls, 1);
}

#[test]
fn compiles_and_audits_all_example_programs() {
    let examples = [
        "examples/kernels.Wrela",
        "examples/linear_and_reversible.Wrela",
        "examples/lifting53_demo.Wrela",
        "examples/spectral8_demo.Wrela",
        "examples/slices_and_simd_opt.Wrela",
        "examples/wrapping_math_and_bijections.Wrela",
        "examples/cartridge_segments.Wrela",
    ];
    for ex in examples {
        for profile in [Profile::Cpu, Profile::NoMul, Profile::Tiny] {
            let opts = CompileOptions {
                profile,
                ..CompileOptions::default()
            };
            let out = compile_file(&repo_path(ex), &opts)
                .unwrap_or_else(|e| panic!("failed to compile {ex} ({profile:?}): {e}"));
            let rep = out.audit.expect("audit missing");
            assert!(
                rep.is_compliant(),
                "{ex} ({profile:?}) failed opcode audit: fp={} div={} imports={:?}",
                rep.forbidden_fp,
                rep.forbidden_div,
                rep.imports
            );
            assert!(out.wasm_bytes.len() > 8);
            assert_eq!(&out.wasm_bytes[0..4], b"\x00asm");
        }
    }
}

#[test]
fn rejects_float_literals_and_types() {
    let opts = CompileOptions::default();
    let err1 = compile_source("export fn f(x: i32) -> i32 { x + 1.5 }", "t1.Wrela", &opts)
        .expect_err("float literal must be rejected");
    assert!(err1.contains("floating-point literal"));

    let err2 = compile_source("export fn f(x: f32) -> i32 { 0 }", "t2.Wrela", &opts)
        .expect_err("f32 type must be rejected");
    assert!(err2.contains("floating-point type"));

    let err3 = compile_source("export fn f(x: f64) -> i32 { 0 }", "t3.Wrela", &opts)
        .expect_err("f64 type must be rejected");
    assert!(err3.contains("floating-point type"));
}

#[test]
fn rejects_division_and_remainder() {
    let opts = CompileOptions::default();
    let err1 = compile_source("export fn f(x: i32) -> i32 { x / 2 }", "div.Wrela", &opts)
        .expect_err("division must be rejected");
    assert!(err1.contains("division/remainder"));

    let err2 = compile_source("export fn f(x: i32) -> i32 { x % 2 }", "rem.Wrela", &opts)
        .expect_err("remainder must be rejected");
    assert!(err2.contains("division/remainder"));
}

#[test]
fn rejects_out_of_range_shift_widths() {
    let opts = CompileOptions::default();
    let src = "
        buffer b[1]: i32;
        export fn f(x: i32) -> i32 {
            b[0] = x << 32;
            b[0]
        }
    ";
    let err = compile_source(src, "shift.Wrela", &opts).expect_err("shift by 32 on i32 must fail");
    assert!(err.contains("WIDTH SAFETY ERROR"));
}

#[test]
fn rejects_linear_use_after_move_and_silent_drop() {
    let opts = CompileOptions::default();
    let double_move = "
        linear struct Tok { v: i32 }
        @consume inline fn drop_tok(t: Tok) -> i32 { t.v }
        export fn bad(x: i32) -> i32 {
            let t: Tok = Tok { v: x };
            let a: i32 = drop_tok(t);
            let b: i32 = drop_tok(t);
            a + b
        }
    ";
    let err1 = compile_source(double_move, "move.Wrela", &opts)
        .expect_err("double move of linear struct must fail");
    assert!(err1.contains("USE-AFTER-MOVE"));

    let silent_drop = "
        linear struct Tok { v: i32 }
        export fn bad(x: i32) -> i32 {
            let t: Tok = Tok { v: x };
            x + 1
        }
    ";
    let err2 = compile_source(silent_drop, "drop.Wrela", &opts)
        .expect_err("silent drop of linear struct must fail");
    assert!(err2.contains("LINEAR DROP VIOLATION"));
}

#[test]
fn rejects_aliased_mut_borrow_and_immutable_write() {
    let opts = CompileOptions::default();
    let alias_mut = "
        linear struct Pair { x: i32 }
        inline fn touch(a: &mut Pair, b: &mut Pair) { a.x = b.x; }
        @consume inline fn done(p: Pair) -> i32 { p.x }
        export fn bad(v: i32) -> i32 {
            let mut p: Pair = Pair { x: v };
            touch(&mut p, &mut p);
            done(p)
        }
    ";
    let err1 = compile_source(alias_mut, "alias.Wrela", &opts)
        .expect_err("aliased &mut borrow must fail");
    assert!(err1.contains("ALIASING"));

    let immut_write = "
        linear struct Pair { x: i32 }
        inline fn mutate_ro(a: &Pair) { a.x = 7; }
        @consume inline fn done(p: Pair) -> i32 { p.x }
        export fn bad(v: i32) -> i32 {
            let p: Pair = Pair { x: v };
            mutate_ro(&p);
            done(p)
        }
    ";
    let err2 = compile_source(immut_write, "immut.Wrela", &opts)
        .expect_err("mutating &T borrow must fail");
    assert!(err2.contains("IMMUTABLE") || err2.contains("read-only"));
}

#[test]
fn rejects_non_reversible_operations_in_reversible_fn() {
    let opts = CompileOptions::default();
    let assign_src = "
        buffer s[2]: i32;
        @reversible
        fn bad() {
            s[0] = s[1];
        }
    ";
    let err1 = compile_source(assign_src, "rev1.Wrela", &opts)
        .expect_err("overwrite assignment in @reversible must fail");
    assert!(err1.contains("REVERSIBILITY VIOLATION"));

    let self_xor = "
        buffer s[2]: i32;
        @reversible
        fn bad() {
            s[0] ^= s[0];
        }
    ";
    let err2 = compile_source(self_xor, "rev2.Wrela", &opts)
        .expect_err("self-referential ^= in @reversible must fail");
    assert!(err2.contains("REVERSIBILITY VIOLATION"));
}

#[test]
fn rejects_non_exhaustive_enum_match() {
    let opts = CompileOptions::default();
    let src = "
        enum Color { Red, Green, Blue }
        export fn bad(x: i32) -> i32 {
            let c: Color = Color::Red;
            match c {
                Color::Red => 1,
                Color::Green => 2,
            }
        }
    ";
    let err = compile_source(src, "match.Wrela", &opts)
        .expect_err("non-exhaustive match must fail");
    assert!(err.contains("EXHAUSTIVENESS"));
}

#[test]
fn auditor_detects_forbidden_fp_div_and_imports() {
    // Build a synthetic WASM binary containing `i32.div_s` and verify auditor rejects it.
    let mut m = Module::new();
    let mut types = TypeSection::new();
    types.ty().function(vec![ValType::I32, ValType::I32], vec![ValType::I32]);
    let mut funcs = FunctionSection::new();
    funcs.function(0);
    let mut exports = ExportSection::new();
    exports.export("bad_div", ExportKind::Func, 0);
    let mut code = CodeSection::new();
    let mut f = Function::new(vec![]);
    f.instruction(&Instruction::LocalGet(0));
    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::I32DivS);
    f.instruction(&Instruction::End);
    code.function(&f);
    m.section(&types);
    m.section(&funcs);
    m.section(&exports);
    m.section(&code);
    let rep_div = audit_wasm(&m.finish()).expect("valid wasm bytes");
    assert!(!rep_div.is_compliant());
    assert_eq!(rep_div.forbidden_div, 1);

    // Build a synthetic WASM binary with an `f32.add` instruction.
    let mut m2 = Module::new();
    let mut t2 = TypeSection::new();
    t2.ty().function(vec![ValType::F32, ValType::F32], vec![ValType::F32]);
    let mut f2s = FunctionSection::new();
    f2s.function(0);
    let mut c2 = CodeSection::new();
    let mut f2 = Function::new(vec![]);
    f2.instruction(&Instruction::LocalGet(0));
    f2.instruction(&Instruction::LocalGet(1));
    f2.instruction(&Instruction::F32Add);
    f2.instruction(&Instruction::End);
    c2.function(&f2);
    m2.section(&t2);
    m2.section(&f2s);
    m2.section(&c2);
    let rep_fp = audit_wasm(&m2.finish()).expect("valid wasm bytes");
    assert!(!rep_fp.is_compliant());
    // 2 f32 params + 1 f32 result in TypeSection + 1 f32.add instruction in CodeSection = 4
    assert_eq!(rep_fp.forbidden_fp, 4);

    // Build a synthetic WASM binary with an external import.
    let mut m3 = Module::new();
    let mut t3 = TypeSection::new();
    t3.ty().function(vec![], vec![]);
    let mut imp = ImportSection::new();
    imp.import("env", "host_fn", wasm_encoder::EntityType::Function(0));
    m3.section(&t3);
    m3.section(&imp);
    let rep_imp = audit_wasm(&m3.finish()).expect("valid wasm bytes");
    assert!(!rep_imp.is_compliant());
    assert_eq!(rep_imp.imports, vec!["env.host_fn"]);
}

#[test]
fn reports_file_line_col_in_diagnostics() {
    let opts = CompileOptions::default();

    // Lexer error on line 3, col 15
    let src_div = "export fn f(x: i32) -> i32 {\n    let y: i32 = x + 1;\n    let z = y / 2;\n    z\n}\n";
    let err_div = compile_source(src_div, "demo.Wrela", &opts).expect_err("div must fail");
    assert!(
        err_div.starts_with("demo.Wrela:3:15:"),
        "expected demo.Wrela:3:15: prefix, got: {err_div}"
    );

    // Parser error on line 2, col 15
    let src_fp = "export fn bad(\n    x: f32\n) -> i32 { 0 }\n";
    let err_fp = compile_source(src_fp, "bad_ty.Wrela", &opts).expect_err("f32 must fail");
    assert!(
        err_fp.starts_with("bad_ty.Wrela:2:8:"),
        "expected bad_ty.Wrela:2:8: prefix, got: {err_fp}"
    );

    // Desugar error includes fn definition file:line:col
    let src_desugar = "buffer b[2]: i32;\n\nexport fn bad_shift(x: i32) -> i32 {\n    b[0] = x << 40;\n    b[0]\n}\n";
    let err_ds = compile_source(src_desugar, "ds.Wrela", &opts).expect_err("bad shift must fail");
    assert!(
        err_ds.starts_with("ds.Wrela:3:1 (in fn 'bad_shift'):"),
        "expected ds.Wrela:3:1 prefix, got: {err_ds}"
    );
}

#[test]
fn supports_struct_and_enum_if_and_match_expressions() {
    let opts = CompileOptions::default();
    let ok_src = "
        struct Pair { a: i32, b: i32 }
        enum Choice { Left(i32), Right(i32) }
        export fn pick(k: i32, x: i32) -> i32 {
            let c: Choice = if k > 0 { Choice::Left(x) } else { Choice::Right(x + 1) };
            let p: Pair = match c {
                Choice::Left(v) => Pair { a: v, b: v + 10 },
                Choice::Right(v) => Pair { a: v + 20, b: v },
            };
            p.a + p.b
        }
    ";
    let out = compile_source(ok_src, "if_struct.Wrela", &opts)
        .expect("struct/enum if & match expressions should compile");
    assert!(out.audit.unwrap().is_compliant());

    // Negative: consuming a linear value in only one branch of a struct-returning `if` must fail
    let bad_lin = "
        linear struct Tok { v: i32 }
        struct Out { x: i32 }
        @consume inline fn drop_tok(t: Tok) -> i32 { t.v }
        export fn bad(cond: i32) -> i32 {
            let t: Tok = Tok { v: 9 };
            let o: Out = if cond != 0 {
                Out { x: drop_tok(t) }
            } else {
                Out { x: 0 }
            };
            o.x
        }
    ";
    let err = compile_source(bad_lin, "if_lin.Wrela", &opts)
        .expect_err("unbalanced linear consumption in struct-returning if must fail");
    assert!(err.contains("LINEAR BRANCH MISMATCH"), "got: {err}");
}

#[test]
fn supports_typed_slices_and_enforces_slice_safety() {
    let opts = CompileOptions::default();

    // Writing to a read-only `&[i32]` slice must fail
    let ro_write = "
        buffer buf[4]: i32;
        fn bad_write(s: &[i32]) { s[0] = 42; }
        export fn main() { bad_write(&buf); }
    ";
    let err1 = compile_source(ro_write, "ro_slice.Wrela", &opts)
        .expect_err("writing to &[i32] must fail");
    assert!(err1.contains("IMMUTABLE BORROW VIOLATION"), "got: {err1}");

    // Passing the same buffer mutably twice must fail
    let mut_alias = "
        buffer buf[4]: i32;
        fn collide(a: &mut [i32], b: &mut [i32]) { a[0] = b[0]; }
        export fn main() { collide(&mut buf, &mut buf); }
    ";
    let err2 = compile_source(mut_alias, "alias_slice.Wrela", &opts)
        .expect_err("aliased &mut [i32] must fail");
    assert!(err2.contains("SLICE ALIASING VIOLATION"), "got: {err2}");

    // Passing the same buffer as both `&[i32]` and `&mut [i32]` must fail
    let rw_alias = "
        buffer buf[4]: i32;
        fn collide(a: &[i32], b: &mut [i32]) { b[0] = a[0]; }
        export fn main() { collide(&buf, &mut buf); }
    ";
    let err3 = compile_source(rw_alias, "rw_slice.Wrela", &opts)
        .expect_err("simultaneous & and &mut slice must fail");
    assert!(err3.contains("SLICE ALIASING VIOLATION"), "got: {err3}");

    // Element type mismatch (`&[i32]` passed `&u8_buf`) must fail
    let ty_mismatch = "
        buffer bytes[4]: u8;
        fn read_i32(a: &[i32]) -> i32 { a[0] }
        export fn main() -> i32 { read_i32(&bytes) }
    ";
    let err4 = compile_source(ty_mismatch, "ty_slice.Wrela", &opts)
        .expect_err("mismatched slice element type must fail");
    assert!(err4.contains("slice type mismatch"), "got: {err4}");

    // Distinct constant rows `&rows[0]` and `&mut rows[1]` are non-aliasing and compile cleanly
    let ok_rows = "
        buffer rows[2][4]: i32;
        fn copy_row(src: &[i32], dst: &mut [i32]) {
            let mut i: i32 = 0;
            while i < 4 { dst[i] = src[i]; i += 1; }
        }
        export fn main() -> i32 {
            rows[0][0] = 77;
            copy_row(&rows[0], &mut rows[1]);
            rows[1][0]
        }
    ";
    let out = compile_source(ok_rows, "rows_ok.Wrela", &opts)
        .expect("distinct constant rows must compile cleanly");
    assert!(out.audit.unwrap().is_compliant());
}

#[test]
fn broadened_egraph_optimizes_imperative_i32_and_v128_simd() {
    let opts = CompileOptions {
        profile: Profile::Cpu,
        ..CompileOptions::default()
    };
    let out = compile_file(&repo_path("examples/slices_and_simd_opt.Wrela"), &opts)
        .expect("slices_and_simd_opt.Wrela should compile");
    let rep = out.audit.expect("audit report missing");
    assert!(rep.is_compliant());

    // `v128_and(va, v128_not(vb))` must be fused into `v128.andnot` by the SIMD e-graph
    assert!(
        rep.op_counts.get("v128.andnot").copied().unwrap_or(0) >= 1,
        "expected v128.andnot fusion in op_counts: {:?}",
        rep.op_counts
    );
    // `i32x4_mul(masked, i32x4_splat(255))` must be rewritten to 0 `i32x4.mul` ops!
    assert_eq!(
        rep.op_counts.get("i32x4.mul").copied().unwrap_or(0),
        0,
        "expected i32x4.mul by 255 to be eliminated by SIMD e-graph: {:?}",
        rep.op_counts
    );
    assert!(out.egraph_hits >= 3, "expected >= 3 e-graph hits, got {}", out.egraph_hits);
    assert!(out.egraph_muls_saved >= 2, "expected >= 2 muls saved (i32 + v128), got {}", out.egraph_muls_saved);
}

#[test]
fn verifies_magic_multipliers_and_2adic_inverses_exhaustively() {
    // 2-adic modular inverses: c * inv(c) == 1 (mod 2^32 and mod 2^64)
    for &c in &[1u32, 3, 5, 7, 11, 255, 0x85eb_ca6b, 0xc2b2_ae35, 0xFFFF_FFFF] {
        assert_eq!(c.wrapping_mul(mod_inv_u32(c)), 1, "bad mod_inv_u32 for {c:#x}");
    }
    for &c in &[
        1u64,
        3,
        7,
        0xbf58_476d_1ce4_e5b9,
        0x94d0_49bb_1331_11eb,
        u64::MAX,
    ] {
        assert_eq!(c.wrapping_mul(mod_inv_u64(c)), 1, "bad mod_inv_u64 for {c:#x}");
    }

    let test_xs: Vec<i32> = {
        let mut v = vec![
            i32::MIN,
            i32::MIN + 1,
            i32::MIN + 7,
            -1_000_000,
            -1000,
            -100,
            -15,
            -14,
            -8,
            -7,
            -6,
            -4,
            -3,
            -2,
            -1,
            0,
            1,
            2,
            3,
            4,
            6,
            7,
            8,
            14,
            15,
            100,
            1000,
            1_000_000,
            i32::MAX - 7,
            i32::MAX - 1,
            i32::MAX,
        ];
        let mut s = 0x1234_5678u32;
        for _ in 0..512 {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            v.push(s as i32);
        }
        v
    };

    // Signed magic multipliers across tricky positive & negative divisors
    for &d in &[
        -2_147_483_647i32,
        -1_000_000,
        -255,
        -100,
        -10,
        -7,
        -5,
        -3,
        3,
        5,
        6,
        7,
        9,
        10,
        11,
        12,
        100,
        255,
        65535,
        1_000_000,
        i32::MAX,
    ] {
        let (m, s) = magic_signed_i32(d);
        for &x in &test_xs {
            let mut q = (((x as i64) * (m as i64)) >> 32) as i32;
            if d > 0 && m < 0 {
                q = q.wrapping_add(x);
            } else if d < 0 && m > 0 {
                q = q.wrapping_sub(x);
            }
            if s > 0 {
                q >>= s;
            }
            q = q.wrapping_add(((q as u32) >> 31) as i32);
            assert_eq!(q, x / d, "signed magic mismatch for {x} / {d}");
        }
    }

    // Unsigned magic multipliers across tricky divisors (including add_indicator=true like d=7)
    for &d in &[3u32, 5, 6, 7, 9, 10, 11, 13, 100, 255, 65535, 1_000_000, 0x8000_0001, u32::MAX] {
        let (m, add_ind, s) = magic_unsigned_u32(d);
        for &xi in &test_xs {
            let x = xi as u32;
            let q = if !add_ind {
                (((x as u64) * (m as u64)) >> (32 + s)) as u32
            } else {
                let q0 = (((x as u64) * (m as u64)) >> 32) as u32;
                let t = ((x - q0) >> 1) + q0;
                if s > 1 { t >> (s - 1) } else { t }
            };
            assert_eq!(q, x / d, "unsigned magic mismatch for {x} / {d}");
        }
    }
}

#[test]
fn rejects_invalid_const_div_and_non_bijective_reversible_ops() {
    let opts = CompileOptions::default();

    // div_const by 0 must fail
    let err0 = compile_source("export fn f(x: i32) -> i32 { div_const(x, 0) }", "d0.Wrela", &opts)
        .expect_err("div_const by 0 must fail");
    assert!(err0.contains("division by zero"), "got: {err0}");

    // div_const with non-constant divisor must fail
    let err_nc = compile_source("export fn f(x: i32, y: i32) -> i32 { div_const(x, y) }", "dnc.Wrela", &opts)
        .expect_err("non-constant div_const must fail");
    assert!(err_nc.contains("compile-time constant"), "got: {err_nc}");

    // Even multiplier in `@reversible` `*=` must fail (not bijective mod 2^32)
    let err_even = "
        buffer s[2]: i32;
        @reversible
        fn bad() { s[0] *= 2; }
    ";
    let e1 = compile_source(err_even, "rev_even.Wrela", &opts)
        .expect_err("even *= in @reversible must fail");
    assert!(e1.contains("even"), "got: {e1}");

    // Arithmetic right shift `>>` in self-xorshift is NOT bijective and must fail
    let err_ashr = "
        buffer s[2]: i32;
        @reversible
        fn bad() { s[0] ^= s[0] >> 13; }
    ";
    let e2 = compile_source(err_ashr, "rev_ashr.Wrela", &opts)
        .expect_err("arithmetic self-xorshift in @reversible must fail");
    assert!(e2.contains("REVERSIBILITY VIOLATION"), "got: {e2}");

    // Out-of-range self-xorshift shift amount must fail
    let err_rng = "
        buffer s[2]: i32;
        @reversible
        fn bad() { s[0] ^= s[0] >>> 32; }
    ";
    let e3 = compile_source(err_rng, "rev_rng.Wrela", &opts)
        .expect_err("out-of-range self-xorshift in @reversible must fail");
    assert!(e3.contains("REVERSIBILITY VIOLATION"), "got: {e3}");
}

#[test]
fn packs_memory_segments_contiguously_and_enforces_write_protection() {
    let opts = CompileOptions::default();
    let out = compile_file(&repo_path("examples/cartridge_segments.Wrela"), &opts)
        .expect("cartridge_segments.Wrela should compile");
    let rep = out.audit.as_ref().expect("audit missing");
    assert!(rep.is_compliant());
    assert!(rep.exports.contains(&"state_ptr".to_string()));
    assert!(rep.exports.contains(&"state_len".to_string()));
    assert!(rep.exports.contains(&"state_hash".to_string()));

    // Verify contiguous segment ordering: State < Input < Table < Output < Scratch
    assert!(out.layout.state.len > 0);
    assert!(out.layout.input.base >= out.layout.state.base + out.layout.state.len);
    assert!(out.layout.table.base >= out.layout.input.base + out.layout.input.len);
    assert!(out.layout.output.base >= out.layout.table.base + out.layout.table.len);
    assert!(out.layout.scratch.base >= out.layout.output.base + out.layout.output.len);

    // JSON layout roundtrip
    let json = out.layout.to_json();
    let parsed: MemoryLayout = serde_json::from_str(&json).expect("valid layout JSON");
    assert_eq!(parsed.state, out.layout.state);
    assert_eq!(parsed.buffer("ball").unwrap().segment, BufferSegment::State);
    assert_eq!(parsed.buffer("action").unwrap().segment, BufferSegment::Input);
    assert_eq!(parsed.buffer("drag_lut").unwrap().segment, BufferSegment::Table);

    // Negative: writing to `input buffer` must fail
    let bad_input = "
        input buffer inp[4]: i32;
        export fn bad() { inp[0] = 1; }
    ";
    let e1 = compile_source(bad_input, "bad_in.Wrela", &opts).expect_err("write to input must fail");
    assert!(e1.contains("SEGMENT WRITE VIOLATION"), "got: {e1}");

    // Negative: writing to `table buffer` outside `@init` must fail
    let bad_table = "
        table buffer lut[4]: i32;
        export fn bad() { lut[0] = 1; }
    ";
    let e2 = compile_source(bad_table, "bad_tbl.Wrela", &opts)
        .expect_err("write to table outside @init must fail");
    assert!(e2.contains("SEGMENT WRITE VIOLATION"), "got: {e2}");

    // Negative: passing `input buffer` as `&mut [i32]` slice must fail
    let bad_slice = "
        input buffer inp[4]: i32;
        fn mutate(s: &mut [i32]) { s[0] = 5; }
        export fn bad() { mutate(&mut inp); }
    ";
    let e3 = compile_source(bad_slice, "bad_sl.Wrela", &opts)
        .expect_err("&mut slice on input buffer must fail");
    assert!(e3.contains("SEGMENT WRITE VIOLATION"), "got: {e3}");
}

#[test]
fn compiles_in_memory_vfs_and_checked_bounds_mode() {
    let mut vfs = HashMap::new();
    vfs.insert(
        "lib/helper.Wrela".to_string(),
        "inline fn add_mul(a: i32, b: i32) -> i32 { (a + b) * 3 }".to_string(),
    );
    let entry = r#"
        use "lib/helper.Wrela";
        state buffer vals[4]: i32;
        export fn run(i: i32, x: i32) -> i32 {
            vals[i] = add_mul(x, 2);
            vals[i]
        }
    "#;

    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: true,
        ..CompileOptions::default()
    };
    let out = compile_in_memory("main.Wrela", entry, &vfs, &opts)
        .expect("in-memory VFS compile should succeed");
    let rep = out.audit.expect("audit missing");
    assert!(rep.is_compliant());
    // `--checked` mode emits `unreachable` trap for dynamic index checks
    assert!(
        rep.op_counts.get("unreachable").copied().unwrap_or(0) >= 1,
        "expected bounds-check trap opcode in --checked build: {:?}",
        rep.op_counts
    );

    // Compile-time OOB constant index must fail under `--checked`
    let oob_const = "
        state buffer vals[4]: i32;
        export fn bad() -> i32 { vals[4] }
    ";
    let err = compile_source(oob_const, "oob.Wrela", &opts)
        .expect_err("constant OOB index must fail under --checked");
    assert!(err.contains("BOUNDS ERROR"), "got: {err}");
}

#[test]
fn section_h_static_safety_hardening_rejects_unsound_programs() {
    let opts = CompileOptions::default();

    // H1: Linear value consumed in only one branch of `Expr::IfExpr` must fail!
    let bad_ifexpr_lin = "
        linear struct Tok { id: i32 }
        @consume
        inline fn use_tok(t: Tok) -> i32 { t.id }
        export fn bad(cond: i32) -> i32 {
            let t: Tok = Tok { id: 7 };
            let v: i32 = if cond != 0 { use_tok(t) } else { 0 };
            v
        }
    ";
    let e_lin = compile_source(bad_ifexpr_lin, "lin_ifexpr.Wrela", &opts)
        .expect_err("linear mismatch in IfExpr must fail");
    assert!(e_lin.contains("LINEAR BRANCH MISMATCH"), "got: {e_lin}");

    // H2a: Whole-buffer `&mut m` + sub-slice `&mut m[0]` must fail aliasing check!
    let bad_slice_overlap = "
        buffer m[2][4]: i32;
        fn touch(a: &mut [i32], b: &mut [i32]) { a[0] = b[0]; }
        export fn bad() { touch(&mut m, &mut m[0]); }
    ";
    let e_ov1 = compile_source(bad_slice_overlap, "slice_ov1.Wrela", &opts)
        .expect_err("&mut m and &mut m[0] must fail aliasing");
    assert!(e_ov1.contains("SLICE ALIASING VIOLATION"), "got: {e_ov1}");

    // H2b: Whole-buffer `&m` + sub-slice `&mut m[0]` (shared + mut overlap) must fail!
    let bad_slice_rw = "
        buffer m[2][4]: i32;
        fn touch(a: &[i32], b: &mut [i32]) { b[0] = a[0]; }
        export fn bad() { touch(&m, &mut m[0]); }
    ";
    let e_ov2 = compile_source(bad_slice_rw, "slice_ov2.Wrela", &opts)
        .expect_err("&m and &mut m[0] must fail aliasing");
    assert!(e_ov2.contains("SLICE ALIASING VIOLATION"), "got: {e_ov2}");

    // H2c: 1D tail slices `&mut a[0]` and `&mut a[1]` overlap on a[1..4] and must fail!
    let bad_slice_1d = "
        buffer a[4]: i32;
        fn touch(x: &mut [i32], y: &mut [i32]) { x[1] = y[0]; }
        export fn bad() { touch(&mut a[0], &mut a[1]); }
    ";
    let e_ov3 = compile_source(bad_slice_1d, "slice_ov3.Wrela", &opts)
        .expect_err("1D overlapping slices &mut a[0] and &mut a[1] must fail");
    assert!(e_ov3.contains("SLICE ALIASING VIOLATION"), "got: {e_ov3}");

    // H3: `@reversible` with dynamic potentially-aliasing indices `t[i] += t[j]` must fail!
    let bad_rev_alias = "
        buffer t[8]: i32;
        @reversible
        fn bad_rev(i: i32, j: i32) {
            t[i] += t[j];
        }
    ";
    let e_rev = compile_source(bad_rev_alias, "rev_alias.Wrela", &opts)
        .expect_err("potentially aliasing t[i] += t[j] in @reversible must fail");
    assert!(e_rev.contains("REVERSIBILITY VIOLATION"), "got: {e_rev}");
}

#[test]
fn section_i_auditor_hardening_and_builtin_arity_validation() {
    use wasm_encoder::{ConstExpr, GlobalSection, GlobalType};

    // I1: f64 global + f64.const initializer (no code section!) must be flagged
    let mut m_glob = Module::new();
    let mut gs = GlobalSection::new();
    gs.global(
        GlobalType { val_type: ValType::F64, mutable: false, shared: false },
        &ConstExpr::f64_const(3.14),
    );
    m_glob.section(&gs);
    let rep_g = audit_wasm(&m_glob.finish()).expect("valid wasm");
    assert!(!rep_g.is_compliant());
    assert!(rep_g.forbidden_fp >= 2, "expected global valtype + f64.const flagged, got {}", rep_g.forbidden_fp);

    // I2: f32 local declaration inside CodeSection (even with 0 FP instructions) must be flagged
    let mut m_loc = Module::new();
    let mut ts = TypeSection::new();
    ts.ty().function(vec![], vec![]);
    let mut fs = FunctionSection::new();
    fs.function(0);
    let mut cs = CodeSection::new();
    let mut f = Function::new(vec![(1, ValType::F32)]);
    f.instruction(&Instruction::End);
    cs.function(&f);
    m_loc.section(&ts);
    m_loc.section(&fs);
    m_loc.section(&cs);
    let rep_l = audit_wasm(&m_loc.finish()).expect("valid wasm");
    assert!(!rep_l.is_compliant());
    assert!(rep_l.forbidden_fp >= 1);

    // I3: Relaxed-SIMD integer opcode (`0xFD 0x100` i8x16.relaxed_swizzle) must be rejected as nondet!
    let mut relaxed_wasm = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
    // Type section: 1 fn (v128, v128) -> v128
    relaxed_wasm.extend_from_slice(&[0x01, 0x07, 0x01, 0x60, 0x02, 0x7B, 0x7B, 0x01, 0x7B]);
    // Function section: 1 fn -> type 0
    relaxed_wasm.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
    // Code section: local.get 0, local.get 1, 0xFD 0x80 0x02 (sub=256), end
    let body = [0x00u8, 0x20, 0x00, 0x20, 0x01, 0xFD, 0x80, 0x02, 0x0B];
    relaxed_wasm.push(0x0A);
    relaxed_wasm.push((body.len() + 2) as u8);
    relaxed_wasm.push(0x01);
    relaxed_wasm.push(body.len() as u8);
    relaxed_wasm.extend_from_slice(&body);
    let rep_rel = audit_wasm(&relaxed_wasm).expect("valid relaxed-simd wasm");
    assert!(!rep_rel.is_compliant());
    assert_eq!(rep_rel.forbidden_nondet, 1, "expected 1 relaxed-SIMD op, got {:?}", rep_rel);

    // I4: `0xFC 14` (table.copy dst_tbl src_tbl) immediates must be consumed so following `i32.div_s` is caught!
    let mut fc_wasm = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
    fc_wasm.extend_from_slice(&[0x01, 0x07, 0x01, 0x60, 0x02, 0x7F, 0x7F, 0x01, 0x7F]);
    fc_wasm.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
    // body: 0 locals, 0xFC 14 0x00 0x00 (table.copy 0 0), local.get 0, local.get 1, i32.div_s (0x6D), end
    let fc_body = [0x00u8, 0xFC, 0x0E, 0x00, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6D, 0x0B];
    fc_wasm.push(0x0A);
    fc_wasm.push((fc_body.len() + 2) as u8);
    fc_wasm.push(0x01);
    fc_wasm.push(fc_body.len() as u8);
    fc_wasm.extend_from_slice(&fc_body);
    let rep_fc = audit_wasm(&fc_wasm).expect("valid 0xFC wasm");
    assert!(!rep_fc.is_compliant());
    assert_eq!(rep_fc.forbidden_div, 1, "expected i32.div_s after 0xFC 14 to be caught");

    // I5: Malformed overlong 6-byte LEB128 must fail closed with `Err`, NEVER panic!
    let bad_leb = [0x00u8, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01];
    assert!(audit_wasm(&bad_leb).is_err(), "overlong LEB128 must return Err without panicking");

    // I6: Wrong builtin arities and out-of-range SIMD lanes must return clean Err, NEVER panic!
    let opts = CompileOptions::default();
    assert!(compile_source("export fn f() -> i32 { clz() }", "b1.Wrela", &opts).is_err());
    assert!(compile_source("export fn f(x: i32) -> i32 { select(x) }", "b2.Wrela", &opts).is_err());
    assert!(compile_source("export fn f(x: i32) -> i32 { i32x4_extract(i32x4_splat(x), 99) }", "b3.Wrela", &opts).is_err());
    assert!(compile_source("export fn f(x: i32) -> i32 { i8x16_extract_u(i8x16_splat(x), 16) }", "b4.Wrela", &opts).is_err());
}

#[test]
fn phase1_hermetic_audit_effects_oracle_barrier_and_new_simd_ops() {
    use wasm_encoder::{ConstExpr, GlobalSection, GlobalType, MemorySection, MemoryType};

    // 1. Auditor rejects mutable globals (`global.set` / mutable GlobalSection)
    let mut m_mutg = Module::new();
    let mut gs = GlobalSection::new();
    gs.global(
        GlobalType { val_type: ValType::I32, mutable: true, shared: false },
        &ConstExpr::i32_const(0),
    );
    m_mutg.section(&gs);
    let rep_mg = audit_wasm(&m_mutg.finish()).expect("valid wasm");
    assert!(!rep_mg.is_compliant());
    assert!(rep_mg.forbidden_hermetic >= 1);

    // 2. Auditor rejects `memory.grow`
    let mut m_grow = Module::new();
    let mut ts = TypeSection::new();
    ts.ty().function(vec![], vec![ValType::I32]);
    let mut fs = FunctionSection::new();
    fs.function(0);
    let mut ms = MemorySection::new();
    ms.memory(MemoryType { minimum: 1, maximum: None, memory64: false, shared: false, page_size_log2: None });
    let mut cs = CodeSection::new();
    let mut f = Function::new(vec![]);
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::MemoryGrow(0));
    f.instruction(&Instruction::End);
    cs.function(&f);
    m_grow.section(&ts);
    m_grow.section(&fs);
    m_grow.section(&ms);
    m_grow.section(&cs);
    let rep_grow = audit_wasm(&m_grow.finish()).expect("valid wasm");
    assert!(!rep_grow.is_compliant());
    assert_eq!(rep_grow.forbidden_hermetic, 1);

    // 3. Transitive effect enforcement: @observe calling a helper that mutates `state` must fail!
    let opts = CompileOptions::default();
    let bad_obs_transitive = "
        state buffer s[4]: i32;
        output buffer o[4]: i32;
        fn sneaky() { s[0] = 99; }
        @observe
        export fn observe() {
            sneaky();
            o[0] = s[0];
        }
    ";
    let e_obs = compile_source(bad_obs_transitive, "obs_bad.Wrela", &opts)
        .expect_err("@observe transitively mutating state must fail");
    assert!(e_obs.contains("EFFECT VIOLATION"), "got: {e_obs}");

    // 4. Oracle barrier: @observe reading `eval buffer` (even transitively) must fail!
    let bad_oracle = "
        state buffer s[4]: i32;
        output buffer o[4]: i32;
        eval buffer ev[4]: i32;
        fn leak() -> i32 { ev[0] }
        @observe
        export fn observe() { o[0] = leak(); }
    ";
    let e_or = compile_source(bad_oracle, "oracle_bad.Wrela", &opts)
        .expect_err("@observe reading eval buffer must fail");
    assert!(e_or.contains("ORACLE BARRIER VIOLATION"), "got: {e_or}");

    // 5. @step writing `output` must fail; @eval writing `state` must fail; @pure reading state must fail
    let bad_step = "
        state buffer s[4]: i32;
        output buffer o[4]: i32;
        @step export fn step() { o[0] = s[0]; }
    ";
    assert!(compile_source(bad_step, "step_bad.Wrela", &opts).unwrap_err().contains("EFFECT VIOLATION"));

    let bad_eval = "
        state buffer s[4]: i32;
        eval buffer ev[4]: i32;
        @eval export fn eval_it() { s[0] = 1; ev[0] = 2; }
    ";
    assert!(compile_source(bad_eval, "eval_bad.Wrela", &opts).unwrap_err().contains("EFFECT VIOLATION"));

    let bad_pure = "
        state buffer s[4]: i32;
        @pure export fn p() -> i32 { s[0] }
    ";
    assert!(compile_source(bad_pure, "pure_bad.Wrela", &opts).unwrap_err().contains("EFFECT VIOLATION"));

    // 6. Valid separated @step / @observe / @eval + new SIMD128 & scalar ops compile & audit cleanly
    let good_sim = "
        state buffer pos[4]: i32;
        input buffer cmd[4]: i32;
        output buffer obs[4]: i32;
        eval buffer metrics[4]: i32;
        @pure
        fn mix(x: i32, y: i32) -> i32 {
            let r: i32 = rotl(x, 5) ^ rotr(y, 3);
            clamp(sat_add(qmul(r, 32768, 16), sat_sub(x, y)), -65536, 65536)
        }
        @step
        export fn step() {
            pos[0] = mix(pos[0], cmd[0]);
        }
        @observe
        export fn observe() {
            let a: v128 = i16x8_splat(100);
            let b: v128 = i16x8_splat(200);
            let d: v128 = i32x4_dot_i16x8_s(a, b);
            let sh: v128 = i8x16_shuffle(d, a, 0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15);
            obs[0] = pos[0] + i32x4_extract(sh, 0);
        }
        @eval
        export fn eval_step() {
            metrics[0] = pos[0] - obs[0];
        }
    ";
    let out = compile_source(good_sim, "good_sim.Wrela", &opts)
        .expect("valid segmented sim with new SIMD ops must compile");
    let rep = out.audit.expect("audit report");
    assert!(rep.is_compliant());
    assert!(out.layout.eval.len > 0);
    assert!(rep.op_counts.get("i32x4.dot_i16x8_s").copied().unwrap_or(0) >= 1);
    assert!(rep.op_counts.get("i8x16.shuffle").copied().unwrap_or(0) >= 1);
    assert!(rep.op_counts.get("i32.rotl").copied().unwrap_or(0) >= 1);
}

#[test]
fn phase2_and_4_ir_verifier_wcet_interval_bce_soa_and_par_for_simd() {
    use wrelac::ir::{compute_wcet, Interpreter};
    use wrelac::lower_to_ir;
    use wrelac::parser::parse_source;

    // 1. SoA + par_for auto-vectorization (10 elements = 2x4 SIMD128 + 2 scalar tail) + fix16 qmul
    let soa_src = "
        state soa balls[10] {
            x: fix16,
            vx: fix16,
            drag: fix16,
        }
        @step
        export fn init_balls() {
            for i in 0..10 {
                balls.x[i] = i * 65536;
                balls.vx[i] = (i + 1) * 32768;
                balls.drag[i] = 62259; // ~0.95 in Q16
            }
        }
        @step
        export fn step_balls() {
            par_for i in 0..10 {
                let v: fix16 = balls.vx[i] * balls.drag[i];
                balls.vx[i] = v;
                balls.x[i] = balls.x[i] + (v >> 5);
            }
        }
        @observe
        export fn sum_x() -> i32 {
            let mut acc: i32 = 0;
            for i in 0..10 {
                acc = acc + balls.x[i];
            }
            acc
        }
    ";
    let opts2 = CompileOptions::default();
    let out2 = compile_source(soa_src, "soa_simd.Wrela", &opts2).expect("SoA + par_for compiles");
    let rep = out2.audit.as_ref().expect("audit");
    assert!(rep.is_compliant());
    assert_eq!(out2.opt_stats.par_for_vectorized, 1, "expected par_for to auto-vectorize");
    assert!(rep.op_counts.get("v128.load").copied().unwrap_or(0) >= 2, "expected v128.load in {:?}", rep.op_counts);
    assert!(rep.op_counts.get("v128.store").copied().unwrap_or(0) >= 2, "expected v128.store in {:?}", rep.op_counts);
    assert!(
        rep.op_counts.get("i64x2.extmul_low_i32x4_s").copied().unwrap_or(0) >= 1,
        "expected 4-wide vectorized fix16 qmul in {:?}",
        rep.op_counts
    );
    let soa_meta = out2.layout.soa("balls").expect("SoA layout metadata present");
    assert_eq!(soa_meta.len, 10);
    assert_eq!(soa_meta.padded_len, 12);
    assert_eq!(soa_meta.fields.len(), 3);

    // 2. Three-way Tier-0 IR Interpreter parity: -O0 (scalar) == -O2 (4-wide SIMD128 + scalar tail)
    let prog = parse_source(soa_src, "soa_simd.Wrela").unwrap();
    let (ir0, _) = lower_to_ir(&prog, &CompileOptions { opt_level: OptLevel::O0, ..Default::default() }).unwrap();
    let (ir2, _) = lower_to_ir(&prog, &opts2).unwrap();
    let mut i0 = Interpreter::new(&ir0);
    let mut i2 = Interpreter::new(&ir2);
    i0.call(&ir0, "init_balls", &[]).unwrap();
    i2.call(&ir2, "init_balls", &[]).unwrap();
    for _ in 0..5 {
        i0.call(&ir0, "step_balls", &[]).unwrap();
        i2.call(&ir2, "step_balls", &[]).unwrap();
    }
    let s0 = i0.call(&ir0, "sum_x", &[]).unwrap().as_i32();
    let s2 = i2.call(&ir2, "sum_x", &[]).unwrap().as_i32();
    assert_eq!(s0, s2, "Tier-0 IR interpreter -O0 scalar vs -O2 SIMD128 mismatch");
    assert_ne!(s0, 0);

    // 3. Static WCET: bounded `for`/`par_for` has exact finite bound; unbounded `while` returns None
    let step_fid = ir2.fn_by_name("step_balls").unwrap();
    let wcet = compute_wcet(&ir2, step_fid).expect("total for/par_for fn must have finite WCET");
    assert!(wcet > 0 && wcet < 10_000, "unexpected WCET {wcet}");

    let while_prog = parse_source("export fn loop_u(n: i32) -> i32 { let mut i: i32 = 0; while i < n { i += 1; } i }", "w.Wrela").unwrap();
    let (ir_w, _) = lower_to_ir(&while_prog, &opts2).unwrap();
    assert!(compute_wcet(&ir_w, ir_w.fn_by_name("loop_u").unwrap()).is_none());

    // 4. Static Interval Bounds-Check Elimination under `--checked`
    let bce_src = "
        state buffer arr[8]: i32;
        export fn fill_safe() -> i32 {
            for i in 0..8 {
                arr[i] = i * 3;
            }
            arr[7]
        }
    ";
    let checked_opts = CompileOptions {
        bounds_checked: true,
        opt_level: OptLevel::O2,
        ..Default::default()
    };
    let bce_out = compile_source(bce_src, "bce.Wrela", &checked_opts).expect("bce compiles");
    let bce_rep = bce_out.audit.expect("audit");
    assert!(bce_rep.is_compliant());
    assert!(
        bce_out.opt_stats.bounds_checks_eliminated >= 1,
        "expected interval analysis to eliminate for-loop bounds check"
    );
    assert_eq!(
        bce_rep.op_counts.get("unreachable").copied().unwrap_or(0),
        0,
        "expected 0 runtime bounds traps after static interval BCE: {:?}",
        bce_rep.op_counts
    );

    // 5. Fixed-point dimensional safety: mixing `fix16` and `bam16` must be rejected at compile time
    let bad_mix = "
        export fn bad(a: fix16, b: bam16) -> i32 { a + b }
    ";
    let err_mix = compile_source(bad_mix, "mix.Wrela", &opts2).expect_err("fix16 + bam16 must fail");
    assert!(err_mix.contains("FIXED-POINT TYPE MISMATCH"), "got: {err_mix}");
}

#[test]
fn phase4_forward_mode_integer_diff_ad_matches_finite_differences() {
    use wrelac::ir::{Interpreter, RtVal};
    use wrelac::lower_to_ir;
    use wrelac::parser::parse_source;

    // 16-tick ballistic Q16 horizontal rollout with wind + quadratic-style velocity damping
    let diff_src = "
        @diff
        export fn rollout_x(vx0: fix16, wind: fix16, drag: fix16) -> fix16 {
            let mut x: fix16 = 0;
            let mut vx: fix16 = vx0;
            for t in 0..16 {
                let d: fix16 = vx * drag;
                vx = d + (wind >> 5);
                x = x + (vx >> 5);
            }
            x
        }
    ";
    let opts = CompileOptions::default();
    let out = compile_source(diff_src, "diff_sim.Wrela", &opts).expect("@diff compiles");
    let rep = out.audit.expect("audit");
    assert!(rep.is_compliant());
    assert!(rep.exports.contains(&"diff_rollout_x".to_string()));

    let prog = parse_source(diff_src, "diff_sim.Wrela").unwrap();
    let (ir, _) = lower_to_ir(&prog, &opts).unwrap();
    let mut interp = Interpreter::new(&ir);

    let vx0 = 5 * 65536;    // 5.0 m/s
    let wind = 2 * 65536;   // 2.0 m/s^2
    let drag = 62259;       // ~0.95

    // Exact tangent wrt vx0 (seed dvx0 = 65536 = 1.0 in Q16)
    let dx_dvx = interp
        .call(
            &ir,
            "diff_rollout_x",
            &[
                RtVal::I32(vx0),
                RtVal::I32(65536),
                RtVal::I32(wind),
                RtVal::I32(0),
                RtVal::I32(drag),
                RtVal::I32(0),
            ],
        )
        .unwrap()
        .as_i32();
    // Central finite difference with eps = 2048 (1/32 m/s): (f(v+eps) - f(v-eps)) * 16
    let eps = 2048;
    let f_hi = interp.call(&ir, "rollout_x", &[RtVal::I32(vx0 + eps), RtVal::I32(wind), RtVal::I32(drag)]).unwrap().as_i32();
    let f_lo = interp.call(&ir, "rollout_x", &[RtVal::I32(vx0 - eps), RtVal::I32(wind), RtVal::I32(drag)]).unwrap().as_i32();
    let fd_vx = (f_hi - f_lo) * (65536 / (2 * eps));
    assert!(
        (dx_dvx - fd_vx).abs() < 512,
        "AD ∂x/∂vx0={dx_dvx} vs FD={fd_vx} (diff={})",
        (dx_dvx - fd_vx).abs()
    );

    // Exact tangent wrt wind (seed dwind = 65536)
    let dx_dwind = interp
        .call(
            &ir,
            "diff_rollout_x",
            &[
                RtVal::I32(vx0),
                RtVal::I32(0),
                RtVal::I32(wind),
                RtVal::I32(65536),
                RtVal::I32(drag),
                RtVal::I32(0),
            ],
        )
        .unwrap()
        .as_i32();
    let fw_hi = interp.call(&ir, "rollout_x", &[RtVal::I32(vx0), RtVal::I32(wind + eps), RtVal::I32(drag)]).unwrap().as_i32();
    let fw_lo = interp.call(&ir, "rollout_x", &[RtVal::I32(vx0), RtVal::I32(wind - eps), RtVal::I32(drag)]).unwrap().as_i32();
    let fd_wind = (fw_hi - fw_lo) * (65536 / (2 * eps));
    assert!(
        (dx_dwind - fd_wind).abs() < 512,
        "AD ∂x/∂wind={dx_dwind} vs FD={fd_wind} (diff={})",
        (dx_dwind - fd_wind).abs()
    );
}

#[test]
fn phase5_wrela_micro_dual_tier_synthesis_and_masked_decoding() {
    use wrelac::ir::{Interpreter, RtVal};
    use wrelac::micro::*;
    use wrelac::compile_ir_module;

    // 1. Multi-force Wrela-Micro program: gravity + wind + Magnus + quadratic drag + thermal updraft
    let prog = MicroProg::new(vec![
        // ay += -642253 (std gravity)
        MicroOp::PushConst(-642253),
        MicroOp::AddAy,
        // ax += +235930 (wind) + q16_mul(vz, 39322) (Magnus)
        MicroOp::PushConst(235930),
        MicroOp::PushVz,
        MicroOp::PushConst(39322),
        MicroOp::Q16Mul,
        MicroOp::Add,
        MicroOp::AddAx,
        // az -= q16_mul(q16_mul(vz, abs(vz)), 9175) (quadratic drag)
        MicroOp::PushVz,
        MicroOp::PushVz,
        MicroOp::Abs,
        MicroOp::Q16Mul,
        MicroOp::PushConst(9175),
        MicroOp::Q16Mul,
        MicroOp::Neg,
        MicroOp::AddAz,
        // if z > 157286: ay += 249037 (thermal updraft via StepGt + Select)
        MicroOp::PushZ,
        MicroOp::PushConst(157286),
        MicroOp::StepGt,
        MicroOp::PushConst(249037),
        MicroOp::PushConst(0),
        MicroOp::Select,
        MicroOp::AddAy,
    ]);
    prog.validate().expect("valid Wrela-Micro program");

    let st0 = MicroState {
        x: 0,
        y: 98304,
        z: 180000,
        vx: 65536,
        vy: 131072,
        vz: 327680,
        mass: 65536,
        temp: 20000,
        charge: 0,
    };
    let d_tier0 = eval_tier0(&prog, &st0).unwrap();

    // Tier-1 direct IR lowering + verification + Tier-0 IR interpreter + audited WASM compile
    let ir_mod = lower_micro_to_ir(&prog).expect("lower micro to IR");
    let compiled = compile_ir_module(ir_mod.clone(), &CompileOptions::default()).expect("compile micro IR to WASM");
    let rep = compiled.audit.expect("audit");
    assert!(rep.is_compliant());

    let mut interp = Interpreter::new(&ir_mod);
    let in_base = ir_mod.layout.buffer("micro_in").unwrap().base as usize;
    let out_base = ir_mod.layout.buffer("micro_out").unwrap().base as usize;
    for (i, v) in st0.to_array().iter().enumerate() {
        interp.mem[in_base + i * 4..in_base + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    interp.call(&ir_mod, "eval_micro", &[]).unwrap();
    let mut got = [0i32; 5];
    for i in 0..5 {
        got[i] = i32::from_le_bytes(interp.mem[out_base + i * 4..out_base + i * 4 + 4].try_into().unwrap());
    }
    assert_eq!(got, d_tier0.to_array(), "Wrela-Micro Tier-0 vs Tier-1 IR mismatch");

    // 56-tick rollout parity between Tier-0 and Tier-1 IR
    let mut st_t0 = st0;
    rollout_tier0(&prog, &mut st_t0, 56, 11796).unwrap();
    let st_base = ir_mod.layout.buffer("micro_state").unwrap().base as usize;
    for (i, v) in st0.to_array().iter().enumerate() {
        interp.mem[st_base + i * 4..st_base + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    interp.call(&ir_mod, "rollout_micro", &[RtVal::I32(56), RtVal::I32(11796)]).unwrap();
    let mut st_t1 = [0i32; 9];
    for i in 0..9 {
        st_t1[i] = i32::from_le_bytes(interp.mem[st_base + i * 4..st_base + i * 4 + 4].try_into().unwrap());
    }
    assert_eq!(st_t1, st_t0.to_array(), "Wrela-Micro 56-tick rollout Tier-0 vs Tier-1 mismatch");

    // 2. Masked autoregressive decoding: 200 random masked programs must ALL pass validate() & eval_tier0()!
    let vocab = [
        MicroOp::PushX, MicroOp::PushY, MicroOp::PushZ, MicroOp::PushVx, MicroOp::PushVy, MicroOp::PushVz,
        MicroOp::PushConst(-642253), MicroOp::PushConst(65536), MicroOp::Neg, MicroOp::Abs, MicroOp::Shr5,
        MicroOp::Add, MicroOp::Sub, MicroOp::Q16Mul, MicroOp::Min, MicroOp::Max, MicroOp::StepGt,
        MicroOp::Select, MicroOp::Clamp, MicroOp::AddAx, MicroOp::AddAy, MicroOp::AddAz,
    ];
    let mut rng = 0x9E37_79B9u32;
    for _ in 0..200 {
        let len = 10usize;
        let mut ops = Vec::with_capacity(len);
        let mut depth = 0usize;
        for step in 0..len {
            let rem = len - step;
            let valid: Vec<MicroOp> = vocab
                .iter()
                .copied()
                .filter(|&op| {
                    if !is_valid_next_op(op, depth, rem) {
                        return false;
                    }
                    // Ensure final token lands at depth == 0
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
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let chosen = valid[(rng as usize) % valid.len()];
            depth = (depth as isize + chosen.stack_delta()) as usize;
            ops.push(chosen);
        }
        if depth == 0 {
            let mp = MicroProg::new(ops);
            mp.validate().expect("masked decoding must produce 100% valid Wrela-Micro");
            eval_tier0(&mp, &st0).expect("masked program must evaluate cleanly");
        }
    }
}

#[test]
fn circuit_plan_phase1_dimensional_micro_and_param_fitting() {
    use wrelac::compile_ir_module;
    use wrelac::ir::{Interpreter, RtVal};
    use wrelac::micro::*;

    // 1. Physically valid gravity + drag + Hooke spring passes validate_dimensional
    let valid_law = MicroProg::new(vec![
        MicroOp::PushParam(0), // ACCEL (gravity)
        MicroOp::AddAy,
        MicroOp::PushVy,       // VEL
        MicroOp::PushParam(2), // INV_T (drag)
        MicroOp::Q16Mul,       // VEL * INV_T = ACCEL
        MicroOp::AddAy,
        MicroOp::PushY,        // LEN
        MicroOp::PushParam(4), // INV_T2 (spring)
        MicroOp::Q16Mul,       // LEN * INV_T2 = ACCEL
        MicroOp::AddAy,
    ]);
    valid_law
        .validate_dimensional(&DEFAULT_PARAM_DIMS)
        .expect("physically consistent gravity+drag+spring must pass dimensional validation");

    // 2. Dimensionally invalid programs MUST be rejected
    let bad_len_plus_vel = MicroProg::new(vec![MicroOp::PushX, MicroOp::PushVx, MicroOp::Add, MicroOp::AddAx]);
    assert!(bad_len_plus_vel.validate_dimensional(&DEFAULT_PARAM_DIMS).is_err());

    let bad_len_into_accel = MicroProg::new(vec![MicroOp::PushY, MicroOp::AddAy]);
    assert!(bad_len_into_accel.validate_dimensional(&DEFAULT_PARAM_DIMS).is_err());

    let bad_non_scalar_cond = MicroProg::new(vec![
        MicroOp::PushX,        // LEN (not SCALAR!)
        MicroOp::PushParam(0), // ACCEL
        MicroOp::PushParam(1), // ACCEL
        MicroOp::Select,
        MicroOp::AddAy,
    ]);
    assert!(bad_non_scalar_cond.validate_dimensional(&DEFAULT_PARAM_DIMS).is_err());

    // Polymorphic zero comparison `y > 0` -> SCALAR is valid
    let valid_zero_cmp = MicroProg::new(vec![
        MicroOp::PushY,
        MicroOp::PushConst(0),
        MicroOp::StepGt,
        MicroOp::SetGate,
    ]);
    valid_zero_cmp
        .validate_dimensional(&DEFAULT_PARAM_DIMS)
        .expect("y > 0 -> gate must pass dimensional validation");

    // 3. Canonical redundancy masks: double Neg, self-Sub, and non-canonical commutative order blocked
    let mut st = MicroDecodeState::new(DEFAULT_PARAM_DIMS, true);
    st.push_op(MicroOp::PushX).unwrap();
    st.push_op(MicroOp::Neg).unwrap();
    assert!(!st.is_valid_next_op(MicroOp::Neg, 4), "Neg after Neg must be masked");
    assert!(!st.is_valid_next_op(MicroOp::Abs, 4), "Abs after Neg must be masked");

    let mut st_sub = MicroDecodeState::new(DEFAULT_PARAM_DIMS, true);
    st_sub.push_op(MicroOp::PushX).unwrap();
    st_sub.push_op(MicroOp::PushX).unwrap();
    assert!(!st_sub.is_valid_next_op(MicroOp::Sub, 4), "x - x must be masked");
    assert!(!st_sub.is_valid_next_op(MicroOp::Min, 4), "min(x, x) must be masked");

    // 4. Valid-branching reduction measurement: unmasked vs. dimensional+canonical
    let vocab = default_micro_vocab();
    let mut unmasked_sum = 0usize;
    let mut dim_sum = 0usize;
    let mut canon_sum = 0usize;
    let mut samples_measured = 0usize;
    let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
    for _ in 0..40 {
        let mut dec = MicroDecodeState::new(DEFAULT_PARAM_DIMS, true);
        let len = 8usize;
        for step in 0..len {
            let rem = len - step;
            let n_unmasked = vocab
                .iter()
                .filter(|&&op| is_valid_next_op(op, dec.depth(), rem))
                .count();
            let mut dec_nocanon = dec.clone();
            dec_nocanon.canonical_pruning = false;
            let n_dim = dec_nocanon
                .valid_op_mask(&vocab, rem)
                .into_iter()
                .filter(|&b| b)
                .count();
            let mask_canon = dec.valid_op_mask(&vocab, rem);
            let valid_canon: Vec<MicroOp> = vocab
                .iter()
                .zip(&mask_canon)
                .filter_map(|(&op, &ok)| ok.then_some(op))
                .collect();
            unmasked_sum += n_unmasked;
            dim_sum += n_dim;
            canon_sum += valid_canon.len();
            samples_measured += 1;
            if valid_canon.is_empty() {
                break;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let chosen = valid_canon[(rng as usize) % valid_canon.len()];
            dec.push_op(chosen).unwrap();
        }
    }
    assert!(samples_measured > 100);
    assert!(
        dim_sum < unmasked_sum && canon_sum <= dim_sum,
        "expected strict branching reduction: unmasked={unmasked_sum}, dim={dim_sum}, canon={canon_sum}"
    );
    // Dimensional + canonical pruning must cut valid branching meaningfully (>= 20% reduction
    // even against the strictly deadlock-free stack-only baseline).
    assert!(
        canon_sum * 100 <= unmasked_sum * 80,
        "expected >=20% branching reduction: unmasked={unmasked_sum}, canon={canon_sum}"
    );

    // 5. 4-probe behavioral fingerprinting deduplicates algebraically equivalent programs
    let p_abc_1 = MicroProg::new(vec![
        MicroOp::PushParam(0),
        MicroOp::PushParam(1),
        MicroOp::Add,
        MicroOp::PushVy,
        MicroOp::PushParam(2),
        MicroOp::Q16Mul,
        MicroOp::Add,
        MicroOp::AddAy,
    ]);
    let p_abc_2 = MicroProg::new(vec![
        MicroOp::PushVy,
        MicroOp::PushParam(2),
        MicroOp::Q16Mul,
        MicroOp::PushParam(1),
        MicroOp::PushParam(0),
        MicroOp::Add,
        MicroOp::Add,
        MicroOp::AddAy,
    ]);
    let p_diff = MicroProg::new(vec![
        MicroOp::PushParam(0),
        MicroOp::PushParam(1),
        MicroOp::Sub,
        MicroOp::AddAy,
    ]);
    let fp1 = fingerprint_tier0(&p_abc_1, &FINGERPRINT_PARAMS).unwrap();
    let fp2 = fingerprint_tier0(&p_abc_2, &FINGERPRINT_PARAMS).unwrap();
    let fp3 = fingerprint_tier0(&p_diff, &FINGERPRINT_PARAMS).unwrap();
    assert_eq!(fp1, fp2, "equivalent programs must share identical 4-probe fingerprint");
    assert_ne!(fp1, fp3, "distinct programs must have distinct 4-probe fingerprints");

    // 6. Dual-number parameter fitting recovers ground-truth gravity, drag & spring constants!
    let true_params: [i32; MICRO_NUM_PARAMS] = [
        -642253, // -9.80 Q16 (gravity)
        0,
        -26214,  // -0.40 Q16 (drag)
        0,
        -98304,  // -1.50 Q16 (spring)
        0,
        0,
        0,
    ];
    let samples: Vec<(MicroState, MicroDeltas)> = FINGERPRINT_PROBES
        .iter()
        .map(|&s| (s, eval_tier0_with_params(&valid_law, &s, &true_params).unwrap()))
        .collect();
    let (fitted, init_mse, final_mse) =
        fit_params_dual(&valid_law, &samples, [0; MICRO_NUM_PARAMS], 500, 0.4).unwrap();
    assert!(
        final_mse < init_mse * 1e-4 && final_mse < 1e-4,
        "expected strong parameter convergence: init_mse={init_mse}, final_mse={final_mse}"
    );
    assert!((fitted[0] - true_params[0]).abs() < 256, "gravity mismatch: {} vs {}", fitted[0], true_params[0]);
    assert!((fitted[2] - true_params[2]).abs() < 256, "drag mismatch: {} vs {}", fitted[2], true_params[2]);
    assert!((fitted[4] - true_params[4]).abs() < 256, "spring mismatch: {} vs {}", fitted[4], true_params[4]);

    // 7. Tier-0 vs Tier-1 parity with baked `Param(u8)` values
    let st0 = FINGERPRINT_PROBES[0];
    let d_t0 = eval_tier0_with_params(&valid_law, &st0, &true_params).unwrap();
    let ir_mod = lower_micro_to_ir_with_params(&valid_law, &true_params).unwrap();
    let compiled = compile_ir_module(ir_mod.clone(), &CompileOptions::default()).unwrap();
    assert!(compiled.audit.unwrap().is_compliant());
    let mut interp = Interpreter::new(&ir_mod);
    let in_base = ir_mod.layout.buffer("micro_in").unwrap().base as usize;
    let out_base = ir_mod.layout.buffer("micro_out").unwrap().base as usize;
    for (i, v) in st0.to_array().iter().enumerate() {
        interp.mem[in_base + i * 4..in_base + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    interp.call(&ir_mod, "eval_micro", &[]).unwrap();
    let mut got = [0i32; 5];
    for i in 0..5 {
        got[i] = i32::from_le_bytes(interp.mem[out_base + i * 4..out_base + i * 4 + 4].try_into().unwrap());
    }
    assert_eq!(got, d_t0.to_array(), "Param(u8) Tier-0 vs Tier-1 IR mismatch");

    // Verify 20-tick rollout with params matches Tier-0 bit-for-bit
    let mut st_t0 = st0;
    rollout_tier0_with_params(&valid_law, &mut st_t0, &true_params, 20, 0).unwrap();
    let st_base = ir_mod.layout.buffer("micro_state").unwrap().base as usize;
    for (i, v) in st0.to_array().iter().enumerate() {
        interp.mem[st_base + i * 4..st_base + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    interp.call(&ir_mod, "rollout_micro", &[RtVal::I32(20), RtVal::I32(0)]).unwrap();
    let mut got_st = [0i32; 9];
    for i in 0..9 {
        got_st[i] = i32::from_le_bytes(interp.mem[st_base + i * 4..st_base + i * 4 + 4].try_into().unwrap());
    }
    assert_eq!(got_st, st_t0.to_array(), "Param(u8) rollout Tier-0 vs Tier-1 mismatch");
}

#[test]
fn circuit_plan_phase3_tnum_capabilities_tropical_lut4_and_i16x8() {
    use wrelac::ir::{analyze_tnum_intervals, Interpreter, Interval, RtVal, Tnum};

    // 1. Exhaustive / fuzzed soundness check of Linux eBPF Tnum transfer equations (1,000 random pairs)
    let mut rng: u64 = 0xDEAD_BEEF_CAFE_BABEu64;
    let mut next_u32 = || -> u32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng as u32
    };
    let contains = |t: Tnum, x: u32| -> bool {
        assert_eq!(t.value & t.mask, 0, "tnum invariant (value & mask) == 0 violated!");
        ((x as u64) & !t.mask) == t.value
    };
    for _ in 0..1000 {
        let a = next_u32();
        let b = next_u32();
        let ma = (next_u32() & 0x0F0F_0F0F) as u64;
        let mb = (next_u32() & 0x00FF_00FF) as u64;
        let ta = Tnum { value: (a as u64) & !ma, mask: ma };
        let tb = Tnum { value: (b as u64) & !mb, mask: mb };
        assert!(contains(ta, a) && contains(tb, b));
        assert!(contains(ta.add(tb), a.wrapping_add(b)), "tnum_add unsound!");
        assert!(contains(ta.sub(tb), a.wrapping_sub(b)), "tnum_sub unsound!");
        assert!(contains(ta.and(tb), a & b), "tnum_and unsound!");
        assert!(contains(ta.or(tb), a | b), "tnum_or unsound!");
        assert!(contains(ta.xor(tb), a ^ b), "tnum_xor unsound!");
        let sh = next_u32() & 31;
        assert!(contains(ta.shl(sh), a.wrapping_shl(sh)), "tnum_shl unsound!");
        assert!(contains(ta.shr_u(sh), a.wrapping_shr(sh)), "tnum_shr_u unsound!");
        assert!(contains(ta.shr_s(sh), ((a as i32).wrapping_shr(sh)) as u32), "tnum_shr_s unsound!");
        let tj = ta.join(tb);
        assert!(contains(tj, a) && contains(tj, b), "tnum_join unsound!");
    }

    // 2. Orthogonal capability checker accepts valid @comb / @linear / @tropical / @lut4 and rejects violations
    let opts = CompileOptions::default();
    let valid_caps = "
        @comb @linear
        export fn lin_mix(a: i32, b: i32) -> i32 {
            (a * 3) + (b << 2) - a
        }
        @comb @tropical
        export fn trop_dist(x: i32, y: i32) -> i32 {
            let cx: i32 = clamp(x, -1000, 1000);
            let cy: i32 = clamp(y, -1000, 1000);
            min(cx + 50, cy + 50)
        }
        @comb @lut4
        export fn lut_fn(x: i32) -> i32 {
            let k: i32 = x & 15;
            clamp(((k * k) - (k * 3)) >> 1, -120, 120)
        }
    ";
    let comp_caps = compile_source(valid_caps, "valid_caps.Wrela", &opts).expect("valid capabilities must compile");
    let rep = comp_caps.audit.as_ref().expect("audit");
    assert!(rep.is_compliant());
    assert!(
        comp_caps.opt_stats.tropical_rewrites >= 1,
        "expected overflow-guarded tropical distributivity rewrite, stats={:?}",
        comp_caps.opt_stats
    );
    assert!(
        comp_caps.opt_stats.lut4_lowered >= 1,
        "expected @lut4 swizzle lowering, stats={:?}",
        comp_caps.opt_stats
    );
    assert!(
        rep.op_counts.get("i8x16.swizzle").copied().unwrap_or(0) >= 1,
        "expected i8x16.swizzle in audited WASM op_counts: {:?}",
        rep.op_counts
    );

    // Rejections with exact actionable diagnostics:
    let bad_linear = "
        @linear export fn bad_l(a: i32, b: i32) -> i32 { min(a, b) }
    ";
    assert!(compile_source(bad_linear, "bad_l.Wrela", &opts).unwrap_err().contains("CAPABILITY VIOLATION in @linear"));

    let bad_tropical = "
        @tropical export fn bad_t(a: i32, b: i32) -> i32 { a * b }
    ";
    assert!(compile_source(bad_tropical, "bad_t.Wrela", &opts).unwrap_err().contains("CAPABILITY VIOLATION in @tropical"));

    let bad_comb = "
        state buffer s[4]: i32;
        @comb export fn bad_c(x: i32) -> i32 { if x > 0 { 1 } else { 2 } }
    ";
    assert!(compile_source(bad_comb, "bad_c.Wrela", &opts).unwrap_err().contains("CAPABILITY VIOLATION in @comb"));

    // 3. `i16x8` SIMD narrowing on bounded `par_for` loops (both `u16` and clamped `i32`!)
    let narrow_src = "
        state buffer src[20]: i32;
        state buffer dst[20]: i32;
        export fn run_narrow() {
            par_for i in 0..20 {
                let v: i32 = clamp(src[i], -1000, 1000);
                dst[i] = min(v + 50, 500);
            }
        }
    ";
    let opts_o0 = CompileOptions { opt_level: OptLevel::O0, ..Default::default() };
    let comp_o0 = compile_source(narrow_src, "narrow.Wrela", &opts_o0).unwrap();
    let comp_o2 = compile_source(narrow_src, "narrow.Wrela", &opts).unwrap();
    assert!(comp_o2.audit.as_ref().unwrap().is_compliant());
    assert!(
        comp_o2.opt_stats.par_for_narrowed_i16x8 >= 1,
        "expected i16x8 SIMD narrowing on clamped par_for, stats={:?}",
        comp_o2.opt_stats
    );
    assert!(
        comp_o2.audit.as_ref().unwrap().op_counts.get("i16x8.add").copied().unwrap_or(0) >= 1
            || comp_o2.audit.as_ref().unwrap().op_counts.get("i16x8.min_s").copied().unwrap_or(0) >= 1,
        "expected i16x8 SIMD instructions in narrowed WASM: {:?}",
        comp_o2.audit.as_ref().unwrap().op_counts
    );

    // Verify 0-LSB IR Interpreter parity on lut_fn, trop_dist, and run_narrow (including extreme i32::MIN/MAX!)
    let ir_mod = wrelac::compile_source_to_ir(valid_caps, "valid_caps.Wrela", &opts).unwrap();
    let mut interp = Interpreter::new(&ir_mod);
    for x in 0..32i32 {
        let got = interp.call(&ir_mod, "lut_fn", &[RtVal::I32(x)]).unwrap().as_i32();
        let k = x & 15;
        let exp = (((k * k) - (k * 3)) >> 1).clamp(-120, 120);
        assert_eq!(got, exp, "@lut4 swizzle mismatch on x={x}");
    }
    for (x, y) in [(-5000, 200), (10000, -10000), (0, 50), (999, 998)] {
        let got = interp.call(&ir_mod, "trop_dist", &[RtVal::I32(x), RtVal::I32(y)]).unwrap().as_i32();
        let exp = (x.clamp(-1000, 1000) + 50).min(y.clamp(-1000, 1000) + 50);
        assert_eq!(got, exp, "tropical distributivity mismatch on ({x}, {y})");
    }

    // Verify i16x8 narrowed par_for matches scalar on extreme inputs (i32::MIN, i32::MAX, boundary values)
    let ir_n_o0 = wrelac::compile_source_to_ir(narrow_src, "narrow.Wrela", &opts_o0).unwrap();
    let ir_n_o2 = wrelac::compile_source_to_ir(narrow_src, "narrow.Wrela", &opts).unwrap();
    let mut i0 = Interpreter::new(&ir_n_o0);
    let mut i2 = Interpreter::new(&ir_n_o2);
    let sb = ir_n_o0.layout.buffer("src").unwrap().base as usize;
    let db = ir_n_o0.layout.buffer("dst").unwrap().base as usize;
    let test_vals: [i32; 20] = [
        i32::MIN, i32::MAX, -32769, -32768, -1001, -1000, -500, -1, 0, 1,
        449, 450, 451, 500, 999, 1000, 1001, 32767, 32768, 123456,
    ];
    for (idx, &v) in test_vals.iter().enumerate() {
        i0.mem[sb + idx * 4..sb + idx * 4 + 4].copy_from_slice(&v.to_le_bytes());
        i2.mem[sb + idx * 4..sb + idx * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    i0.call(&ir_n_o0, "run_narrow", &[]).unwrap();
    i2.call(&ir_n_o2, "run_narrow", &[]).unwrap();
    assert_eq!(
        &i0.mem[db..db + 80],
        &i2.mem[db..db + 80],
        "i16x8 narrowed par_for diverged from scalar -O0 on extreme inputs!"
    );

    // Silence unused imports if needed and double-check analyze_tnum_intervals directly
    let abs = analyze_tnum_intervals(&ir_mod.funcs[0]);
    assert!(abs.values().all(|a| a.iv.lo <= a.iv.hi && (a.tnum.value & a.tnum.mask) == 0));
    let _ = (comp_o0.wasm_bytes.len(), Interval::TOP_I32);
}

#[test]
fn circuit_plan_phase4_coi_slicing_buffer_fusion_and_temporal_fusion() {
    use wrelac::ir::{compute_wcet, Interpreter, RtVal};
    use wrelac::ir_opt::OptFlags;
    use wrelac::slice::count_block_ops;
    use wrelac::{compile_source_to_ir, compile_source_with_flags};

    let opts = CompileOptions::default();
    let opts_o0 = CompileOptions { opt_level: OptLevel::O0, ..Default::default() };

    // 1. Cone-of-Influence (COI) Output Slicing (`@slice(goal_out)`)
    let coi_src = "
        state buffer ball_y[1]: i32;
        state buffer ball_vy[1]: i32;
        state buffer unrelated_grid[32]: i32;
        output buffer goal_out[1]: i32;
        output buffer pixels[32]: i32;

        @slice(goal_out)
        export fn sim_step() {
            // Relevant physics subsystem (cross-tick feedback: ball_vy <-> ball_y -> goal_out)
            ball_vy[0] = ball_vy[0] - 10;
            ball_y[0] = ball_y[0] + ball_vy[0];
            if ball_y[0] < 0 {
                ball_y[0] = 0;
                ball_vy[0] = -(ball_vy[0] >> 1);
            }
            goal_out[0] = if ball_y[0] < 50 { 1 } else { 0 };

            // Completely unrelated heavy rendering/grid subsystem
            for i in 0..32 {
                unrelated_grid[i] = (unrelated_grid[i] * 3 + i) ^ 17;
                pixels[i] = unrelated_grid[i] + 99;
            }
        }
    ";
    let comp_coi = compile_source(coi_src, "coi.Wrela", &opts).expect("compile COI");
    assert!(comp_coi.audit.as_ref().unwrap().is_compliant());
    assert!(
        comp_coi.opt_stats.coi_ops_removed >= 10,
        "expected COI to slice away unrelated_grid/pixels loops, got {:?}",
        comp_coi.opt_stats
    );

    let ir_coi = compile_source_to_ir(coi_src, "coi.Wrela", &opts).unwrap();
    let fi_full = ir_coi.fn_by_name("sim_step").unwrap();
    let fi_slice = ir_coi.fn_by_name("slice_sim_step").unwrap();
    let ops_full = count_block_ops(&ir_coi.funcs[fi_full.0 as usize].body);
    let ops_slice = count_block_ops(&ir_coi.funcs[fi_slice.0 as usize].body);
    assert!(ops_slice < ops_full, "sliced fn must be strictly smaller: {ops_slice} vs {ops_full}");
    let wcet_full = compute_wcet(&ir_coi, fi_full).unwrap();
    let wcet_slice = compute_wcet(&ir_coi, fi_slice).unwrap();
    assert!(wcet_slice * 4 < wcet_full, "expected >4x WCET reduction: slice={wcet_slice} vs full={wcet_full}");

    // Verify 0-LSB parity on `goal_out` across 20 consecutive ticks!
    let mut i_full = Interpreter::new(&ir_coi);
    let mut i_slice = Interpreter::new(&ir_coi);
    let by_base = ir_coi.layout.buffer("ball_y").unwrap().base as usize;
    let bvy_base = ir_coi.layout.buffer("ball_vy").unwrap().base as usize;
    let go_base = ir_coi.layout.buffer("goal_out").unwrap().base as usize;
    for interp in [&mut i_full, &mut i_slice] {
        interp.mem[by_base..by_base + 4].copy_from_slice(&200i32.to_le_bytes());
        interp.mem[bvy_base..bvy_base + 4].copy_from_slice(&25i32.to_le_bytes());
    }
    for tick in 0..20 {
        i_full.call(&ir_coi, "sim_step", &[]).unwrap();
        i_slice.call(&ir_coi, "slice_sim_step", &[]).unwrap();
        let g_full = i32::from_le_bytes(i_full.mem[go_base..go_base + 4].try_into().unwrap());
        let g_slice = i32::from_le_bytes(i_slice.mem[go_base..go_base + 4].try_into().unwrap());
        assert_eq!(g_full, g_slice, "COI slice goal_out diverged at tick {tick}");
    }

    // Per-pass isolation flag `--no-coi` disables slicing cleanly
    let comp_nocoi = compile_source_with_flags(
        coi_src,
        "coi.Wrela",
        &opts,
        OptFlags { enable_coi: false, ..Default::default() },
    )
    .unwrap();
    assert_eq!(comp_nocoi.opt_stats.coi_ops_removed, 0);

    // 2. Zero-Alias Cross-Subsystem `scratch` Buffer Fusion
    let fuse_buf_src = "
        input buffer src[16]: i32;
        scratch buffer tmp[16]: i32;
        output buffer dst[16]: i32;

        export fn pipeline() {
            for i in 0..16 {
                tmp[i] = (src[i] * 3) + 7;
            }
            for i in 0..16 {
                dst[i] = tmp[i] ^ 11;
            }
        }
    ";
    let comp_fb = compile_source(fuse_buf_src, "fuse_buf.Wrela", &opts).unwrap();
    assert!(comp_fb.audit.as_ref().unwrap().is_compliant());
    assert_eq!(comp_fb.opt_stats.bufs_fused, 1, "expected scratch buffer fusion");

    let ir_fb0 = compile_source_to_ir(fuse_buf_src, "fuse_buf.Wrela", &opts_o0).unwrap();
    let ir_fb2 = compile_source_to_ir(fuse_buf_src, "fuse_buf.Wrela", &opts).unwrap();
    let mut ifb0 = Interpreter::new(&ir_fb0);
    let mut ifb2 = Interpreter::new(&ir_fb2);
    let sb = ir_fb0.layout.buffer("src").unwrap().base as usize;
    let db = ir_fb0.layout.buffer("dst").unwrap().base as usize;
    for k in 0..16 {
        let v = (k as i32) * 19 - 50;
        ifb0.mem[sb + k * 4..sb + k * 4 + 4].copy_from_slice(&v.to_le_bytes());
        ifb2.mem[sb + k * 4..sb + k * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    ifb0.call(&ir_fb0, "pipeline", &[]).unwrap();
    ifb2.call(&ir_fb2, "pipeline", &[]).unwrap();
    assert_eq!(&ifb0.mem[db..db + 64], &ifb2.mem[db..db + 64], "fused scratch buffer output diverged!");

    // Negative soundness check: `state` buffer MUST NOT be eliminated by scratch fusion!
    let no_fuse_state = "
        input buffer src[16]: i32;
        state buffer persist[16]: i32;
        output buffer dst[16]: i32;
        export fn pipeline() {
            for i in 0..16 { persist[i] = src[i] + 1; }
            for i in 0..16 { dst[i] = persist[i] * 2; }
        }
    ";
    let comp_nfs = compile_source(no_fuse_state, "no_fuse_state.Wrela", &opts).unwrap();
    assert_eq!(comp_nfs.opt_stats.bufs_fused, 0, "state buffer must never be fused away!");

    // 3. Multi-Tick Temporal Fusion (`@fuse_ticks(4)`) + dynamic-alias safety
    let fuse_tick_src = "
        state buffer pos[4]: i32;
        state buffer vel[4]: i32;

        @fuse_ticks(4)
        export fn substep(idx: i32) {
            vel[0] = vel[0] - 8;
            pos[0] = pos[0] + vel[0];
            pos[idx & 3] = pos[idx & 3] + 1;
        }
    ";
    let comp_ft = compile_source(fuse_tick_src, "fuse_tick.Wrela", &opts).unwrap();
    assert!(comp_ft.audit.as_ref().unwrap().is_compliant());
    assert_eq!(comp_ft.opt_stats.ticks_fused, 1);

    let ir_ft = compile_source_to_ir(fuse_tick_src, "fuse_tick.Wrela", &opts).unwrap();
    let mut i_seq = Interpreter::new(&ir_ft);
    let mut i_fus = Interpreter::new(&ir_ft);
    let pb = ir_ft.layout.buffer("pos").unwrap().base as usize;
    let vb = ir_ft.layout.buffer("vel").unwrap().base as usize;
    for interp in [&mut i_seq, &mut i_fus] {
        interp.mem[pb..pb + 4].copy_from_slice(&1000i32.to_le_bytes());
        interp.mem[vb..vb + 4].copy_from_slice(&40i32.to_le_bytes());
    }
    // Test both idx=0 (aliases pos[0]!) and idx=2 (disjoint!)
    for idx in [0i32, 2] {
        for _ in 0..4 {
            i_seq.call(&ir_ft, "substep", &[RtVal::I32(idx)]).unwrap();
        }
        i_fus.call(&ir_ft, "fused_substep", &[RtVal::I32(idx)]).unwrap();
        let h_seq = i_seq.call(&ir_ft, "state_hash", &[]).unwrap().as_i32();
        let h_fus = i_fus.call(&ir_ft, "state_hash", &[]).unwrap().as_i32();
        assert_eq!(h_seq, h_fus, "fused_substep state_hash diverged for idx={idx}!");
    }
}

#[test]
fn circuit_plan_phase5_comptime_reflection_and_staged_evaluation() {
    use wrelac::compile_source_to_ir;
    use wrelac::ir::{Interpreter, RtVal};

    let opts = CompileOptions::default();

    let src = "
        struct Body {
            x: i32,
            y: i32,
            vy: i32,
        }

        state soa Particles[8] {
            px: i32,
            py: i32,
            vx: i32,
        }

        @comptime
        fn fib(n: i32) -> i32 {
            let mut a: i32 = 0;
            let mut b: i32 = 1;
            for i in 0..n {
                let t: i32 = a + b;
                a = b;
                b = t;
            }
            a
        }

        @comptime
        fn relu_quad(k: i32) -> i32 {
            clamp(((k * k) >> 1) - 10, -120, 120)
        }

        const BODY_BYTES: i32 = @size_of(Body);
        const VY_OFF: i32 = @offset_of(Body, vy);
        const FIB_10: i32 = fib(10);

        export fn get_meta() -> i32 {
            BODY_BYTES * 1000 + VY_OFF * 100 + @field_count(Body) * 10 + @len(Particles)
        }

        export fn get_fib10() -> i32 {
            FIB_10 + comptime { fib(6) + 1 }
        }

        export fn baked_lut(x: i32) -> i32 {
            @bake_lut4(relu_quad, x & 15)
        }

        export fn sum_body_fields(a: i32, b: i32, c: i32) -> i32 {
            let bd: Body = Body { x: a, y: b, vy: c };
            let mut acc: i32 = 0;
            comptime_for f in @fields(Body) {
                acc = acc + bd.f * (@field_index(f) + 1);
            }
            acc
        }

        export fn hash_particles() -> i32 {
            let mut h: i32 = 7;
            for i in 0..8 {
                comptime_for f in @fields(Particles) {
                    h = (h * 31) ^ Particles.f[i];
                }
            }
            h
        }

        @reversible
        export fn rev_step(a: i32) {
            Particles.px[0] += a;
        }

        comptime_assert(@size_of(Body) == 12, \"Body must be 12 bytes\");
        comptime_assert(@field_count(Particles) == 3, \"Particles must have 3 SoA fields\");
        comptime_assert(@state_bytes() >= 96, \"Particles state bytes >= 96\");
        comptime_assert(@wcet(baked_lut) > 0 && @wcet(baked_lut) <= 32, \"baked_lut must have tiny WCET\");
        comptime_assert(@op_count(get_fib10) <= 4, \"comptime fib must fold to constant\");
        comptime_assert(@is_reversible(rev_step) == 1, \"rev_step must be reversible\");
        comptime_assert(@max_erased_bits(rev_step) == 0, \"rev_step must erase 0 bits\");
    ";

    let comp = compile_source(src, "comptime.Wrela", &opts).expect("comptime reflection must compile");
    let rep = comp.audit.as_ref().expect("audit");
    assert!(rep.is_compliant());
    assert!(
        rep.op_counts.get("i8x16.swizzle").copied().unwrap_or(0) >= 1,
        "expected @bake_lut4 to emit i8x16.swizzle: {:?}",
        rep.op_counts
    );

    let ir = compile_source_to_ir(src, "comptime.Wrela", &opts).unwrap();
    let mut interp = Interpreter::new(&ir);
    assert_eq!(interp.call(&ir, "get_meta", &[]).unwrap().as_i32(), 12 * 1000 + 8 * 100 + 3 * 10 + 8);
    assert_eq!(interp.call(&ir, "get_fib10", &[]).unwrap().as_i32(), 55 + 8 + 1);
    assert_eq!(
        interp.call(&ir, "sum_body_fields", &[RtVal::I32(10), RtVal::I32(20), RtVal::I32(30)]).unwrap().as_i32(),
        10 * 1 + 20 * 2 + 30 * 3
    );
    for x in 0..16i32 {
        let got = interp.call(&ir, "baked_lut", &[RtVal::I32(x)]).unwrap().as_i32();
        let exp = (((x * x) >> 1) - 10).clamp(-120, 120);
        assert_eq!(got, exp, "@bake_lut4 mismatch on x={x}");
    }

    // Negative test: failing `comptime_assert` must reject compilation cleanly!
    let bad_assert = "
        export fn f(x: i32) -> i32 { x + 1 }
        comptime_assert(@wcet(f) == 999999, \"intentional WCET failure\");
    ";
    let err = compile_source(bad_assert, "bad_assert.Wrela", &opts).unwrap_err();
    assert!(
        err.contains("COMPTIME ASSERT FAILED") && err.contains("intentional WCET failure"),
        "unexpected error: {err}"
    );
}

#[test]
fn circuit_plan_phase6_total_reversibility_bounds_and_adjoint() {
    use wrelac::compile_source_to_ir;
    use wrelac::ir::{Interpreter, RtVal};

    let opts = CompileOptions::default();

    // 1. Zero-garbage Feistel symplectic `@reversible_step` (0 bytes in H over 200 ticks!)
    let symp_src = "
        state buffer q[1]: i32;
        state buffer p[1]: i32;

        @reversible_step
        export fn symp_step() {
            // Pure leapfrog kick/drift Feistel shears (gravity + spring force)
            p[0] = p[0] + ((-100) - (q[0] >> 4));
            q[0] = q[0] + (p[0] >> 3);
        }

        comptime_assert(@max_erased_bits(symp_step) == 0, \"symp_step must erase 0 bits\");
    ";
    let comp_s = compile_source(symp_src, "symp.Wrela", &opts).expect("compile symp");
    assert!(comp_s.audit.as_ref().unwrap().is_compliant());
    let ir_s = compile_source_to_ir(symp_src, "symp.Wrela", &opts).unwrap();
    let mut isym = Interpreter::new(&ir_s);
    let qb = ir_s.layout.buffer("q").unwrap().base as usize;
    let pb = ir_s.layout.buffer("p").unwrap().base as usize;
    isym.mem[qb..qb + 4].copy_from_slice(&50000i32.to_le_bytes());
    isym.mem[pb..pb + 4].copy_from_slice(&12345i32.to_le_bytes());
    let h0 = isym.call(&ir_s, "state_hash", &[]).unwrap().as_i32();
    for _ in 0..200 {
        isym.call(&ir_s, "symp_step_rev", &[]).unwrap();
    }
    assert_eq!(
        isym.call(&ir_s, "rev_hist_bytes", &[]).unwrap().as_i32(),
        0,
        "zero-garbage symplectic step must use 0 bytes of history H!"
    );
    let h200 = isym.call(&ir_s, "state_hash", &[]).unwrap().as_i32();
    assert_ne!(h0, h200);
    for _ in 0..200 {
        isym.call(&ir_s, "inv_symp_step", &[]).unwrap();
    }
    assert_eq!(
        isym.call(&ir_s, "state_hash", &[]).unwrap().as_i32(),
        h0,
        "200-tick zero-garbage inverse failed to restore exact initial state!"
    );

    // 2. General dissipative 3D physics `@reversible_step` (drag + clamps + inelastic floor bounce + door latch!)
    let diss_src = "
        state buffer pos[2]: i32; // x, y
        state buffer vel[2]: i32; // vx, vy
        state buffer door[1]: i32;

        @reversible_step
        export fn phys_step(push_x: i32) {
            // Drag (erases low bits) + gravity
            vel[0] = vel[0] - (vel[0] >> 4) + push_x;
            vel[1] = vel[1] - 64;
            pos[0] = clamp(pos[0] + vel[0], -100000, 100000);
            pos[1] = pos[1] + vel[1];
            // Inelastic floor bounce (non-bijective!)
            if pos[1] < 0 {
                pos[1] = 0;
                if vel[1] < 0 {
                    vel[1] = -(vel[1] >> 1);
                }
            }
            // One-way latch
            if pos[0] > 5000 {
                door[0] = 1;
            }
        }
    ";
    let comp_d = compile_source(diss_src, "diss.Wrela", &opts).expect("compile diss");
    assert!(comp_d.audit.as_ref().unwrap().is_compliant());
    let ir_d = compile_source_to_ir(diss_src, "diss.Wrela", &opts).unwrap();
    let mut id_rev = Interpreter::new(&ir_d);
    let mut id_fast = Interpreter::new(&ir_d);
    let pos_b = ir_d.layout.buffer("pos").unwrap().base as usize;
    let vel_b = ir_d.layout.buffer("vel").unwrap().base as usize;
    for interp in [&mut id_rev, &mut id_fast] {
        interp.mem[pos_b..pos_b + 4].copy_from_slice(&0i32.to_le_bytes());
        interp.mem[pos_b + 4..pos_b + 8].copy_from_slice(&4000i32.to_le_bytes());
        interp.mem[vel_b..vel_b + 4].copy_from_slice(&300i32.to_le_bytes());
        interp.mem[vel_b + 4..vel_b + 8].copy_from_slice(&120i32.to_le_bytes());
    }
    let mut hashes = Vec::with_capacity(201);
    hashes.push(id_rev.call(&ir_d, "state_hash", &[]).unwrap().as_i32());
    for t in 0..200 {
        let push = if t % 7 == 0 { 50 } else { 0 };
        id_rev.call(&ir_d, "phys_step_rev", &[RtVal::I32(push)]).unwrap();
        id_fast.call(&ir_d, "phys_step", &[RtVal::I32(push)]).unwrap();
        let hr = id_rev.call(&ir_d, "state_hash", &[]).unwrap().as_i32();
        let hf = id_fast.call(&ir_d, "state_hash", &[]).unwrap().as_i32();
        assert_eq!(hr, hf, "fast phys_step vs phys_step_rev diverged at tick {t}");
        hashes.push(hr);
    }
    let hist_used = id_rev.call(&ir_d, "rev_hist_bytes", &[]).unwrap().as_i32();
    assert!(hist_used > 0 && hist_used < 16384 * 4, "unexpected history bytes: {hist_used}");

    // Rewind 200 ticks one-by-one verifying exact state_hash at EVERY SINGLE TICK!
    for t in (0..200).rev() {
        id_rev.call(&ir_d, "inv_phys_step", &[]).unwrap();
        let h_now = id_rev.call(&ir_d, "state_hash", &[]).unwrap().as_i32();
        assert_eq!(h_now, hashes[t], "inv_phys_step diverged while rewinding to tick {t}");
    }
    assert_eq!(id_rev.call(&ir_d, "rev_hist_bytes", &[]).unwrap().as_i32(), 0);

    // 3. Single-step `@bounds_fn` interval kernel + Reverse-mode Q32 `@adjoint` vs `@diff`
    let ad_src = "
        @bounds_fn
        export fn ccd_sdf(x: i32, y: i32) -> i32 {
            let ax: i32 = abs(x - 100);
            let ay: i32 = abs(y + 50);
            max(ax, ay) - 200
        }

        @diff
        @adjoint
        export fn energy(a: i32, b: i32, c: i32) -> i32 {
            let ab: i32 = qmul(a, b, 16);
            let s: i32 = ab + qmul(b, c, 16);
            clamp(s - (c >> 1), -2000000, 2000000)
        }
    ";
    let comp_ad = compile_source(ad_src, "ad.Wrela", &opts).expect("compile bounds_fn + adjoint");
    assert!(comp_ad.audit.as_ref().unwrap().is_compliant());
    let ir_ad = compile_source_to_ir(ad_src, "ad.Wrela", &opts).unwrap();
    let mut iad = Interpreter::new(&ir_ad);

    // Check `@bounds_fn`: conservative [lo, hi] must enclose every concrete (x, y) in box
    let packed = iad
        .call(&ir_ad, "bounds_ccd_sdf", &[RtVal::I32(50), RtVal::I32(180), RtVal::I32(-90), RtVal::I32(30)])
        .unwrap()
        .as_i64();
    let b_lo = (packed as u32) as i32;
    let b_hi = ((packed >> 32) as u32) as i32;
    assert!(b_lo <= b_hi);
    for x in (50..=180).step_by(13) {
        for y in (-90..=30).step_by(12) {
            let v = iad.call(&ir_ad, "ccd_sdf", &[RtVal::I32(x), RtVal::I32(y)]).unwrap().as_i32();
            assert!(
                v >= b_lo && v <= b_hi,
                "bounds_ccd_sdf [{b_lo}, {b_hi}] failed to enclose ccd_sdf({x}, {y}) = {v}"
            );
        }
    }

    // Check `@adjoint` (reverse-mode i64 Q32) matches forward `@diff` on all 3 params!
    let (a, b, c) = (98304i32, -49152i32, 131072i32); // 1.5, -0.75, 2.0 in Q16
    for pidx in 0..3i32 {
        let g_rev = iad
            .call(&ir_ad, "adjoint_energy", &[RtVal::I32(a), RtVal::I32(b), RtVal::I32(c), RtVal::I32(pidx)])
            .unwrap()
            .as_i32();
        let (da, db, dc) = (
            if pidx == 0 { 65536 } else { 0 },
            if pidx == 1 { 65536 } else { 0 },
            if pidx == 2 { 65536 } else { 0 },
        );
        let g_fwd = iad
            .call(
                &ir_ad,
                "diff_energy",
                &[RtVal::I32(a), RtVal::I32(da), RtVal::I32(b), RtVal::I32(db), RtVal::I32(c), RtVal::I32(dc)],
            )
            .unwrap()
            .as_i32();
        assert!(
            (g_rev - g_fwd).abs() <= 2,
            "adjoint_energy vs diff_energy mismatch on param {pidx}: rev={g_rev}, fwd={g_fwd}"
        );
    }
}

#[test]
fn circuit_plan_hardening_fuel_lut4_self_alias_and_all_rev_widths() {
    use wrelac::compile_source_to_ir;
    use wrelac::ir::Interpreter;

    let opts = CompileOptions::default();

    // 1. Real comptime fuel metering: infinite loop in `@comptime fn` MUST terminate with fuel error!
    let inf_comptime = "
        @comptime fn hang(x: i32) -> i32 {
            let mut acc: i32 = x;
            while 1 == 1 {
                acc = acc + 1;
            }
            acc
        }
        export fn f() -> i32 { hang(1) }
    ";
    let err = compile_source(inf_comptime, "inf.Wrela", &opts).unwrap_err();
    assert!(
        err.contains("fuel exhausted"),
        "infinite @comptime fn must fail with fuel exhausted, got: {err}"
    );

    // 2. Fail-closed `@lut4`: unbounded output MUST be rejected (no TOP_I32 loophole!)
    let bad_lut4 = "
        @lut4
        export fn bad_lut(x: i32) -> i32 {
            x * 1000
        }
    ";
    let err2 = compile_source(bad_lut4, "bad_lut.Wrela", &opts).unwrap_err();
    assert!(
        err2.contains("CAPABILITY VIOLATION in @lut4"),
        "unbounded @lut4 output must be rejected fail-closed, got: {err2}"
    );

    // 3. Self-aliasing `s[0] = s[0] + s[0]` MUST report 32 erased bits (NOT 0!) and rewind via H
    let alias_src = "
        state buffer s[2]: i32;
        @reversible_step
        export fn double_s() {
            s[0] = s[0] + s[0];
        }
        comptime_assert(@max_erased_bits(double_s) == 32, \"self-aliasing s[0]=s[0]+s[0] must erase 32 bits\");
    ";
    let comp_a = compile_source(alias_src, "alias.Wrela", &opts).expect("compile alias");
    assert!(comp_a.audit.as_ref().unwrap().is_compliant());
    let ir_a = compile_source_to_ir(alias_src, "alias.Wrela", &opts).unwrap();
    let mut ia = Interpreter::new(&ir_a);
    let sb = ir_a.layout.buffer("s").unwrap().base as usize;
    // Pick a value whose MSB is set (`0x4000_0001`), so `s[0] + s[0]` truly erases bit 31!
    let orig_s0: i32 = 0x4000_0001;
    ia.mem[sb..sb + 4].copy_from_slice(&orig_s0.to_le_bytes());
    ia.call(&ir_a, "double_s_rev", &[]).unwrap();
    assert!(ia.call(&ir_a, "rev_hist_bytes", &[]).unwrap().as_i32() > 0);
    ia.call(&ir_a, "inv_double_s", &[]).unwrap();
    assert_eq!(i32::from_le_bytes(ia.mem[sb..sb + 4].try_into().unwrap()), orig_s0);
    assert_eq!(ia.call(&ir_a, "rev_hist_bytes", &[]).unwrap().as_i32(), 0);

    // 4. All 5 MemKind widths (`u8`, `u16`, `i32`, `i64`, `v128`, including unaligned u8/u16 indices)
    //    under `@reversible_step` MUST rewind bit-for-bit, AND underflow / H-overflow MUST trap!
    let mixed_src = "
        state buffer b8[8]: u8;
        state buffer b16[8]: u16;
        state buffer b32[4]: i32;
        state buffer b64[2]: i64;
        state buffer bv[2]: v128;

        @reversible_step
        export fn mixed_step() {
            b8[1] = (b8[1] * 3 + 7) & 255;
            b8[3] = (b8[3] ^ 91) & 255;
            b16[1] = (b16[1] * 5 + 1234) & 65535;
            b16[3] = (b16[3] >> 1) + 77;
            b32[0] = (b32[0] * 13) >> 2;
            b64[1] = (b64[1] * 7) ^ 1234567890123;
            bv[0] = i32x4_add(bv[0], i32x4_splat(17));
        }
    ";
    let comp_m = compile_source(mixed_src, "mixed.Wrela", &opts).expect("compile mixed widths");
    assert!(comp_m.audit.as_ref().unwrap().is_compliant());
    let ir_m = compile_source_to_ir(mixed_src, "mixed.Wrela", &opts).unwrap();
    let mut im = Interpreter::new(&ir_m);

    // Seed non-zero bit patterns across all 5 buffers (including neighbor bytes to verify zero corruption!)
    let p8 = ir_m.layout.buffer("b8").unwrap().base as usize;
    let p16 = ir_m.layout.buffer("b16").unwrap().base as usize;
    let p32 = ir_m.layout.buffer("b32").unwrap().base as usize;
    let p64 = ir_m.layout.buffer("b64").unwrap().base as usize;
    let pv = ir_m.layout.buffer("bv").unwrap().base as usize;
    for i in 0..8 {
        im.mem[p8 + i] = 0xA0 + i as u8;
    }
    for i in 0..8 {
        let v: u16 = 0xBEE0 + i as u16;
        im.mem[p16 + i * 2..p16 + i * 2 + 2].copy_from_slice(&v.to_le_bytes());
    }
    im.mem[p32..p32 + 4].copy_from_slice(&0x1234_5678i32.to_le_bytes());
    im.mem[p64 + 8..p64 + 16].copy_from_slice(&0x0102_0304_0506_0708i64.to_le_bytes());
    let orig_v: i128 = 0x11223344_55667788_99AABBCC_DDEEFF00u128 as i128;
    im.mem[pv..pv + 16].copy_from_slice(&orig_v.to_le_bytes());

    let snap_state_before: Vec<u8> = im.mem[..ir_m.layout.state.base as usize + ir_m.layout.state.len as usize].to_vec();
    let h_before = im.call(&ir_m, "state_hash", &[]).unwrap().as_i32();

    // Underflow check: calling `inv_mixed_step` on empty history MUST trap!
    let underflow_err = im.call(&ir_m, "inv_mixed_step", &[]).unwrap_err();
    assert!(
        underflow_err.contains("trap"),
        "inv_mixed_step on empty H must trap, got: {underflow_err}"
    );

    // Run 40 forward steps, verify state mutated, then 40 reverse steps, verify exact byte-for-byte state restore!
    for _ in 0..40 {
        im.call(&ir_m, "mixed_step_rev", &[]).unwrap();
    }
    let h_after = im.call(&ir_m, "state_hash", &[]).unwrap().as_i32();
    assert_ne!(h_before, h_after);
    let hist_bytes = im.call(&ir_m, "rev_hist_bytes", &[]).unwrap().as_i32();
    assert!(hist_bytes > 0);

    for _ in 0..40 {
        im.call(&ir_m, "inv_mixed_step", &[]).unwrap();
    }
    assert_eq!(im.call(&ir_m, "rev_hist_bytes", &[]).unwrap().as_i32(), 0);
    assert_eq!(im.call(&ir_m, "state_hash", &[]).unwrap().as_i32(), h_before);
    let snap_state_after = &im.mem[..ir_m.layout.state.base as usize + ir_m.layout.state.len as usize];
    assert_eq!(
        snap_state_after,
        snap_state_before.as_slice(),
        "all 5 MemKind widths (u8, u16, i32, i64, v128) and neighbor bytes must restore bit-exact!"
    );

    // Overflow check: stepping past 64 KiB `H` capacity (~650 steps of ~104 B/step) MUST trap cleanly!
    let mut trapped = false;
    for _ in 0..1000 {
        if let Err(e) = im.call(&ir_m, "mixed_step_rev", &[]) {
            assert!(e.contains("trap"), "H overflow must trap cleanly, got: {e}");
            trapped = true;
            break;
        }
    }
    assert!(trapped, "overflowing 64 KiB history buffer H must trap!");
}

#[test]
fn adversarial_reaudit_compiler_soundness_regressions() {
    use wrelac::compile_source_to_ir;
    use wrelac::ir::{Interpreter, RtVal};
    use wrelac::micro::{
        default_micro_vocab, eval_tier0_dual_param, eval_tier0_with_params, fit_params_dual,
        is_valid_next_op, MicroDeltas, MicroOp, MicroProg, MicroState, MICRO_NUM_PARAMS,
    };

    let o2 = CompileOptions {
        opt_level: OptLevel::O2,
        ..CompileOptions::default()
    };

    // 1. Capability bypass negative tests: @comb calling non-@comb, @linear abs/clz, @lut4 early return
    let bad_comb_call = "
        state buffer s[4]: i32;
        fn mutator(x: i32) -> i32 { s[0] = x; x }
        @comb
        export fn sneaky(x: i32) -> i32 { mutator(x) }
    ";
    assert!(
        compile_source(bad_comb_call, "bad_comb.Wrela", &o2).is_err(),
        "@comb must reject call to non-@comb function"
    );

    let bad_linear_abs = "
        @linear
        export fn lin_abs(x: i32) -> i32 { abs(x) }
    ";
    assert!(
        compile_source(bad_linear_abs, "bad_lin.Wrela", &o2).is_err(),
        "@linear must reject nonlinear unary op abs()"
    );

    let bad_lut4_early_ret = "
        @lut4
        export fn lut_early(x: i32) -> i32 {
            return (x & 15) * 1000;
        }
    ";
    assert!(
        compile_source(bad_lut4_early_ret, "bad_lut.Wrela", &o2).is_err(),
        "@lut4 must reject out-of-range early return"
    );

    // 2. Pure-module inline IR queries at -O2 must NOT return 0 (regression: stub auto-inline)
    let pure_query_src = "
        export fn kernel(x: i32) -> i32 { (x * 7) + (x >> 2) }
        export fn q_ops() -> i32 { @op_count(kernel) }
        export fn q_wcet() -> i32 { @wcet(kernel) }
        comptime_assert(@wcet(kernel) > 0 && @op_count(kernel) > 0);
    ";
    let ir_pq = compile_source_to_ir(pure_query_src, "pure_q.Wrela", &o2).expect("compile pure_q");
    let mut ipq = Interpreter::new(&ir_pq);
    let q_ops = ipq.call(&ir_pq, "q_ops", &[]).unwrap().as_i32();
    let q_wcet = ipq.call(&ir_pq, "q_wcet", &[]).unwrap().as_i32();
    assert!(q_ops > 0, "pure-module -O2 @op_count must be > 0, got {q_ops}");
    assert!(q_wcet > 0, "pure-module -O2 @wcet must be > 0, got {q_wcet}");

    // 3. comptime_assert(@wcet(unbounded) <= 1000) MUST FAIL (regression: -1 <= 1000)
    let inf_wcet_src = "
        export fn loopy(n: i32) -> i32 {
            let mut x: i32 = n;
            while x > 0 { x = x - 1; }
            x
        }
        comptime_assert(@wcet(loopy) <= 1000);
    ";
    assert!(
        compile_source(inf_wcet_src, "inf_wcet.Wrela", &o2).is_err(),
        "comptime_assert(@wcet(unbounded) <= 1000) must fail!"
    );

    // 4. @size_of struct tail alignment padding & @comptime fn alongside unrelated state buffers
    let comptime_mixed_src = "
        struct Mixed { a: i32, b: u8 }
        state buffer unrelated_state[8]: i32;
        @comptime fn sq(n: i32) -> i32 { n * n }
        export fn touch_state(v: i32) { unrelated_state[0] = v; }
        export fn mixed_sz() -> i32 { @size_of(Mixed) }
        export fn sq5() -> i32 { sq(5) }
        comptime_assert(@size_of(Mixed) == 8);
    ";
    let ir_cm = compile_source_to_ir(comptime_mixed_src, "cm.Wrela", &o2).expect("compile cm");
    let mut icm = Interpreter::new(&ir_cm);
    assert_eq!(icm.call(&ir_cm, "mixed_sz", &[]).unwrap().as_i32(), 8);
    assert_eq!(icm.call(&ir_cm, "sq5", &[]).unwrap().as_i32(), 25);

    // 5. load_program_in_memory preserves `soa` declarations
    let mut vfs = HashMap::new();
    vfs.insert(
        "particles.Wrela".to_string(),
        "state soa Body[4] { x: i32, v: i32 }".to_string(),
    );
    let main_vfs = r#"
        use "particles.Wrela";
        export fn step() -> i32 {
            Body.x[0] = Body.x[0] + Body.v[0] + 1;
            Body.x[0]
        }
    "#;
    let vfs_out = wrelac::compile_in_memory("main.Wrela", main_vfs, &vfs, &o2)
        .expect("in-memory VFS must preserve imported `soa` declarations");
    assert!(vfs_out.audit.as_ref().unwrap().is_compliant());

    // 6. slice.rs: dead-result If with live side effect, cross-buffer WAR fusion rejection, @fuse_ticks early return
    let dead_if_src = "
        state buffer out_a[4]: i32;
        state buffer out_b[4]: i32;
        @slice(out_a)
        export fn tick(c: i32) {
            let dead_v: i32 = if c != 0 {
                out_a[0] = 11;
                99
            } else {
                out_a[0] = 22;
                88
            };
            out_b[0] = dead_v;
        }
    ";
    let ir_di = compile_source_to_ir(dead_if_src, "dead_if.Wrela", &o2).expect("compile dead_if");
    let mut idi = Interpreter::new(&ir_di);
    idi.call(&ir_di, "slice_tick", &[RtVal::I32(1)]).unwrap();
    let a_base = ir_di.layout.buffer("out_a").unwrap().base as usize;
    assert_eq!(i32::from_le_bytes(idi.mem[a_base..a_base + 4].try_into().unwrap()), 11);

    let war_fuse_src = "
        state buffer a[8]: i32;
        scratch buffer tmp[8]: i32;
        export fn rev_shift() {
            for i in 0..8 { tmp[i] = a[7 - i]; }
            for i in 0..8 { a[i] = tmp[i] + 1; }
        }
    ";
    let ir_w0 = compile_source_to_ir(war_fuse_src, "war.Wrela", &CompileOptions { opt_level: OptLevel::O0, ..CompileOptions::default() }).unwrap();
    let ir_w2 = compile_source_to_ir(war_fuse_src, "war.Wrela", &o2).unwrap();
    let mut iw0 = Interpreter::new(&ir_w0);
    let mut iw2 = Interpreter::new(&ir_w2);
    let ab = ir_w0.layout.buffer("a").unwrap().base as usize;
    for i in 0..8i32 {
        iw0.mem[ab + i as usize * 4..ab + i as usize * 4 + 4].copy_from_slice(&(i * 10).to_le_bytes());
        iw2.mem[ab + i as usize * 4..ab + i as usize * 4 + 4].copy_from_slice(&(i * 10).to_le_bytes());
    }
    iw0.call(&ir_w0, "rev_shift", &[]).unwrap();
    iw2.call(&ir_w2, "rev_shift", &[]).unwrap();
    assert_eq!(
        iw0.mem[ab..ab + 32],
        iw2.mem[ab..ab + 32],
        "cross-buffer WAR scratch loop must NOT be unsoundly fused!"
    );

    let bad_fuse_ret = "
        state buffer s[4]: i32;
        @fuse_ticks(4)
        export fn early_t(x: i32) {
            if x == 0 { return; }
            s[0] = s[0] + x;
        }
    ";
    assert!(
        compile_source(bad_fuse_ret, "bad_fuse.Wrela", &o2).is_err(),
        "@fuse_ticks must fail closed on early return"
    );

    // 7. reversible.rs: stale-load swap, forwarded Feistel, mutated local slot, early return, state-mutating helper
    let rev_adv_src = "
        state buffer p[4]: i32;
        state buffer q[4]: i32;
        state buffer r[4]: i32;

        @reversible_step
        export fn stale_swap() {
            let p0: i32 = p[0];
            let q0: i32 = q[0];
            p[0] = p0 + q0;
            q[0] = q0 + p0;
        }

        @reversible_step
        export fn fwd_symp() {
            let np: i32 = p[0] + r[0];
            p[0] = np;
            q[0] = q[0] + np;
        }

        @reversible_step
        export fn local_xor() {
            let mut tmp: i32 = p[0];
            p[0] = p[0] ^ tmp;
        }

        @reversible_step
        export fn early_exit_step(flag: i32) {
            p[0] = p[0] * 3 + 7;
            if flag != 0 {
                return;
            }
            q[0] = q[0] * 5 + 11;
        }

        fn mutate_helper() {
            p[0] = p[0] * 7 + 13;
        }

        @reversible_step
        export fn call_helper_step() {
            mutate_helper();
            q[0] = q[0] + 1;
        }

        export fn bits_stale() -> i32 { @max_erased_bits(stale_swap) }
        export fn bits_fwd() -> i32 { @max_erased_bits(fwd_symp) }
        export fn bits_local() -> i32 { @max_erased_bits(local_xor) }
    ";
    let ir_ra = compile_source_to_ir(rev_adv_src, "rev_adv.Wrela", &o2).expect("compile rev_adv");
    let mut ira = Interpreter::new(&ir_ra);
    assert!(ira.call(&ir_ra, "bits_stale", &[]).unwrap().as_i32() > 0, "stale_swap MUST report >0 erased bits");
    assert_eq!(ira.call(&ir_ra, "bits_fwd", &[]).unwrap().as_i32(), 0, "forwarded Feistel must report 0 erased bits");
    assert!(ira.call(&ir_ra, "bits_local", &[]).unwrap().as_i32() >= 32, "local_xor MUST report >=32 erased bits");

    let pb = ir_ra.layout.buffer("p").unwrap().base as usize;
    let qb = ir_ra.layout.buffer("q").unwrap().base as usize;
    let rb = ir_ra.layout.buffer("r").unwrap().base as usize;
    ira.mem[pb..pb + 4].copy_from_slice(&123i32.to_le_bytes());
    ira.mem[qb..qb + 4].copy_from_slice(&456i32.to_le_bytes());
    ira.mem[rb..rb + 4].copy_from_slice(&789i32.to_le_bytes());
    let h0 = ira.call(&ir_ra, "state_hash", &[]).unwrap().as_i32();

    // Test every single step forward + inverse back to exact `h0`!
    for &(fwd, inv, arg) in &[
        ("stale_swap_rev", "inv_stale_swap", None),
        ("fwd_symp_rev", "inv_fwd_symp", None),
        ("local_xor_rev", "inv_local_xor", None),
        ("early_exit_step_rev", "inv_early_exit_step", Some(1)),
        ("early_exit_step_rev", "inv_early_exit_step", Some(0)),
        ("call_helper_step_rev", "inv_call_helper_step", None),
    ] {
        let args = arg.map_or(vec![], |a| vec![RtVal::I32(a)]);
        ira.call(&ir_ra, fwd, &args).unwrap();
        ira.call(&ir_ra, inv, &[]).unwrap();
        assert_eq!(
            ira.call(&ir_ra, "state_hash", &[]).unwrap().as_i32(),
            h0,
            "reversible pair ({fwd}, {inv}) failed exact state restoration!"
        );
    }

    // 8. diff.rs: @bounds_fn Clamp & overflow soundness, @adjoint nested-If, Clamp(lo>hi), SatAdd, While
    let ad_adv_src = "
        @bounds_fn
        export fn clamp_dyn(x: i32, lo: i32, hi: i32) -> i32 {
            clamp(x, lo, hi)
        }

        @bounds_fn
        export fn ovf_arith(x: i32, y: i32) -> i32 {
            let a: i32 = x + y;
            let b: i32 = -x;
            abs(a) + b
        }

        @diff
        @adjoint
        export fn nested_cond(x: i32, y: i32) -> i32 {
            let c: i32 = x > 0;
            let mut acc: i32 = 0;
            if c != 0 {
                if c != 0 {
                    acc = qmul(x, y, 16) + x;
                } else {
                    acc = y;
                }
            } else {
                acc = qmul(y, y, 16);
            }
            acc
        }

        @diff
        @adjoint
        export fn clamp_inv_bounds(x: i32, lo: i32, hi: i32) -> i32 {
            clamp(x, lo, hi)
        }

        @adjoint
        export fn sat_add_grad(x: i32, y: i32) -> i32 {
            sat_add(x, y)
        }
    ";
    let ir_ad = compile_source_to_ir(ad_adv_src, "ad_adv.Wrela", &o2).expect("compile ad_adv");
    let mut iad = Interpreter::new(&ir_ad);

    // @bounds_fn Clamp([50,50], [0,0], [10,20]) must be [10, 20]
    let p_cl = iad
        .call(
            &ir_ad,
            "bounds_clamp_dyn",
            &[RtVal::I32(50), RtVal::I32(50), RtVal::I32(0), RtVal::I32(0), RtVal::I32(10), RtVal::I32(20)],
        )
        .unwrap()
        .as_i64();
    assert_eq!((p_cl as u32) as i32, 10);
    assert_eq!(((p_cl >> 32) as u32) as i32, 20);

    // @bounds_fn overflow on i32::MIN and i32::MAX must widen cleanly to [i32::MIN, i32::MAX] (never invert!)
    let p_ov = iad
        .call(
            &ir_ad,
            "bounds_ovf_arith",
            &[RtVal::I32(i32::MIN), RtVal::I32(i32::MAX), RtVal::I32(i32::MIN), RtVal::I32(i32::MAX)],
        )
        .unwrap()
        .as_i64();
    let ov_lo = (p_ov as u32) as i32;
    let ov_hi = ((p_ov >> 32) as u32) as i32;
    assert!(ov_lo <= ov_hi, "overflowed @bounds_fn inverted interval: [{ov_lo}, {ov_hi}]");
    assert_eq!((ov_lo, ov_hi), (i32::MIN, i32::MAX));

    // @adjoint nested_cond matches @diff on both c=1 and c=0
    for &(x, y) in &[(65536i32, 131072i32), (-65536i32, 131072i32)] {
        for pidx in 0..2i32 {
            let gr = iad.call(&ir_ad, "adjoint_nested_cond", &[RtVal::I32(x), RtVal::I32(y), RtVal::I32(pidx)]).unwrap().as_i32();
            let (dx, dy) = if pidx == 0 { (65536, 0) } else { (0, 65536) };
            let gf = iad.call(&ir_ad, "diff_nested_cond", &[RtVal::I32(x), RtVal::I32(dx), RtVal::I32(y), RtVal::I32(dy)]).unwrap().as_i32();
            assert_eq!(gr, gf, "nested_cond @adjoint vs @diff mismatch for ({x},{y}) p={pidx}");
        }
    }

    // @adjoint & @diff Clamp with lo > hi (lo=100, hi=50 -> result is always hi=50 => d/dx=0, d/dlo=0, d/dhi=65536)
    assert_eq!(iad.call(&ir_ad, "adjoint_clamp_inv_bounds", &[RtVal::I32(0), RtVal::I32(100), RtVal::I32(50), RtVal::I32(0)]).unwrap().as_i32(), 0);
    assert_eq!(iad.call(&ir_ad, "adjoint_clamp_inv_bounds", &[RtVal::I32(0), RtVal::I32(100), RtVal::I32(50), RtVal::I32(1)]).unwrap().as_i32(), 0);
    assert_eq!(iad.call(&ir_ad, "adjoint_clamp_inv_bounds", &[RtVal::I32(0), RtVal::I32(100), RtVal::I32(50), RtVal::I32(2)]).unwrap().as_i32(), 65536);
    assert_eq!(iad.call(&ir_ad, "diff_clamp_inv_bounds", &[RtVal::I32(0), RtVal::I32(0), RtVal::I32(100), RtVal::I32(0), RtVal::I32(50), RtVal::I32(65536)]).unwrap().as_i32(), 65536);

    // @adjoint SatAdd: 0 derivative when saturated, 65536 when unsaturated!
    assert_eq!(iad.call(&ir_ad, "adjoint_sat_add_grad", &[RtVal::I32(i32::MAX), RtVal::I32(10), RtVal::I32(0)]).unwrap().as_i32(), 0);
    assert_eq!(iad.call(&ir_ad, "adjoint_sat_add_grad", &[RtVal::I32(100), RtVal::I32(200), RtVal::I32(0)]).unwrap().as_i32(), 65536);

    // @adjoint on `while` must return clean Err (never panic!)
    let bad_adj_while = "
        @adjoint
        export fn w_adj(n: i32) -> i32 {
            let mut s: i32 = n;
            while s > 0 { s = s - 1; }
            s
        }
    ";
    assert!(compile_source(bad_adj_while, "bad_adj_w.Wrela", &o2).is_err());

    // 9. micro.rs: zero-deadlock is_valid_next_op, PushParam(8) reject, Clamp(lo>hi), stack overflow/leak, fit gate
    assert!(!is_valid_next_op(MicroOp::PushParam(8), 0, 4));
    let vocab = default_micro_vocab();
    let mut rng: u64 = 0xDEAD_BEEF_CAFE_BABEu64;
    for len in 2..=12usize {
        for _ in 0..40 {
            let mut depth = 0usize;
            for step in 0..len {
                let rem = len - step;
                let valid: Vec<MicroOp> = vocab
                    .iter()
                    .copied()
                    .filter(|&op| is_valid_next_op(op, depth, rem))
                    .collect();
                assert!(!valid.is_empty(), "is_valid_next_op deadlocked at len={len} step={step} depth={depth} rem={rem}");
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let op = valid[(rng as usize) % valid.len()];
                depth = (depth as isize + op.stack_delta()) as usize;
            }
            assert_eq!(depth, 0, "is_valid_next_op ended with non-zero depth={depth}");
        }
    }

    // Clamp with lo > hi in eval_tier0_dual_param must match eval_tier0_with_params
    let clamp_prog = MicroProg::new(vec![
        MicroOp::PushConst(0),
        MicroOp::PushParam(0),
        MicroOp::PushParam(1),
        MicroOp::Clamp,
        MicroOp::SetGate,
    ]);
    let mut cparams = [0i32; MICRO_NUM_PARAMS];
    cparams[0] = 100; // lo
    cparams[1] = 50;  // hi < lo
    let t0 = eval_tier0_with_params(&clamp_prog, &MicroState::default(), &cparams).unwrap();
    let (tv, td_lo) = eval_tier0_dual_param(&clamp_prog, &MicroState::default(), &cparams, 0).unwrap();
    let (_, td_hi) = eval_tier0_dual_param(&clamp_prog, &MicroState::default(), &cparams, 1).unwrap();
    assert_eq!(t0.gate, 50);
    assert_eq!(tv.gate, 50);
    assert_eq!(td_lo.gate, 0);
    assert_eq!(td_hi.gate, 65536);

    // Unconsumed stack & overflow errors in eval_tier0
    let leak_prog = MicroProg::new(vec![MicroOp::PushX]);
    assert!(eval_tier0_with_params(&leak_prog, &MicroState::default(), &cparams).is_err());
    let ovf_prog = MicroProg::new(vec![MicroOp::PushX; 65]);
    assert!(eval_tier0_with_params(&ovf_prog, &MicroState::default(), &cparams).is_err());

    // fit_params_dual optimizes `gate` (index 4) too!
    let gate_prog = MicroProg::new(vec![MicroOp::PushParam(6), MicroOp::SetGate]);
    let samples = vec![(
        MicroState::default(),
        MicroDeltas { gate: 65536 * 3, ..MicroDeltas::default() },
    )];
    let (fitted, init_mse, final_mse) =
        fit_params_dual(&gate_prog, &samples, [0; MICRO_NUM_PARAMS], 80, 0.25).unwrap();
    assert!(final_mse < init_mse * 0.01, "fit_params_dual must optimize gate: init={init_mse}, final={final_mse}");
    assert!((fitted[6] - 65536 * 3).abs() < 4096);
}

#[test]
fn deep_nesting_returns_error_instead_of_overflowing_the_stack() {
    let opts = CompileOptions::default();
    let src = format!(
        "@step export fn f() -> i32 {{ {} 0 {} }}",
        "(".repeat(2000),
        ")".repeat(2000)
    );
    let err = compile_source(&src, "deep_nest.Wrela", &opts)
        .expect_err("2000 nested parens must be rejected, not accepted");
    assert!(err.contains("nesting depth"), "expected a depth error, got: {err}");

    // Spaces keep the lexer from folding `&&` into one token.
    let ty_src = format!("@step export fn g(x: {}i32) -> i32 {{ 0 }}", "& ".repeat(2000));
    let err = compile_source(&ty_src, "deep_type.Wrela", &opts)
        .expect_err("2000 nested reference types must be rejected, not accepted");
    assert!(err.contains("nesting depth"), "expected a depth error, got: {err}");
}
