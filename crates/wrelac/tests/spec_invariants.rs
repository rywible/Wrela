//! Spec-invariant tests INV-13..INV-17 (see `std/spec_db.txt`).
//!
//! These pin the full-language features that live *outside* the locked Core
//! oracle (`std/wrela_spec/main.Wrela`): SIMD intrinsics are checked against
//! scalar reference computations, comptime layout queries against the exact
//! layout equations, `@bake_lut4` exhaustively against the function it bakes,
//! `comptime_for` against its manual unrolling, and the desugared
//! `clamp`/`select` sugar against its exact semantics. Execution is via the
//! Tier-0 IR interpreter at both `-O0` and `-O2` (the same pattern as
//! `compiler_tests.rs`); wasm-byte execution of the same sources is covered
//! by the DST gate (`crates/wrela-runtime/tests/dst_gate.rs`).

use wrelac::egraph::Profile;
use wrelac::ir::{Interpreter, RtVal};
use wrelac::{compile_source, compile_source_to_ir, CompileOptions, OptLevel};

fn opts(level: OptLevel) -> CompileOptions {
    CompileOptions {
        profile: Profile::Cpu,
        opt_level: level,
        bounds_checked: true,
        ..CompileOptions::default()
    }
}

/// Compile `src` to IR at both optimisation levels and run `check` on a fresh
/// interpreter for each, so every invariant below is O0/O2-differential.
fn check_both_levels<F: Fn(&mut Interpreter, &wrelac::ir::IrModule)>(src: &str, name: &str, check: F) {
    for level in [OptLevel::O0, OptLevel::O2] {
        let ir = compile_source_to_ir(src, name, &opts(level))
            .unwrap_or_else(|e| panic!("{name} must compile at {level:?}: {e}\n{src}"));
        let mut interp = Interpreter::new(&ir);
        check(&mut interp, &ir);
    }
}

fn call1(interp: &mut Interpreter, ir: &wrelac::ir::IrModule, name: &str, a: i32) -> i32 {
    interp.call(ir, name, &[RtVal::I32(a)]).unwrap().as_i32()
}

fn call2(interp: &mut Interpreter, ir: &wrelac::ir::IrModule, name: &str, a: i32, b: i32) -> i32 {
    interp
        .call(ir, name, &[RtVal::I32(a), RtVal::I32(b)])
        .unwrap()
        .as_i32()
}

// ===========================================================================
// INV-13: SIMD kernels agree with scalar reference computations, lane-exact.
// ===========================================================================
#[test]
fn inv13_simd_scalar_reference() {
    let src = r#"
        export fn simd_add_sum(x: i32, y: i32) -> i32 {
            let a: v128 = i32x4_splat(x);
            let b: v128 = i32x4_splat(y);
            let s: v128 = i32x4_add(a, b);
            i32x4_extract(s, 0) + i32x4_extract(s, 1) + i32x4_extract(s, 2) + i32x4_extract(s, 3)
        }
        export fn simd_dot_splat(x: i32, y: i32) -> i32 {
            let d: v128 = i32x4_dot_i16x8_s(i16x8_splat(x), i16x8_splat(y));
            i32x4_extract(d, 0) + i32x4_extract(d, 1) + i32x4_extract(d, 2) + i32x4_extract(d, 3)
        }
        export fn simd_shuffle_rev_byte(x: i32) -> i32 {
            let v: v128 = i8x16_splat(x);
            let sh: v128 = i8x16_shuffle(v, v, 15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
            i8x16_extract_u(sh, 0) + i8x16_extract_u(sh, 15) * 256
        }
    "#;
    // Audit must see real SIMD ops, not scalarised fallbacks.
    let out = compile_source(src, "inv13.Wrela", &opts(OptLevel::O2)).expect("INV-13 source must compile");
    let rep = out.audit.expect("audit report");
    assert!(rep.is_compliant());
    assert!(rep.op_counts.get("i32x4.dot_i16x8_s").copied().unwrap_or(0) >= 1, "{:?}", rep.op_counts);
    assert!(rep.op_counts.get("i8x16.shuffle").copied().unwrap_or(0) >= 1, "{:?}", rep.op_counts);

    check_both_levels(src, "inv13.Wrela", |interp, ir| {
        for (x, y) in [(0, 0), (7, 3), (-5, 11), (1000, -2000), (i32::MAX, 1), (i32::MIN, -1)] {
            // Scalar reference: wrapping lane add, summed over 4 lanes.
            let exp_add = x.wrapping_add(y).wrapping_mul(4);
            assert_eq!(call2(interp, ir, "simd_add_sum", x, y), exp_add, "i32x4_add x={x} y={y}");
            // Scalar reference: signed dot of splats = 4 lanes * (x*y + x*y) = 8*x*y (wrapping).
            let exp_dot = (x as i64 * y as i64 * 8) as i32;
            assert_eq!(call2(interp, ir, "simd_dot_splat", x, y), exp_dot, "i32x4_dot x={x} y={y}");
        }
        for x in [0, 1, 200, -1, 127, -128] {
            let lo = (x & 0xFF) as i32;
            assert_eq!(call1(interp, ir, "simd_shuffle_rev_byte", x), lo + lo * 256, "shuffle_rev x={x}");
        }
    });
}

// ===========================================================================
// INV-14: Comptime layout queries satisfy the exact layout equations
// (field offsets are 4-aligned, tail padding rounds size up to alignment).
// ===========================================================================
#[test]
fn inv14_comptime_layout_equations() {
    let src = r#"
        struct Body { x: i32, y: i32, vy: i32 }
        struct Mixed { a: i32, b: u8 }
        struct Bytes { a: u8, b: u8, c: i32 }
        state soa Particles[8] { px: i32, py: i32, vx: i32 }
        const BODY_BYTES: i32 = @size_of(Body);
        const VY_OFF: i32 = @offset_of(Body, vy);
        const MIXED_BYTES: i32 = @size_of(Mixed);
        const C_OFF: i32 = @offset_of(Bytes, c);
        const BYTES_BYTES: i32 = @size_of(Bytes);
        comptime_assert(@size_of(Body) == 12, "Body must be exactly 3 x i32");
        comptime_assert(@size_of(Mixed) == 8, "Mixed must tail-pad u8 to 4");
        comptime_assert(@offset_of(Bytes, c) == 4, "Bytes.c must align up past 2 x u8");
        comptime_assert(@field_count(Body) == 3, "Body field count");
        comptime_assert(@len(Particles) == 8, "Particles length");
        export fn get_meta() -> i32 {
            BODY_BYTES * 1000000 + VY_OFF * 100000 + MIXED_BYTES * 10000
                + C_OFF * 1000 + BYTES_BYTES * 100 + @field_count(Body) * 10 + @len(Particles)
        }
        export fn mixed_sz() -> i32 { @size_of(Mixed) }
    "#;
    check_both_levels(src, "inv14.Wrela", |interp, ir| {
        // Equations: size(Body)=12, offset(vy)=8, size(Mixed)=8 (tail pad),
        // offset(Bytes.c)=4 (align after 2*u8), size(Bytes)=8, fields=3, len=8.
        let exp = 12 * 1000000 + 8 * 100000 + 8 * 10000 + 4 * 1000 + 8 * 100 + 3 * 10 + 8;
        assert_eq!(interp.call(ir, "get_meta", &[]).unwrap().as_i32(), exp);
        assert_eq!(interp.call(ir, "mixed_sz", &[]).unwrap().as_i32(), 8);
    });
    // A violated layout equation must reject compilation, not silently pass.
    let bad = r#"
        struct Mixed { a: i32, b: u8 }
        export fn f() -> i32 { @size_of(Mixed) }
        comptime_assert(@size_of(Mixed) == 5, "intentional wrong size");
    "#;
    assert!(compile_source(bad, "inv14bad.Wrela", &opts(OptLevel::O0)).is_err());
}

// ===========================================================================
// INV-15: @bake_lut4(f) agrees with f on every input (exhaustive over 0..16,
// and via x & 15 masking for out-of-range x).
// ===========================================================================
#[test]
fn inv15_bake_lut4_exhaustive() {
    let src = r#"
        @comptime fn relu_quad(k: i32) -> i32 { clamp(((k * k) >> 1) - 10, -120, 120) }
        @comptime fn mix3(k: i32) -> i32 { ((k * 37) ^ (k << 3) ^ 0x5A) & 255 }
        export fn baked_lut(x: i32) -> i32 { @bake_lut4(relu_quad, x & 15) }
        export fn baked_mix(x: i32) -> i32 { @bake_lut4(mix3, x & 15) }
        export fn direct_quad(x: i32) -> i32 { relu_quad(x) }
    "#;
    let out = compile_source(src, "inv15.Wrela", &opts(OptLevel::O2)).expect("INV-15 source must compile");
    let rep = out.audit.expect("audit report");
    assert!(rep.op_counts.get("i8x16.swizzle").copied().unwrap_or(0) >= 2, "{:?}", rep.op_counts);

    check_both_levels(src, "inv15.Wrela", |interp, ir| {
        for x in -20..40i32 {
            let k = x & 15;
            let exp_q = (((k * k) >> 1) - 10).clamp(-120, 120);
            assert_eq!(call1(interp, ir, "baked_lut", x), exp_q, "bake_lut4(relu_quad) x={x}");
            let exp_m = ((k * 37) ^ (k << 3) ^ 0x5A) & 255;
            assert_eq!(call1(interp, ir, "baked_mix", x), exp_m, "bake_lut4(mix3) x={x}");
            assert_eq!(call1(interp, ir, "direct_quad", k), exp_q, "direct relu_quad k={k}");
        }
    });
}

// ===========================================================================
// INV-16: comptime_for over @fields(T) equals the manual unrolling, and the
// field indices it sees are 0,1,2,... in declaration order.
// ===========================================================================
#[test]
fn inv16_comptime_for_expansion() {
    let src = r#"
        struct Body { x: i32, y: i32, vy: i32 }
        export fn sum_body_fields(a: i32, b: i32, c: i32) -> i32 {
            let bd: Body = Body { x: a, y: b, vy: c };
            let mut acc: i32 = 0;
            comptime_for f in @fields(Body) { acc = acc + bd.f * (@field_index(f) + 1); }
            acc
        }
        export fn sum_body_manual(a: i32, b: i32, c: i32) -> i32 {
            let bd: Body = Body { x: a, y: b, vy: c };
            bd.x * 1 + bd.y * 2 + bd.vy * 3
        }
        export fn sum_field_index() -> i32 {
            let mut acc: i32 = 0;
            comptime_for f in @fields(Body) { acc = acc + @field_index(f); }
            acc
        }
    "#;
    check_both_levels(src, "inv16.Wrela", |interp, ir| {
        for (a, b, c) in [(10, 20, 30), (0, 0, 0), (-7, 5, 100), (i32::MAX, 1, -1)] {
            let via_for = interp
                .call(ir, "sum_body_fields", &[RtVal::I32(a), RtVal::I32(b), RtVal::I32(c)])
                .unwrap()
                .as_i32();
            let via_manual = interp
                .call(ir, "sum_body_manual", &[RtVal::I32(a), RtVal::I32(b), RtVal::I32(c)])
                .unwrap()
                .as_i32();
            assert_eq!(via_for, via_manual, "comptime_for expansion a={a} b={b} c={c}");
            assert_eq!(via_for, a.wrapping_mul(1).wrapping_add(b.wrapping_mul(2)).wrapping_add(c.wrapping_mul(3)));
        }
        // Indices are exactly 0+1+2 in declaration order.
        assert_eq!(interp.call(ir, "sum_field_index", &[]).unwrap().as_i32(), 3);
    });
}

// ===========================================================================
// INV-17: clamp/select sugar semantics (desugared out of the Core oracle).
// clamp(x,lo,hi) = min(max(x,lo),hi) exactly, including inverted bounds;
// select(c,t,f) = t if c != 0 else f, evaluating both arms (strict).
// ===========================================================================
#[test]
fn inv17_clamp_select_semantics() {
    let src = r#"
        state buffer ctr[1]: i32;
        export fn clamp_dyn(x: i32, lo: i32, hi: i32) -> i32 { clamp(x, lo, hi) }
        export fn clamp_lit(x: i32) -> i32 { clamp(x, -1000, 1000) }
        fn bump(x: i32) -> i32 { ctr[0] = ctr[0] + 1; x }
        export fn sel_strict(c: i32) -> i32 { select(c, bump(10), bump(20)) }
        export fn sel_val(c: i32, t: i32, f: i32) -> i32 { select(c, t, f) }
    "#;
    check_both_levels(src, "inv17.Wrela", |interp, ir| {
        let base = ir.layout.buffer("ctr").expect("ctr buffer").base as usize;
        let rd = |interp: &Interpreter| i32::from_le_bytes(interp.mem[base..base + 4].try_into().unwrap());
        for (x, lo, hi) in [(5, 0, 10), (-3, 0, 10), (99, 0, 10), (50, 100, 50), (50, 50, 50), (i32::MIN, -1000, 1000), (i32::MAX, -1000, 1000)] {
            let exp = x.max(lo).min(hi);
            let got = interp
                .call(ir, "clamp_dyn", &[RtVal::I32(x), RtVal::I32(lo), RtVal::I32(hi)])
                .unwrap()
                .as_i32();
            assert_eq!(got, exp, "clamp_dyn x={x} lo={lo} hi={hi}");
        }
        assert_eq!(call1(interp, ir, "clamp_lit", 5000), 1000);
        assert_eq!(call1(interp, ir, "clamp_lit", -5000), -1000);
        // select picks by cond != 0.
        let s = |interp: &mut Interpreter, c: i32, t: i32, f: i32| {
            interp
                .call(ir, "sel_val", &[RtVal::I32(c), RtVal::I32(t), RtVal::I32(f)])
                .unwrap()
                .as_i32()
        };
        assert_eq!(s(interp, 1, 10, 20), 10);
        assert_eq!(s(interp, 0, 10, 20), 20);
        assert_eq!(s(interp, -7, 10, 20), 10);
        // Strictness: both arms evaluate (both bump calls run) regardless of cond.
        interp.mem[base..base + 4].copy_from_slice(&7i32.to_le_bytes());
        assert_eq!(call1(interp, ir, "sel_strict", 1), 10);
        assert_eq!(rd(interp), 9, "select must evaluate both arms (ctr 7 -> 9)");
        assert_eq!(call1(interp, ir, "sel_strict", 0), 20);
        assert_eq!(rd(interp), 11, "select must evaluate both arms (ctr 9 -> 11)");
    });
}
