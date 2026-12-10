//! Single Source of Truth for Wrela Builtin Metadata (`wrelac/src/builtins.rs`).
//!
//! Centralizes builtin purity/memory-effect classification, return-type rules,
//! exact argument arities, and constant SIMD lane bounds so IR lowering, optimizer,
//! and WASM codegen never duplicate builtin tables or panic on malformed calls.

use crate::ast::Expr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinEffect {
    /// Total, side-effect-free, never reads or writes linear memory, never traps.
    Pure,
    /// Reads linear memory (may trap on out-of-bounds address, does not mutate memory).
    Load,
    /// Writes linear memory (may trap on out-of-bounds address, mutates memory).
    Store,
    /// Always traps (`trap()`).
    Trap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinRet {
    I32,
    I64,
    V128,
    Void,
    /// Matches operand 0 (e.g. `clz`, `ctz`, `popcnt`, `abs`, `rotl`, `rotr`, `sat_add`, `sat_sub`, `clamp`).
    SameAsArg0,
    /// Widens to I64 if arg 0 or arg 1 is I64, else I32 (`min`, `max`).
    Wide01,
    /// Widens to I64 if arg 1 or arg 2 is I64, else I32 (`select`).
    Wide12,
}

#[derive(Debug, Clone, Copy)]
pub struct BuiltinSpec {
    pub name: &'static str,
    pub arity: usize,
    pub effect: BuiltinEffect,
    pub ret: BuiltinRet,
    /// Optional `(arg_index, max_exclusive_lane)` for constant SIMD lane checks.
    pub lane_check: Option<(usize, u8)>,
}

const fn pure(name: &'static str, arity: usize, ret: BuiltinRet) -> BuiltinSpec {
    BuiltinSpec { name, arity, effect: BuiltinEffect::Pure, ret, lane_check: None }
}

const fn pure_lane(
    name: &'static str,
    arity: usize,
    ret: BuiltinRet,
    lane_arg: usize,
    max_lane: u8,
) -> BuiltinSpec {
    BuiltinSpec {
        name,
        arity,
        effect: BuiltinEffect::Pure,
        ret,
        lane_check: Some((lane_arg, max_lane)),
    }
}

const fn load(name: &'static str, ret: BuiltinRet) -> BuiltinSpec {
    BuiltinSpec { name, arity: 1, effect: BuiltinEffect::Load, ret, lane_check: None }
}

const fn store(name: &'static str) -> BuiltinSpec {
    BuiltinSpec {
        name,
        arity: 2,
        effect: BuiltinEffect::Store,
        ret: BuiltinRet::Void,
        lane_check: None,
    }
}

pub const BUILTINS: &[BuiltinSpec] = &[
    // Control / trap
    BuiltinSpec {
        name: "trap",
        arity: 0,
        effect: BuiltinEffect::Trap,
        ret: BuiltinRet::Void,
        lane_check: None,
    },
    // Scalar integer conversions, bitwise, saturating & fixed-point arithmetic
    pure("i32", 1, BuiltinRet::I32),
    pure("i64", 1, BuiltinRet::I64),
    pure("u64", 1, BuiltinRet::I64),
    pure("clz", 1, BuiltinRet::SameAsArg0),
    pure("ctz", 1, BuiltinRet::SameAsArg0),
    pure("popcnt", 1, BuiltinRet::SameAsArg0),
    pure("abs", 1, BuiltinRet::SameAsArg0),
    pure("rotl", 2, BuiltinRet::SameAsArg0),
    pure("rotr", 2, BuiltinRet::SameAsArg0),
    pure("min", 2, BuiltinRet::Wide01),
    pure("max", 2, BuiltinRet::Wide01),
    pure("select", 3, BuiltinRet::Wide12),
    pure("clamp", 3, BuiltinRet::I32),
    pure("sat_add", 2, BuiltinRet::I32),
    pure("sat_sub", 2, BuiltinRet::I32),
    pure("qmul", 3, BuiltinRet::I32), // qmul(a, b, frac_bits_const) -> i32((i64(a)*i64(b)) >> frac)
    pure("lt_u", 2, BuiltinRet::I32),
    pure("le_u", 2, BuiltinRet::I32),
    pure("gt_u", 2, BuiltinRet::I32),
    pure("ge_u", 2, BuiltinRet::I32),
    // Linear memory loads & stores
    load("load8u", BuiltinRet::I32),
    load("load16u", BuiltinRet::I32),
    load("load32", BuiltinRet::I32),
    load("load64", BuiltinRet::I64),
    load("v128_load", BuiltinRet::V128),
    load("v128_load32_splat", BuiltinRet::V128),
    load("v128_load64_splat", BuiltinRet::V128),
    store("store8"),
    store("store16"),
    store("store32"),
    store("store64"),
    store("v128_store"),
    // SIMD128 v128 bitops & constants
    pure("v128_const", 16, BuiltinRet::V128),
    pure("lut16", 16, BuiltinRet::V128),
    pure("v128_and", 2, BuiltinRet::V128),
    pure("v128_andnot", 2, BuiltinRet::V128),
    pure("v128_or", 2, BuiltinRet::V128),
    pure("v128_xor", 2, BuiltinRet::V128),
    pure("v128_not", 1, BuiltinRet::V128),
    pure("v128_any_true", 1, BuiltinRet::I32),
    pure("v128_select", 3, BuiltinRet::V128),
    // SIMD128 i8x16
    pure("i8x16_splat", 1, BuiltinRet::V128),
    pure("i8x16_swizzle", 2, BuiltinRet::V128),
    pure("i8x16_shuffle", 18, BuiltinRet::V128), // i8x16_shuffle(a, b, l0..l15) with lanes in 0..31
    pure("i8x16_add", 2, BuiltinRet::V128),
    pure("i8x16_sub", 2, BuiltinRet::V128),
    pure("i8x16_avgr_u", 2, BuiltinRet::V128),
    pure("i8x16_min_s", 2, BuiltinRet::V128),
    pure("i8x16_max_s", 2, BuiltinRet::V128),
    pure("i8x16_shr_u", 2, BuiltinRet::V128),
    pure("i8x16_bitmask", 1, BuiltinRet::I32),
    pure_lane("i8x16_extract_s", 2, BuiltinRet::I32, 1, 16),
    pure_lane("i8x16_extract_u", 2, BuiltinRet::I32, 1, 16),
    pure_lane("i8x16_replace", 3, BuiltinRet::V128, 1, 16),
    pure("i8x16_narrow_i16x8_u", 2, BuiltinRet::V128),
    // SIMD128 i16x8
    pure("i16x8_splat", 1, BuiltinRet::V128),
    pure("i16x8_add", 2, BuiltinRet::V128),
    pure("i16x8_sub", 2, BuiltinRet::V128),
    pure("i16x8_add_sat_s", 2, BuiltinRet::V128),
    pure("i16x8_sub_sat_s", 2, BuiltinRet::V128),
    pure("i16x8_min_s", 2, BuiltinRet::V128),
    pure("i16x8_max_s", 2, BuiltinRet::V128),
    pure("i16x8_shl", 2, BuiltinRet::V128),
    pure("i16x8_shr_s", 2, BuiltinRet::V128),
    pure("i16x8_shr_u", 2, BuiltinRet::V128),
    pure_lane("i16x8_extract_s", 2, BuiltinRet::I32, 1, 8),
    pure_lane("i16x8_extract_u", 2, BuiltinRet::I32, 1, 8),
    pure_lane("i16x8_replace", 3, BuiltinRet::V128, 1, 8),
    pure("i16x8_narrow_i32x4_s", 2, BuiltinRet::V128),
    pure("i16x8_extend_lo_i8x16_s", 1, BuiltinRet::V128),
    pure("i16x8_extend_hi_i8x16_s", 1, BuiltinRet::V128),
    pure("i16x8_extend_lo_i8x16_u", 1, BuiltinRet::V128),
    pure("i16x8_extend_hi_i8x16_u", 1, BuiltinRet::V128),
    pure("i16x8_q15mulr_sat_s", 2, BuiltinRet::V128),
    pure("i16x8_extmul_lo_i8x16_s", 2, BuiltinRet::V128),
    pure("i16x8_extmul_hi_i8x16_s", 2, BuiltinRet::V128),
    pure("i16x8_extmul_lo_i8x16_u", 2, BuiltinRet::V128),
    pure("i16x8_extmul_hi_i8x16_u", 2, BuiltinRet::V128),
    pure("i16x8_extadd_pairwise_i8x16_s", 1, BuiltinRet::V128),
    pure("fwht8_i16x8", 1, BuiltinRet::V128),
    pure("fwht8_i16x8_checked", 1, BuiltinRet::V128),
    // SIMD128 i32x4 / u32x4
    pure("i32x4_splat", 1, BuiltinRet::V128),
    pure("i32x4_make", 4, BuiltinRet::V128),
    pure_lane("i32x4_extract", 2, BuiltinRet::I32, 1, 4),
    pure_lane("i32x4_replace", 3, BuiltinRet::V128, 1, 4),
    pure("i32x4_add", 2, BuiltinRet::V128),
    pure("i32x4_sub", 2, BuiltinRet::V128),
    pure("i32x4_mul", 2, BuiltinRet::V128),
    pure("i32x4_shl", 2, BuiltinRet::V128),
    pure("i32x4_shr_s", 2, BuiltinRet::V128),
    pure("i32x4_shr_u", 2, BuiltinRet::V128),
    pure("i32x4_min", 2, BuiltinRet::V128),
    pure("i32x4_max", 2, BuiltinRet::V128),
    pure("u32x4_max", 2, BuiltinRet::V128),
    pure("i32x4_abs", 1, BuiltinRet::V128),
    pure("i32x4_neg", 1, BuiltinRet::V128),
    pure("i32x4_lt", 2, BuiltinRet::V128),
    pure("i32x4_le", 2, BuiltinRet::V128),
    pure("i32x4_gt", 2, BuiltinRet::V128),
    pure("i32x4_bitmask", 1, BuiltinRet::I32),
    pure("i32x4_pack64", 2, BuiltinRet::V128),
    pure("i32x4_dot_i16x8_s", 2, BuiltinRet::V128),
    pure("i32x4_extmul_lo_i16x8_s", 2, BuiltinRet::V128),
    pure("i32x4_extmul_hi_i16x8_s", 2, BuiltinRet::V128),
    pure("i32x4_extmul_lo_i16x8_u", 2, BuiltinRet::V128),
    pure("i32x4_extmul_hi_i16x8_u", 2, BuiltinRet::V128),
    pure("i32x4_extadd_pairwise_i16x8_s", 1, BuiltinRet::V128),
    pure("u32x4_ext_lo_u16", 1, BuiltinRet::V128),
    pure("u32x4_ext_hi_u16", 1, BuiltinRet::V128),
    // SIMD128 i64x2
    pure("i64x2_splat", 1, BuiltinRet::V128),
    pure("i64x2_make", 2, BuiltinRet::V128),
    pure_lane("i64x2_extract", 2, BuiltinRet::I64, 1, 2),
    pure("i64x2_extmul_lo", 2, BuiltinRet::V128),
    pure("i64x2_extmul_hi", 2, BuiltinRet::V128),
    pure("i64x2_add", 2, BuiltinRet::V128),
    pure("i64x2_shr_s", 2, BuiltinRet::V128),
    pure("i64x2_ge", 2, BuiltinRet::V128),
];

pub fn lookup_builtin(nm: &str) -> Option<&'static BuiltinSpec> {
    BUILTINS.iter().find(|b| b.name == nm)
}

pub fn is_pure_builtin(nm: &str) -> bool {
    matches!(lookup_builtin(nm).map(|b| b.effect), Some(BuiltinEffect::Pure))
}

pub fn is_load_builtin(nm: &str) -> bool {
    matches!(lookup_builtin(nm).map(|b| b.effect), Some(BuiltinEffect::Load))
}

pub fn is_store_builtin(nm: &str) -> bool {
    matches!(lookup_builtin(nm).map(|b| b.effect), Some(BuiltinEffect::Store))
}

/// Validates builtin argument count and constant SIMD/fixed-point immediate bounds before codegen,
/// returning a clean compile error instead of panicking on out-of-range indices.
pub fn validate_builtin_call(nm: &str, args: &[Expr]) -> Result<(), String> {
    let Some(spec) = lookup_builtin(nm) else {
        return Ok(());
    };
    if args.len() != spec.arity {
        return Err(format!(
            "builtin '{}' expects {} argument(s), got {}",
            nm,
            spec.arity,
            args.len()
        ));
    }
    if nm == "qmul" {
        match args[2] {
            Expr::Int(sh) if (0..=31).contains(&sh) => {}
            Expr::Int(sh) => {
                return Err(format!("builtin 'qmul' shift {} out of range 0..31", sh));
            }
            _ => {
                return Err("builtin 'qmul' shift argument must be a compile-time constant in 0..31".into());
            }
        }
    }
    if nm == "i8x16_shuffle" {
        for (i, a) in args[2..].iter().enumerate() {
            match a {
                Expr::Int(l) if (0..32).contains(l) => {}
                Expr::Int(l) => {
                    return Err(format!("builtin 'i8x16_shuffle' lane {i} value {l} out of range 0..31"));
                }
                _ => {
                    return Err(format!("builtin 'i8x16_shuffle' lane {i} must be a compile-time constant in 0..31"));
                }
            }
        }
    }
    if let Some((lane_arg, max_lane)) = spec.lane_check {
        match args[lane_arg] {
            Expr::Int(lane) if lane >= 0 && lane < max_lane as i64 => {}
            Expr::Int(lane) => {
                return Err(format!(
                    "builtin '{}' lane index {} out of range 0..{}",
                    nm,
                    lane,
                    max_lane - 1
                ));
            }
            _ => {
                return Err(format!(
                    "builtin '{}' lane argument must be a compile-time integer constant in 0..{}",
                    nm,
                    max_lane - 1
                ));
            }
        }
    }
    Ok(())
}
