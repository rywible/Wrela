//! Phase 14: Untrusted Speculative Proof-Carrying Superoptimization Searcher.
//!
//! Operates strictly on Lean-exported `RvsdgProgJson` + `RuleCatalog` and
//! bit-vector integer kernels (100% syntax-blind on `.Wrela` source!).
//!
//! Pipeline:
//! 1. **Soft correctness scoring (`pass_rate_on_common_trace`)**: retains fast
//!    sloppy candidates that achieve `>= 99%` accuracy on typical inputs and
//!    `>= 1.5x` lower analytical/fuel cost than the exact kernel.
//! 2. **Edge-biased counterexample bank**: tests `INT_MIN`, `INT_MAX`, `-1`,
//!    `0`, `32767`, `32768`, `i8`/`i16`/`i32` saturation boundaries, and packed
//!    `i8x16` lane-overflow bursts.
//! 3. **CEGIS 1-to-4-op `SpecSyndrome` synthesis**: synthesizes a compact
//!    syndrome guard (`high-bit AND`, `sign-change XOR`, `half-range OR-AND`,
//!    or canonical RNS `{251, 253, 255}` check) that evaluates to `!= 0` on
//!    every counterexample and `== 0` on all common-path inputs.
//! 4. **Verification feedback loop**: validates `(exact, fast, syndrome)`
//!    against the exact mirror of Lean's `checkSpecSyndromeCert`. Any refuting
//!    counterexample is appended back to the CEGIS bank and synthesis retries
//!    until certified or rejected; Lean's kernel then certifies the emitted
//!    `Tier2::speculative_fast_path` trace during `CompileProd` replay.
//! 5. **Certified RVSDG trace emitter**: emits `Tier2::speculative_fast_path`
//!    rewrite traces validated in linear time by Lean `CompileProd.lean`.

use crate::bench::CpuTarget;
use crate::cost::{analyze_expr_metrics, TargetArchModel};
use crate::egraph::CandidateKernel;
use crate::rvsdg::{
    render_trace, LeanRewriteStep, RuleCatalog, RvsdgExprJson, RvsdgProgJson, RvsdgRegionJson,
};
use std::collections::HashSet;

/// Canonical Phase 14 coprime RNS moduli (`251 * 253 * 255 = 16,193,265`),
/// matching `WrelaSpec.rnsModuliCanonical`.
pub const RNS_MODULI_CANONICAL: [u32; 3] = [251, 253, 255];

/// Supported exact 15-bit `i32` magic division/remainder parameters `(m, s)`
/// matching `WrelaSpec.specMagicDiv15Params`.
pub fn spec_magic_div15_params(d: u32) -> Option<(u32, u32)> {
    match d {
        3 => Some((10923, 15)),
        5 => Some((26215, 17)),
        7 => Some((18725, 17)),
        10 => Some((26215, 18)),
        251 => Some((33421, 23)),
        253 => Some((33157, 23)),
        255 => Some((32897, 23)),
        _ => None,
    }
}

/// Target exact kernel family for speculative STOKE / CEGIS search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecKernelKind {
    /// Exact signed Euclidean `i32` division `x / d` (`d` in supported set).
    DivI32Const(u32),
    /// Exact signed Euclidean `i32` remainder `x % d` (`d` in supported set).
    RemI32Const(u32),
    /// Exact signed saturating scalar add (`width` in `{8, 16, 32}`).
    SatAddScalar { width: u8 },
    /// Exact 16-lane signed saturating `i8x16` vector add (`v128`).
    SatAddI8x16,
}

/// Sloppy fast candidate kernel proposed by STOKE MCMC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SloppyFastCandidate {
    /// `((x & 32767) * m) >> s` (exact on `[0, 32767]`, fails on `< 0` or `>= 32768`).
    MagicDiv15 { d: u32, m: u32, s: u32 },
    /// `(x & 32767) - (((x & 32767) * m) >> s) * d` (exact on `[0, 32767]`).
    MagicRem15 { d: u32, m: u32, s: u32 },
    /// Non-saturating wrapping add `(a & lo) + (b & lo)` (exact on `[0, 2^(W-2)-1]`).
    NonnegHalfWrapAdd { width: u8 },
    /// Sloppy 6-op SWAR `i8x16` add `((a & 0x7f..) + (b & 0x7f..)) ^ ((a ^ b) & 0x80..)`
    /// (exact when every lane has `b6 == b7`, i.e., `[-64, 63]`).
    SwarI8x16WrapAdd,
    /// Intentionally broken constant-zero fast path (for negative testing).
    BrokenZero,
}

/// Compact 1-to-4-op syndrome guard synthesized by CEGIS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecSyndrome {
    /// 1-op high-bit mask on `i32`: `(x & mask) != 0`.
    HighBitMaskI32 { mask: u32 },
    /// 2-op half-range mask on `a | b`: `((a | b) & mask) != 0`.
    OrBitMaskScalar { width: u8, mask: u32 },
    /// 4-op SWAR `i8x16` sign-change XOR syndrome:
    /// `(((a ^ (a >> 1)) | (b ^ (b >> 1))) & 0x4040..40) != 0`.
    SwarI8x16SignChange { mask128: u128 },
    /// 3-op RNS range syndrome over `{251, 253, 255}`: checks `x < 0 || x >= bound`.
    RnsRangeGuard { bound: u32 },
}

impl SpecSyndrome {
    /// Number of primitive bit-ops in this syndrome guard (always 1..=4).
    pub fn op_count(self) -> usize {
        match self {
            SpecSyndrome::HighBitMaskI32 { .. } => 1,
            SpecSyndrome::OrBitMaskScalar { .. } => 2,
            SpecSyndrome::SwarI8x16SignChange { .. } => 4,
            SpecSyndrome::RnsRangeGuard { .. } => 3,
        }
    }
}

/// Pair of 128-bit inputs (scalars use low bits of `a`, `b`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpecInput {
    pub a: u128,
    pub b: u128,
}

impl SpecInput {
    pub fn scalar1(x: i32) -> Self {
        Self {
            a: (x as u32) as u128,
            b: 0,
        }
    }

    pub fn scalar2(x: i32, y: i32) -> Self {
        Self {
            a: (x as u32) as u128,
            b: (y as u32) as u128,
        }
    }

    pub fn vec2(a: u128, b: u128) -> Self {
        Self { a, b }
    }
}

/// Exact semantics of `SpecKernelKind` matching Lean's `WrelaSpec.Eval`.
pub fn eval_exact(kind: SpecKernelKind, inp: SpecInput) -> u128 {
    match kind {
        SpecKernelKind::DivI32Const(d) => {
            let x = (inp.a as u32) as i32;
            let q = x.div_euclid(d as i32);
            (q as u32) as u128
        }
        SpecKernelKind::RemI32Const(d) => {
            let x = (inp.a as u32) as i32;
            let r = x.rem_euclid(d as i32);
            (r as u32) as u128
        }
        SpecKernelKind::SatAddScalar { width } => match width {
            8 => {
                let x = (inp.a as u8) as i8;
                let y = (inp.b as u8) as i8;
                (x.saturating_add(y) as u8) as u128
            }
            16 => {
                let x = (inp.a as u16) as i16;
                let y = (inp.b as u16) as i16;
                (x.saturating_add(y) as u16) as u128
            }
            _ => {
                let x = (inp.a as u32) as i32;
                let y = (inp.b as u32) as i32;
                (x.saturating_add(y) as u32) as u128
            }
        },
        SpecKernelKind::SatAddI8x16 => {
            let mut out = 0u128;
            for lane in 0..16 {
                let shift = lane * 8;
                let x = ((inp.a >> shift) as u8) as i8;
                let y = ((inp.b >> shift) as u8) as i8;
                let s = x.saturating_add(y) as u8;
                out |= (s as u128) << shift;
            }
            out
        }
    }
}

/// Evaluate a sloppy fast candidate (no guard).
pub fn eval_fast(cand: SloppyFastCandidate, inp: SpecInput) -> u128 {
    match cand {
        SloppyFastCandidate::MagicDiv15 { m, s, .. } => {
            let x = (inp.a as u32) & 0x7FFF;
            let q = (x.wrapping_mul(m)) >> s;
            q as u128
        }
        SloppyFastCandidate::MagicRem15 { d, m, s } => {
            let x = (inp.a as u32) & 0x7FFF;
            let q = (x.wrapping_mul(m)) >> s;
            let r = x.wrapping_sub(q.wrapping_mul(d));
            r as u128
        }
        SloppyFastCandidate::NonnegHalfWrapAdd { width } => match width {
            8 => {
                let x = (inp.a as u8) & 0x3F;
                let y = (inp.b as u8) & 0x3F;
                (x.wrapping_add(y)) as u128
            }
            16 => {
                let x = (inp.a as u16) & 0x3FFF;
                let y = (inp.b as u16) & 0x3FFF;
                (x.wrapping_add(y)) as u128
            }
            _ => {
                let x = (inp.a as u32) & 0x3FFF_FFFF;
                let y = (inp.b as u32) & 0x3FFF_FFFF;
                (x.wrapping_add(y)) as u128
            }
        },
        SloppyFastCandidate::SwarI8x16WrapAdd => {
            const M7F: u128 = 0x7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f;
            const M80: u128 = 0x8080_8080_8080_8080_8080_8080_8080_8080;
            ((inp.a & M7F).wrapping_add(inp.b & M7F)) ^ ((inp.a ^ inp.b) & M80)
        }
        SloppyFastCandidate::BrokenZero => 0,
    }
}

/// Evaluate a `SpecSyndrome` guard (`0` = take fast path, nonzero = exact fallback).
pub fn eval_syndrome(syn: SpecSyndrome, inp: SpecInput) -> u128 {
    match syn {
        SpecSyndrome::HighBitMaskI32 { mask } => ((inp.a as u32) & mask) as u128,
        SpecSyndrome::OrBitMaskScalar { width, mask } => {
            let wmask: u32 = match width {
                8 => 0xFF,
                16 => 0xFFFF,
                _ => 0xFFFF_FFFF,
            };
            (((inp.a as u32) | (inp.b as u32)) & wmask & mask) as u128
        }
        SpecSyndrome::SwarI8x16SignChange { mask128 } => {
            ((inp.a ^ (inp.a >> 1)) | (inp.b ^ (inp.b >> 1))) & mask128
        }
        SpecSyndrome::RnsRangeGuard { bound } => {
            let x = (inp.a as u32) as i32;
            if x < 0 || (x as u32) >= bound {
                1
            } else {
                0
            }
        }
    }
}

/// Estimated Wasm fuel cost of exact vs fast candidate (mirrors `IntervalOpt` +
/// Wasmtime instruction counts).
pub fn estimated_exact_fuel(kind: SpecKernelKind) -> u64 {
    match kind {
        SpecKernelKind::DivI32Const(_) => 24,
        SpecKernelKind::RemI32Const(_) => 26,
        SpecKernelKind::SatAddScalar { .. } => 14,
        SpecKernelKind::SatAddI8x16 => 48,
    }
}

pub fn estimated_fast_fuel(cand: SloppyFastCandidate) -> u64 {
    match cand {
        SloppyFastCandidate::MagicDiv15 { .. } => 4,
        SloppyFastCandidate::MagicRem15 { .. } => 6,
        SloppyFastCandidate::NonnegHalfWrapAdd { .. } => 4,
        SloppyFastCandidate::SwarI8x16WrapAdd => 6,
        SloppyFastCandidate::BrokenZero => 1,
    }
}

/// Soft correctness score `pass_rate_on_common_trace` in `[0.0, 1.0]`.
pub fn pass_rate_on_common_trace(
    kind: SpecKernelKind,
    cand: SloppyFastCandidate,
    common_trace: &[SpecInput],
) -> f64 {
    if common_trace.is_empty() {
        return 0.0;
    }
    let hits = common_trace
        .iter()
        .filter(|&&inp| eval_fast(cand, inp) == eval_exact(kind, inp))
        .count();
    (hits as f64) / (common_trace.len() as f64)
}

/// Soft-correctness retention predicate from Phase 14 §5.4:
/// retain candidates achieving `>= 99%` accuracy on typical inputs and `>= 1.5x`
/// lower fuel cost than exact evaluation.
pub fn retains_sloppy_candidate(
    kind: SpecKernelKind,
    cand: SloppyFastCandidate,
    common_trace: &[SpecInput],
) -> bool {
    let pass_rate = pass_rate_on_common_trace(kind, cand, common_trace);
    let exact_f = estimated_exact_fuel(kind);
    let fast_f = estimated_fast_fuel(cand).max(1);
    pass_rate >= 0.99 && (exact_f * 2 >= fast_f * 3)
}

/// Build the edge-biased counterexample bank covering `INT_MIN`, `INT_MAX`,
/// `-1`, `0`, `32767`, `32768`, `i8`/`i16`/`i32` overflow boundaries, and
/// packed `i8x16` overflow lanes.
pub fn build_edge_biased_bank(kind: SpecKernelKind) -> Vec<SpecInput> {
    match kind {
        SpecKernelKind::DivI32Const(_) | SpecKernelKind::RemI32Const(_) => {
            let vals: [i32; 16] = [
                i32::MIN,
                i32::MIN + 1,
                -65536,
                -32768,
                -255,
                -1,
                0,
                1,
                251,
                255,
                32767,
                32768,
                65535,
                65536,
                i32::MAX - 1,
                i32::MAX,
            ];
            vals.into_iter().map(SpecInput::scalar1).collect()
        }
        SpecKernelKind::SatAddScalar { width } => match width {
            8 => vec![
                SpecInput::scalar2(0, 0),
                SpecInput::scalar2(63, 63),
                SpecInput::scalar2(64, 64),
                SpecInput::scalar2(100, 100),
                SpecInput::scalar2(127, 1),
                SpecInput::scalar2(-128, -1),
                SpecInput::scalar2(-64, -64),
                SpecInput::scalar2(-1, 1),
                SpecInput::scalar2(127, 127),
                SpecInput::scalar2(-128, -128),
            ],
            16 => vec![
                SpecInput::scalar2(0, 0),
                SpecInput::scalar2(16383, 16383),
                SpecInput::scalar2(16384, 16384),
                SpecInput::scalar2(32767, 1),
                SpecInput::scalar2(-32768, -1),
                SpecInput::scalar2(-1, 1),
                SpecInput::scalar2(32767, 32767),
                SpecInput::scalar2(-32768, -32768),
            ],
            _ => vec![
                SpecInput::scalar2(0, 0),
                SpecInput::scalar2(0x3FFF_FFFF, 0x3FFF_FFFF),
                SpecInput::scalar2(0x4000_0000, 0x4000_0000),
                SpecInput::scalar2(i32::MAX, 1),
                SpecInput::scalar2(i32::MIN, -1),
                SpecInput::scalar2(-1, 1),
                SpecInput::scalar2(i32::MAX, i32::MAX),
                SpecInput::scalar2(i32::MIN, i32::MIN),
            ],
        },
        SpecKernelKind::SatAddI8x16 => {
            let mut bank = Vec::new();
            // Safe common block (all lanes in [-64, 63])
            bank.push(SpecInput::vec2(
                0x0a14_1e28_f0fa_0102_0f19_232d_dce6_050c,
                0x050a_0f14_faf5_0304_080c_1012_f0eb_0709,
            ));
            // Single-lane positive and negative overflow in every lane 0..16!
            for lane in 0..16u32 {
                let sh = lane * 8;
                bank.push(SpecInput::vec2(0x70u128 << sh, 0x70u128 << sh));
                bank.push(SpecInput::vec2(0x40u128 << sh, 0x40u128 << sh));
                bank.push(SpecInput::vec2(0x80u128 << sh, 0x80u128 << sh));
                bank.push(SpecInput::vec2(0x90u128 << sh, 0x90u128 << sh));
            }
            // All-lanes INT8_MAX + INT8_MAX and INT8_MIN + INT8_MIN bursts
            bank.push(SpecInput::vec2(
                0x7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f,
                0x7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f,
            ));
            bank.push(SpecInput::vec2(
                0x8080_8080_8080_8080_8080_8080_8080_8080,
                0x8080_8080_8080_8080_8080_8080_8080_8080,
            ));
            bank
        }
    }
}

/// Build a typical common-path trace (99%+ in-range typical values) for soft
/// correctness scoring.
pub fn build_common_trace(kind: SpecKernelKind, count: usize) -> Vec<SpecInput> {
    let mut out = Vec::with_capacity(count);
    let mut s = 0x1414_cafe_babe_0001u64;
    let next_u64 = |st: &mut u64| -> u64 {
        *st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for i in 0..count {
        let r = next_u64(&mut s);
        let inp = match kind {
            SpecKernelKind::DivI32Const(_) | SpecKernelKind::RemI32Const(_) => {
                // 99.5% in [0, 32767], 0.5% rare negative/large values
                if i % 200 == 199 {
                    SpecInput::scalar1(-((r % 1000) as i32 + 1))
                } else {
                    SpecInput::scalar1((r % 32768) as i32)
                }
            }
            SpecKernelKind::SatAddScalar { width } => match width {
                8 => {
                    if i % 200 == 199 {
                        SpecInput::scalar2(100, 100)
                    } else {
                        SpecInput::scalar2((r % 64) as i32, ((r >> 8) % 64) as i32)
                    }
                }
                16 => {
                    if i % 200 == 199 {
                        SpecInput::scalar2(30000, 30000)
                    } else {
                        SpecInput::scalar2((r % 16384) as i32, ((r >> 16) % 16384) as i32)
                    }
                }
                _ => {
                    if i % 200 == 199 {
                        SpecInput::scalar2(i32::MAX, 100)
                    } else {
                        SpecInput::scalar2((r & 0x3FFF_FFFF) as i32, ((r >> 32) & 0x3FFF_FFFF) as i32)
                    }
                }
            },
            SpecKernelKind::SatAddI8x16 => {
                if i % 200 == 199 {
                    SpecInput::vec2(0x70, 0x70)
                } else {
                    // Generate 16 lanes each in [-64, 63]
                    let mut a = 0u128;
                    let mut b = 0u128;
                    for lane in 0..16u32 {
                        let ra = next_u64(&mut s);
                        let la = ((ra % 128) as i32 - 64) as i8 as u8;
                        let lb = (((ra >> 8) % 128) as i32 - 64) as i8 as u8;
                        a |= (la as u128) << (lane * 8);
                        b |= (lb as u128) << (lane * 8);
                    }
                    SpecInput::vec2(a, b)
                }
            }
        };
        out.push(inp);
    }
    out
}

/// Exact verifier mirroring Lean's `checkSpecSyndromeCert` + `spec_swar_i8x16_sound`.
///
/// Returns `Ok(())` if the `(exact, fast, syndrome)` triple is kernel-valid for
/// all bit patterns, or `Err(counterexample)` with a concrete refuting input
/// where `eval_syndrome(syn, x) == 0` yet `eval_fast(fast, x) != eval_exact(kind, x)`.
pub fn verify_spec_triple(
    kind: SpecKernelKind,
    cand: SloppyFastCandidate,
    syn: SpecSyndrome,
) -> Result<(), SpecInput> {
    match (kind, cand, syn) {
        (
            SpecKernelKind::DivI32Const(d),
            SloppyFastCandidate::MagicDiv15 { d: d2, m, s },
            SpecSyndrome::HighBitMaskI32 { mask },
        ) => {
            if d != d2 || d == 0 || d >= (1u32 << 31) || s >= 32 || 32767u64 * (m as u64) >= (1u64 << 31) {
                return Err(SpecInput::scalar1(32767));
            }
            if (mask & 0xFFFF_8000) != 0xFFFF_8000 {
                // Find an exact refutation bit that the leaky mask misses!
                let missing = (!mask) & 0xFFFF_8000;
                let bad_x = (missing & missing.wrapping_neg()) as i32;
                return Err(SpecInput::scalar1(bad_x));
            }
            // Exhaustively verify all 32,768 values in [0, 32767] (mirrors `checkMagicDivCert`)!
            for x in 0u32..32768 {
                let fast = ((x as u64) * (m as u64)) >> s;
                let exact = (x / d) as u64;
                if fast != exact {
                    return Err(SpecInput::scalar1(x as i32));
                }
            }
            Ok(())
        }
        (
            SpecKernelKind::RemI32Const(d),
            SloppyFastCandidate::MagicRem15 { d: d2, m, s },
            SpecSyndrome::HighBitMaskI32 { mask },
        ) => {
            if d != d2 || d == 0 || d >= (1u32 << 31) || s >= 32 || 32767u64 * (m as u64) >= (1u64 << 31) {
                return Err(SpecInput::scalar1(32767));
            }
            if (mask & 0xFFFF_8000) != 0xFFFF_8000 {
                let missing = (!mask) & 0xFFFF_8000;
                let bad_x = (missing & missing.wrapping_neg()) as i32;
                return Err(SpecInput::scalar1(bad_x));
            }
            for x in 0u32..32768 {
                let q = ((x as u64) * (m as u64)) >> s;
                let fast = (x as u64).wrapping_sub(q.wrapping_mul(d as u64));
                let exact = (x % d) as u64;
                if fast != exact {
                    return Err(SpecInput::scalar1(x as i32));
                }
            }
            Ok(())
        }
        (
            SpecKernelKind::SatAddScalar { width: w1 },
            SloppyFastCandidate::NonnegHalfWrapAdd { width: w2 },
            SpecSyndrome::OrBitMaskScalar { width: w3, mask },
        ) if w1 == w2 && w2 == w3 => {
            let req_mask: u32 = match w1 {
                8 => 0xC0,
                16 => 0xC000,
                32 => 0xC000_0000,
                _ => return Err(SpecInput::scalar2(0, 0)),
            };
            if (mask & req_mask) != req_mask {
                let missing = (!mask) & req_mask;
                let bit = missing & missing.wrapping_neg();
                return Err(SpecInput::scalar2(bit as i32, bit as i32));
            }
            Ok(())
        }
        (
            SpecKernelKind::SatAddI8x16,
            SloppyFastCandidate::SwarI8x16WrapAdd,
            SpecSyndrome::SwarI8x16SignChange { mask128 },
        ) => {
            const REQ_M40: u128 = 0x4040_4040_4040_4040_4040_4040_4040_4040;
            if (mask128 & REQ_M40) != REQ_M40 {
                // Pinpoint the exact uncovered lane and return a concrete overflow witness!
                for lane in 0..16u32 {
                    let bit = 0x40u128 << (lane * 8);
                    if (mask128 & bit) == 0 {
                        let ov = 0x70u128 << (lane * 8);
                        return Err(SpecInput::vec2(ov, ov));
                    }
                }
            }
            Ok(())
        }
        _ => {
            // Fall back to counterexample scan on the edge bank.
            for inp in build_edge_biased_bank(kind) {
                if eval_syndrome(syn, inp) == 0 && eval_fast(cand, inp) != eval_exact(kind, inp) {
                    return Err(inp);
                }
            }
            Err(SpecInput::scalar2(i32::MAX, i32::MAX))
        }
    }
}

/// Result of a Phase 14 CEGIS speculative guard synthesis run.
#[derive(Debug, Clone)]
pub struct CegisSpecResult {
    pub kind: SpecKernelKind,
    pub candidate: SloppyFastCandidate,
    pub pass_rate: f64,
    pub speedup_ratio: f64,
    pub syndrome: Option<SpecSyndrome>,
    pub cegis_rounds: usize,
    pub counterexample_bank_size: usize,
    pub certified: bool,
}

/// Candidate 1-to-4-op syndrome template pool searched by CEGIS (ordered from
/// simplest / cheapest to full-width guards so leaky guards are tried first and
/// refuted by the verification feedback loop!).
fn cegis_syndrome_candidates(kind: SpecKernelKind) -> Vec<SpecSyndrome> {
    match kind {
        SpecKernelKind::DivI32Const(_) | SpecKernelKind::RemI32Const(_) => vec![
            // Intentionally include weaker masks first to exercise CEGIS refutation!
            SpecSyndrome::HighBitMaskI32 { mask: 0x8000_0000 },
            SpecSyndrome::HighBitMaskI32 { mask: 0xFFFF_0000 },
            SpecSyndrome::HighBitMaskI32 { mask: 0xFFFF_8000 },
            SpecSyndrome::RnsRangeGuard { bound: 32768 },
        ],
        SpecKernelKind::SatAddScalar { width } => match width {
            8 => vec![
                SpecSyndrome::OrBitMaskScalar { width: 8, mask: 0x80 },
                SpecSyndrome::OrBitMaskScalar { width: 8, mask: 0xC0 },
            ],
            16 => vec![
                SpecSyndrome::OrBitMaskScalar { width: 16, mask: 0x8000 },
                SpecSyndrome::OrBitMaskScalar { width: 16, mask: 0xC000 },
            ],
            _ => vec![
                SpecSyndrome::OrBitMaskScalar { width: 32, mask: 0x8000_0000 },
                SpecSyndrome::OrBitMaskScalar { width: 32, mask: 0xC000_0000 },
            ],
        },
        SpecKernelKind::SatAddI8x16 => vec![
            // Leaky mask missing lane 0 (tests CEGIS feedback loop!)
            SpecSyndrome::SwarI8x16SignChange {
                mask128: 0x4040_4040_4040_4040_4040_4040_4040_4000,
            },
            // Full 16-lane exact syndrome
            SpecSyndrome::SwarI8x16SignChange {
                mask128: 0x4040_4040_4040_4040_4040_4040_4040_4040,
            },
        ],
    }
}

/// Run the Phase 14 CEGIS speculative guard synthesis loop starting from an
/// explicit `initial_bank` of seed counterexamples. Any verifier refutation
/// (`Err(new_ce)`) is appended to `bank` and re-synthesized in subsequent rounds.
pub fn synthesize_certified_syndrome_with_bank(
    kind: SpecKernelKind,
    cand: SloppyFastCandidate,
    common_trace: &[SpecInput],
    initial_bank: &[SpecInput],
) -> CegisSpecResult {
    let pass_rate = pass_rate_on_common_trace(kind, cand, common_trace);
    let speedup_ratio =
        (estimated_exact_fuel(kind) as f64) / (estimated_fast_fuel(cand).max(1) as f64);

    if !retains_sloppy_candidate(kind, cand, common_trace) {
        return CegisSpecResult {
            kind,
            candidate: cand,
            pass_rate,
            speedup_ratio,
            syndrome: None,
            cegis_rounds: 0,
            counterexample_bank_size: 0,
            certified: false,
        };
    }

    let mut bank: Vec<SpecInput> = Vec::new();
    let mut seen_ce: HashSet<SpecInput> = HashSet::new();
    for &inp in initial_bank {
        if eval_fast(cand, inp) != eval_exact(kind, inp) && seen_ce.insert(inp) {
            bank.push(inp);
        }
    }

    let pool = cegis_syndrome_candidates(kind);
    let mut rounds = 0usize;
    let max_rounds = 16usize;

    while rounds < max_rounds {
        rounds += 1;
        // Find cheapest candidate syndrome in pool consistent with current CEGIS bank
        // and firing (== 0) on at least 99% of the common trace.
        let mut chosen: Option<SpecSyndrome> = None;
        for &syn in &pool {
            if syn.op_count() == 0 || syn.op_count() > 4 {
                continue;
            }
            let catches_all_ce = bank.iter().all(|&ce| eval_syndrome(syn, ce) != 0);
            if !catches_all_ce {
                continue;
            }
            let common_fast_hits = common_trace
                .iter()
                .filter(|&&inp| eval_syndrome(syn, inp) == 0)
                .count();
            let common_fast_rate = if common_trace.is_empty() {
                1.0
            } else {
                (common_fast_hits as f64) / (common_trace.len() as f64)
            };
            if common_fast_rate >= 0.99 {
                chosen = Some(syn);
                break;
            }
        }

        let Some(syn) = chosen else {
            return CegisSpecResult {
                kind,
                candidate: cand,
                pass_rate,
                speedup_ratio,
                syndrome: None,
                cegis_rounds: rounds,
                counterexample_bank_size: bank.len(),
                certified: false,
            };
        };

        match verify_spec_triple(kind, cand, syn) {
            Ok(()) => {
                return CegisSpecResult {
                    kind,
                    candidate: cand,
                    pass_rate,
                    speedup_ratio,
                    syndrome: Some(syn),
                    cegis_rounds: rounds,
                    counterexample_bank_size: bank.len(),
                    certified: true,
                };
            }
            Err(new_ce) => {
                if seen_ce.insert(new_ce) {
                    bank.push(new_ce);
                } else {
                    // Verifier rejected without a new counterexample — reject triple.
                    return CegisSpecResult {
                        kind,
                        candidate: cand,
                        pass_rate,
                        speedup_ratio,
                        syndrome: None,
                        cegis_rounds: rounds,
                        counterexample_bank_size: bank.len(),
                        certified: false,
                    };
                }
            }
        }
    }

    CegisSpecResult {
        kind,
        candidate: cand,
        pass_rate,
        speedup_ratio,
        syndrome: None,
        cegis_rounds: rounds,
        counterexample_bank_size: bank.len(),
        certified: false,
    }
}

/// Run the full Phase 14 CEGIS speculative superoptimization synthesis loop:
/// seeds failing counterexamples from `build_edge_biased_bank(kind)`, `extra_counterexamples`,
/// and `common_trace`, then delegates to `synthesize_certified_syndrome_with_bank`.
pub fn synthesize_certified_syndrome(
    kind: SpecKernelKind,
    cand: SloppyFastCandidate,
    common_trace: &[SpecInput],
    extra_counterexamples: &[SpecInput],
) -> CegisSpecResult {
    let initial: Vec<SpecInput> = build_edge_biased_bank(kind)
        .into_iter()
        .chain(extra_counterexamples.iter().copied())
        .chain(common_trace.iter().copied())
        .collect();
    synthesize_certified_syndrome_with_bank(kind, cand, common_trace, &initial)
}

// ============================================================================
// Syntax-Blind RVSDG Pass Emitting `Tier2::speculative_fast_path` Traces
// ============================================================================

/// Controls which certified speculative patterns are rewritten in an RVSDG pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecPassPolicy {
    pub enable_div_rem_magic15: bool,
    pub enable_nonneg_half_sat_add: bool,
}

fn match_spec_expr(e: &RvsdgExprJson, policy: SpecPassPolicy) -> Option<SpecKernelKind> {
    if let RvsdgExprJson::Binop { ty, op, a, b } = e {
        if policy.enable_div_rem_magic15 && ty == "i32" && (op == "div" || op == "rem") {
            if let (RvsdgExprJson::Var { .. }, RvsdgExprJson::Lit { ty: lt, v }) =
                (a.as_ref(), b.as_ref())
            {
                if lt == "i32" {
                    if let Ok(d) = v.parse::<u32>() {
                        if spec_magic_div15_params(d).is_some() {
                            return Some(if op == "div" {
                                SpecKernelKind::DivI32Const(d)
                            } else {
                                SpecKernelKind::RemI32Const(d)
                            });
                        }
                    }
                }
            }
        }
        if policy.enable_nonneg_half_sat_add && op == "add" {
            if let (RvsdgExprJson::Var { .. }, RvsdgExprJson::Var { .. }) =
                (a.as_ref(), b.as_ref())
            {
                let width = match ty.as_str() {
                    "i8" => Some(8u8),
                    "i16" => Some(16u8),
                    "i32" => Some(32u8),
                    _ => None,
                };
                if let Some(w) = width {
                    return Some(SpecKernelKind::SatAddScalar { width: w });
                }
            }
        }
    }
    None
}

fn collect_spec_steps_in_region(
    r: &RvsdgRegionJson,
    fn_idx: usize,
    r_path: &mut Vec<&'static str>,
    policy: SpecPassPolicy,
    steps: &mut Vec<LeanRewriteStep>,
) {
    match r {
        RvsdgRegionJson::Assign { e, .. } => {
            if let Some(kind) = match_spec_expr(e, policy) {
                // Verify via CEGIS before emitting the certified Tier 2 step!
                let cand = match kind {
                    SpecKernelKind::DivI32Const(d) => {
                        let (m, s) = spec_magic_div15_params(d).unwrap();
                        SloppyFastCandidate::MagicDiv15 { d, m, s }
                    }
                    SpecKernelKind::RemI32Const(d) => {
                        let (m, s) = spec_magic_div15_params(d).unwrap();
                        SloppyFastCandidate::MagicRem15 { d, m, s }
                    }
                    SpecKernelKind::SatAddScalar { width } => {
                        SloppyFastCandidate::NonnegHalfWrapAdd { width }
                    }
                    SpecKernelKind::SatAddI8x16 => SloppyFastCandidate::SwarI8x16WrapAdd,
                };
                let trace = build_common_trace(kind, 256);
                let res = synthesize_certified_syndrome(kind, cand, &trace, &[]);
                if res.certified {
                    steps.push(LeanRewriteStep::Tier2 {
                        fn_idx,
                        r_path: r_path.clone(),
                        rule: "speculative_fast_path".to_string(),
                    });
                }
            }
        }
        RvsdgRegionJson::Seq { a, b } => {
            r_path.push("seqL");
            collect_spec_steps_in_region(a, fn_idx, r_path, policy, steps);
            r_path.pop();
            r_path.push("seqR");
            collect_spec_steps_in_region(b, fn_idx, r_path, policy, steps);
            r_path.pop();
        }
        RvsdgRegionJson::Gamma { t, e, .. } => {
            r_path.push("gammaT");
            collect_spec_steps_in_region(t, fn_idx, r_path, policy, steps);
            r_path.pop();
            r_path.push("gammaE");
            collect_spec_steps_in_region(e, fn_idx, r_path, policy, steps);
            r_path.pop();
        }
        RvsdgRegionJson::Theta { b, .. } => {
            r_path.push("thetaB");
            collect_spec_steps_in_region(b, fn_idx, r_path, policy, steps);
            r_path.pop();
        }
        RvsdgRegionJson::Switch { d, .. } => {
            r_path.push("switchDef");
            collect_spec_steps_in_region(d, fn_idx, r_path, policy, steps);
            r_path.pop();
        }
        RvsdgRegionJson::CatchBreak { b, ob } => {
            r_path.push("catchB");
            collect_spec_steps_in_region(b, fn_idx, r_path, policy, steps);
            r_path.pop();
            r_path.push("catchO");
            collect_spec_steps_in_region(ob, fn_idx, r_path, policy, steps);
            r_path.pop();
        }
        _ => {}
    }
}

/// Extract Phase 14 speculative fast-path `CandidateKernel`s directly from
/// Lean-exported `RvsdgProgJson` (100% syntax-blind!).
///
/// Produces up to two distinct candidates when `speculative_fast_path` is in
/// the certified `RuleCatalog`:
/// 1. `speculative_div_rem`: speculative fast paths on unmasked `i32` `div`/`rem`
///    by `{3, 5, 7, 10, 251, 253, 255}`.
/// 2. `speculative_div_rem_add`: adds speculative half-range `i8`/`i16`/`i32`
///    non-saturating fast paths as well.
pub fn extract_speculative_candidates(
    prog: &RvsdgProgJson,
    catalog: &RuleCatalog,
    target: CpuTarget,
    base_id: usize,
) -> Vec<CandidateKernel> {
    if !catalog.has_tier2("speculative_fast_path") {
        return Vec::new();
    }
    let arch = TargetArchModel::for_target(target);
    let policies = [
        (
            "speculative_div_rem",
            SpecPassPolicy {
                enable_div_rem_magic15: true,
                enable_nonneg_half_sat_add: false,
            },
        ),
        (
            "speculative_div_rem_add",
            SpecPassPolicy {
                enable_div_rem_magic15: true,
                enable_nonneg_half_sat_add: true,
            },
        ),
    ];

    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut base_metrics = crate::cost::AnalyticalMetrics::default();
    for f in &prog.fns {
        fn add_reg(r: &RvsdgRegionJson, m: &mut crate::cost::AnalyticalMetrics) {
            match r {
                RvsdgRegionJson::Assign { e, .. } | RvsdgRegionJson::Ret { e } => {
                    let em = analyze_expr_metrics(e);
                    m.inst_count += em.inst_count;
                    m.mem_ops += em.mem_ops;
                }
                RvsdgRegionJson::Seq { a, b } => {
                    add_reg(a, m);
                    add_reg(b, m);
                }
                RvsdgRegionJson::Gamma { c, t, e } => {
                    m.inst_count += analyze_expr_metrics(c).inst_count;
                    m.ctrl_nodes += 1;
                    add_reg(t, m);
                    add_reg(e, m);
                }
                RvsdgRegionJson::Theta { c, b } => {
                    m.inst_count += analyze_expr_metrics(c).inst_count;
                    m.ctrl_nodes += 2;
                    add_reg(b, m);
                }
                _ => {}
            }
        }
        add_reg(&f.body, &mut base_metrics);
    }

    for (idx, (name, policy)) in policies.iter().enumerate() {
        let mut steps = Vec::new();
        for (fi, f) in prog.fns.iter().enumerate() {
            if prog.protects_law(f) {
                continue;
            }
            let mut rp = Vec::new();
            collect_spec_steps_in_region(&f.body, fi, &mut rp, *policy, &mut steps);
        }
        if steps.is_empty() {
            continue;
        }
        let wire = render_trace(&steps);
        if !seen.insert(wire.clone()) {
            continue;
        }
        let mut est_metrics = base_metrics.clone();
        // Each speculative div/rem eliminates ~16 Wasm fuel ops on the fast path.
        est_metrics.inst_count = est_metrics.inst_count.saturating_sub((steps.len() as u64) * 12);
        let analytical_cost = arch.score(&est_metrics);
        out.push(CandidateKernel {
            id: base_id + idx,
            profile_name: (*name).to_string(),
            stage_tag: "speculative_cegis".to_string(),
            steps,
            trace: wire,
            analytical_cost,
            metrics: est_metrics,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cegis_synthesizes_certified_swar_i8x16_syndrome() {
        let kind = SpecKernelKind::SatAddI8x16;
        let cand = SloppyFastCandidate::SwarI8x16WrapAdd;
        let trace = build_common_trace(kind, 400);

        let res = synthesize_certified_syndrome(kind, cand, &trace, &[]);
        assert!(res.certified, "CEGIS must certify sloppy i8x16 SWAR add");
        assert!(res.pass_rate >= 0.99);
        assert!(res.speedup_ratio >= 2.0);
        assert_eq!(
            res.syndrome,
            Some(SpecSyndrome::SwarI8x16SignChange {
                mask128: 0x4040_4040_4040_4040_4040_4040_4040_4040,
            })
        );
        // Leaky syndrome missing lane 0 MUST be rejected with a concrete lane-0 overflow witness!
        let leaky = SpecSyndrome::SwarI8x16SignChange {
            mask128: 0x4040_4040_4040_4040_4040_4040_4040_4000,
        };
        let err = verify_spec_triple(kind, cand, leaky).expect_err("leaky i8x16 syndrome must fail");
        assert_eq!(eval_syndrome(leaky, err), 0);
        assert_ne!(eval_fast(cand, err), eval_exact(kind, err));
    }

    #[test]
    fn cegis_synthesizes_certified_rns_magic_div_and_rem() {
        for &d in &[3u32, 5, 7, 10, 251, 253, 255] {
            let (m, s) = spec_magic_div15_params(d).unwrap();
            let div_kind = SpecKernelKind::DivI32Const(d);
            let div_cand = SloppyFastCandidate::MagicDiv15 { d, m, s };
            let div_trace = build_common_trace(div_kind, 400);
            let div_res = synthesize_certified_syndrome(div_kind, div_cand, &div_trace, &[]);
            assert!(div_res.certified, "div by {d} must certify");
            assert_eq!(
                div_res.syndrome,
                Some(SpecSyndrome::HighBitMaskI32 { mask: 0xFFFF_8000 })
            );

            let rem_kind = SpecKernelKind::RemI32Const(d);
            let rem_cand = SloppyFastCandidate::MagicRem15 { d, m, s };
            let rem_trace = build_common_trace(rem_kind, 400);
            let rem_res = synthesize_certified_syndrome(rem_kind, rem_cand, &rem_trace, &[]);
            assert!(rem_res.certified, "rem by {d} must certify");
            assert_eq!(
                rem_res.syndrome,
                Some(SpecSyndrome::HighBitMaskI32 { mask: 0xFFFF_8000 })
            );

            // Leaky 0xFFFF_0000 mask MUST be rejected with counterexample x = 32768!
            let leaky = SpecSyndrome::HighBitMaskI32 { mask: 0xFFFF_0000 };
            let ce = verify_spec_triple(div_kind, div_cand, leaky)
                .expect_err("leaky 0xFFFF_0000 mask must fail");
            assert_eq!(ce.a as u32, 32768);
        }
    }

    #[test]
    fn cegis_synthesizes_nonneg_half_sat_add_8_16_32_and_rejects_broken_candidate() {
        for width in [8u8, 16, 32] {
            let kind = SpecKernelKind::SatAddScalar { width };
            let cand = SloppyFastCandidate::NonnegHalfWrapAdd { width };
            let trace = build_common_trace(kind, 400);
            let res = synthesize_certified_syndrome(kind, cand, &trace, &[]);
            assert!(res.certified, "width {width} sat add must certify");
            assert!(res.speedup_ratio >= 1.5);
        }

        // Broken fast candidate fails soft-correctness threshold and never certifies.
        let kind = SpecKernelKind::DivI32Const(251);
        let trace = build_common_trace(kind, 400);
        let bad = synthesize_certified_syndrome(kind, SloppyFastCandidate::BrokenZero, &trace, &[]);
        assert!(!bad.certified);
        assert!(bad.pass_rate < 0.05);
    }

    #[test]
    fn cegis_feedback_loop_refutes_leaky_syndrome_and_converges() {
        // Seed CEGIS with ONLY `x = -1` (omitting `32768` and `65536`!) so round 1
        // picks the leaky sign-bit mask `0x8000_0000`, `verify_spec_triple` returns
        // `Err(32768)`, CEGIS appends `32768` to the bank, and a subsequent round
        // converges to the certified `0xFFFF_8000` mask!
        let kind = SpecKernelKind::DivI32Const(251);
        let (m, s) = spec_magic_div15_params(251).unwrap();
        let cand = SloppyFastCandidate::MagicDiv15 { d: 251, m, s };
        let trace = build_common_trace(kind, 200);
        let minimal_bank = [SpecInput::scalar1(-1)];
        let res = synthesize_certified_syndrome_with_bank(kind, cand, &trace, &minimal_bank);
        assert!(res.certified);
        assert!(
            res.cegis_rounds >= 2,
            "expected verifier refutation feedback loop (>= 2 rounds), got {}",
            res.cegis_rounds
        );
        assert!(
            res.counterexample_bank_size >= 2,
            "expected verifier refutation to grow bank (>= 2), got {}",
            res.counterexample_bank_size
        );
        assert_eq!(
            res.syndrome,
            Some(SpecSyndrome::HighBitMaskI32 { mask: 0xFFFF_8000 })
        );
    }
}
