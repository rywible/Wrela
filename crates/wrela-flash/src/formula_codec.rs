//! Phase 28: Per-Block Programmatic Formula Compression (`FormulaBank`),
//! Dual-Space `O(N log N)` WHT & Factored Integer Tensor-Train Execution,
//! Recursive Lobe Meta-Formulas, 32-Way GPU-Parallel Interleaved tANS +
//! Elias-Fano `SparseResidual` Codec, Zero-SSD `DefectM` Bypass, and
//! `RobustnessCert`-Certified Awake-to-Sleep Distillation.
//!
//! 100% pure integer (`i32`/`i64`/`u32`/`u64`) — ZERO floating-point arithmetic.
//! Mirrors `spec/WrelaSpec/FormulaBank.lean` bit-for-bit.

use crate::fnv1a64;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;

/// Magic header for serialized self-contained `FormulaSlab` payloads.
pub const FORMULA_SLAB_MAGIC: [u8; 4] = *b"WFMB";
/// Current wire format version for `FormulaSlab`.
pub const FORMULA_SLAB_VERSION: u16 = 1;
/// Number of independent GPU-parallel tANS lanes (1 warp / subgroup = 32 threads).
pub const TANS_LANES: usize = 32;
/// Maximum WHT spectral terms per block formula (§11.2: `k <= 64`).
pub const MAX_WHT_TERMS: usize = 64;
/// Maximum integer Tensor-Train rank per block formula (§11.2: `rank <= 8`).
pub const MAX_TT_RANK: usize = 8;

/// Normalized tANS probability table size (power of two).
const TANS_PROB_BITS: u32 = 8;
const TANS_PROB_SCALE: u32 = 1 << TANS_PROB_BITS; // 256
const TANS_STATE_LOWER: u32 = 1 << 16; // 65536 (renormalization lower bound)

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormulaError {
    InvalidDimensions(usize, usize),
    NonPowerOfTwo(usize),
    InvalidMagic,
    UnsupportedVersion(u16),
    TruncatedPayload(&'static str),
    ChecksumMismatch { expected: u64, actual: u64 },
    CorruptResidual(&'static str),
    ResidualMismatch { index: usize, expected: i64, actual: i64 },
    SleepPruningMarginExceeded { row: usize, row_l1: u64, x_max_abs: u64, margin: u64 },
    LobeDecodeMismatch(&'static str),
}

impl fmt::Display for FormulaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions(r, c) => write!(f, "invalid matrix dimensions {r}x{c}"),
            Self::NonPowerOfTwo(n) => write!(f, "WHT dimension {n} must be a positive power of two"),
            Self::InvalidMagic => write!(f, "invalid FormulaSlab magic bytes"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported FormulaSlab version {v}"),
            Self::TruncatedPayload(ctx) => write!(f, "truncated FormulaSlab payload in {ctx}"),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "FormulaSlab checksum mismatch: expected {expected:016x}, got {actual:016x}"
            ),
            Self::CorruptResidual(msg) => write!(f, "corrupt SparseResidual payload: {msg}"),
            Self::ResidualMismatch { index, expected, actual } => write!(
                f,
                "residual verification failed at output[{index}]: expected {expected}, got {actual}"
            ),
            Self::SleepPruningMarginExceeded { row, row_l1, x_max_abs, margin } => write!(
                f,
                "sleep pruning rejected on row {row}: L1({row_l1}) * x_max({x_max_abs}) > margin({margin})"
            ),
            Self::LobeDecodeMismatch(msg) => write!(f, "lobe meta-formula decode mismatch: {msg}"),
        }
    }
}

impl std::error::Error for FormulaError {}

// ============================================================================
// 1. Sparse 2D Walsh-Hadamard Transform (`WhtFormula`) & Dual-Space Execution
// ============================================================================

/// One exact integer 2D Walsh-Hadamard spectral term:
/// `coeff * (-1)^(popcount(u & i) ^ popcount(v & j))`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhtTerm {
    pub u: u32,
    pub v: u32,
    pub coeff: i32,
}

/// Sparse 2D Walsh-Hadamard block formula matching `FormulaBank.lean`'s `WhtFormula`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhtFormula {
    pub rows: usize,
    pub cols: usize,
    pub terms: Vec<WhtTerm>,
}

/// Parity of `popcount(a & b)` as `+1` (even) or `-1` (odd).
#[inline]
pub fn wht_sign(a: u32, b: u32) -> i64 {
    if ((a & b).count_ones() & 1) == 1 {
        -1
    } else {
        1
    }
}

/// Exact integer round-to-nearest division `round(num / den)` for `den > 0`.
#[inline]
fn round_div_i64(num: i64, den: i64) -> i64 {
    debug_assert!(den > 0);
    if num >= 0 {
        (num + (den >> 1)) / den
    } else {
        -((-num + (den >> 1)) / den)
    }
}

/// In-place 1D unnormalized Fast Walsh-Hadamard Transform in `O(N log N)` pure integer ops.
/// `data.len()` must be a power of two. Uses safe `split_at_mut` slices so LLVM emits SIMD butterflies.
pub fn fwht_1d_inplace(data: &mut [i64]) {
    butterflies(data);
}

fn butterflies<T>(data: &mut [T])
where
    T: Copy + std::ops::Add<Output = T> + std::ops::Sub<Output = T>,
{
    let n = data.len();
    debug_assert!(n > 0 && n.is_power_of_two());
    // Unrolled stride-1 and stride-2 radix-4 pass (zero slice-split overhead!)
    if n >= 4 {
        for c in data.chunks_exact_mut(4) {
            let x0 = c[0];
            let x1 = c[1];
            let x2 = c[2];
            let x3 = c[3];
            let s0 = x0 + x1;
            let s1 = x0 - x1;
            let s2 = x2 + x3;
            let s3 = x2 - x3;
            c[0] = s0 + s2;
            c[1] = s1 + s3;
            c[2] = s0 - s2;
            c[3] = s1 - s3;
        }
    } else if n == 2 {
        let a = data[0];
        let b = data[1];
        data[0] = a + b;
        data[1] = a - b;
        return;
    }
    let mut len = 4usize;
    while len < n {
        let step = len << 1;
        for chunk in data.chunks_exact_mut(step) {
            let (lo, hi) = chunk.split_at_mut(len);
            for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                let va = *a;
                let vb = *b;
                *a = va + vb;
                *b = va - vb;
            }
        }
        len = step;
    }
}

/// In row-major order, the low log2(n) bits select a column and the
/// high bits select a row. The flat transform performs exactly the row
/// stages followed by the column stages, without strided indexing.
pub fn fwht_2d_inplace(buf: &mut [i64], n: usize) {
    debug_assert!(n > 0 && n.is_power_of_two() && buf.len() == n * n);
    butterflies(buf);
}

/// Fit the top-`k` (`k <= 64`) exact integer 2D Walsh-Hadamard spectral terms to an
/// `n x n` block matrix in `< 0.5 ms` per 64 KB block via 2D Fastfood WHT butterfly!
pub fn fit_wht_topk(weights: &[i32], n: usize, max_k: usize) -> Result<WhtFormula, FormulaError> {
    if n == 0 || !n.is_power_of_two() {
        return Err(FormulaError::NonPowerOfTwo(n));
    }
    // A butterfly is a signed sum of at most len original weights.
    // Bound the whole transform and the extra half-unit for rounding.
    if n.checked_mul(n) != Some(weights.len()) || weights.len() > u32::MAX as usize {
        return Err(FormulaError::InvalidDimensions(n, n));
    }
    let k = max_k.min(MAX_WHT_TERMS);
    if k == 0 {
        return Ok(WhtFormula {
            rows: n,
            cols: n,
            terms: Vec::new(),
        });
    }
    // len is a power of four and at most 2^30. Even i32::MIN gives
    // magnitude <= 2^61. The operations cannot wrap, so allow SIMD
    // without per-lane overflow traps in checked builds.
    let mut spec: Vec<_> = weights.iter().map(|&w| std::num::Wrapping(i64::from(w))).collect();
    butterflies(&mut spec);

    let scale = (n as i64) * (n as i64);
    let mut top: Vec<(u64, u32, u32, i32)> = Vec::with_capacity(k + 1);
    let mut min_abs: u64 = 0;

    for u in 0..n {
        let base = u * n;
        for v in 0..n {
            let s = spec[base + v].0;
            let s_abs = s.unsigned_abs();
            // Fast prune: if rounded coeff would be 0 or strictly below current top-k threshold
            if s_abs < ((scale as u64) >> 1) {
                continue;
            }
            if top.len() == k && s_abs < min_abs {
                continue;
            }
            let c = round_div_i64(s, scale);
            if c == 0 {
                continue;
            }
            let c32 = c.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            let mag = (c32 as i64).unsigned_abs();
            let entry = (mag, u as u32, v as u32, c32);
            if top.len() < k {
                top.push(entry);
                if top.len() == k {
                    top.sort_unstable_by(|a, b| {
                        b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2))
                    });
                    min_abs = top[k - 1].0.saturating_mul(scale as u64).saturating_sub((scale as u64) >> 1);
                }
            } else {
                // Compare with smallest element at `top[k - 1]`
                let last = top[k - 1];
                let better = entry.0 > last.0
                    || (entry.0 == last.0 && (entry.1, entry.2) < (last.1, last.2));
                if better {
                    top[k - 1] = entry;
                    top.sort_unstable_by(|a, b| {
                        b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2))
                    });
                    min_abs = top[k - 1].0.saturating_mul(scale as u64).saturating_sub((scale as u64) >> 1);
                }
            }
        }
    }

    top.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2))
    });
    let terms = top
        .into_iter()
        .map(|(_, u, v, coeff)| WhtTerm { u, v, coeff })
        .collect();

    Ok(WhtFormula { rows: n, cols: n, terms })
}

/// Exact `i64` expansion of a `WhtFormula` without `i32` truncation.
pub fn expand_wht_i64(f: &WhtFormula) -> Vec<i64> {
    if f.rows.is_power_of_two() && f.cols.is_power_of_two() && f.rows == f.cols {
        let n = f.rows;
        let mut buf = vec![0i64; n * n];
        for t in &f.terms {
            if (t.u as usize) < n && (t.v as usize) < n {
                buf[(t.u as usize) * n + (t.v as usize)] += t.coeff as i64;
            }
        }
        fwht_2d_inplace(&mut buf, n);
        return buf;
    }
    let mut out = vec![0i64; f.rows * f.cols];
    for i in 0..f.rows {
        for j in 0..f.cols {
            let mut acc = 0i64;
            for t in &f.terms {
                acc += (t.coeff as i64) * wht_sign(t.u, i as u32) * wht_sign(t.v, j as u32);
            }
            out[i * f.cols + j] = acc;
        }
    }
    out
}

/// Expand a `WhtFormula` into its dense `rows x cols` integer matrix (`O(N^2 * k)` baseline).
/// Used as reference ground truth and for exact residual extraction.
pub fn expand_wht(f: &WhtFormula) -> Vec<i32> {
    expand_wht_i64(f).into_iter().map(|v| v as i32).collect()
}

/// Zero-allocation dual-space `O(N log N + k)` evaluation of `y = P_wht * x` into caller-provided
/// scratch buffers (`xhat.len() == f.cols`, `yhat.len() == f.rows`).
/// Matches `FormulaBank.lean`'s `evalWhtDual` & `wht_dual_eval_exact` BIT-FOR-BIT!
pub fn eval_wht_dual_into(
    f: &WhtFormula,
    x: &[i32],
    xhat: &mut [i64],
    yhat: &mut [i64],
) -> Result<(), FormulaError> {
    if x.len() != f.cols || xhat.len() != f.cols || yhat.len() != f.rows {
        return Err(FormulaError::InvalidDimensions(f.rows, x.len()));
    }
    if f.rows.is_power_of_two() && f.cols.is_power_of_two() {
        for (dst, &src) in xhat.iter_mut().zip(x.iter()) {
            *dst = src as i64;
        }
        fwht_1d_inplace(xhat);
        yhat.fill(0);
        for t in &f.terms {
            let u = t.u as usize;
            let v = t.v as usize;
            if u < f.rows && v < f.cols {
                yhat[u] += (t.coeff as i64) * xhat[v];
            }
        }
        fwht_1d_inplace(yhat);
        return Ok(());
    }
    yhat.fill(0);
    for t in &f.terms {
        let mut xhat_v = 0i64;
        for (j, &xj) in x.iter().enumerate() {
            xhat_v += wht_sign(t.v, j as u32) * (xj as i64);
        }
        let scaled = (t.coeff as i64) * xhat_v;
        for (i, yi) in yhat.iter_mut().enumerate() {
            *yi += scaled * wht_sign(t.u, i as u32);
        }
    }
    Ok(())
}

/// Dual-space `O(N log N + k)` evaluation of `y = P_wht * x` WITHOUT expanding the dense matrix!
/// Matches `FormulaBank.lean`'s `evalWhtDual` & `wht_dual_eval_exact` BIT-FOR-BIT!
pub fn eval_wht_dual(f: &WhtFormula, x: &[i32]) -> Result<Vec<i64>, FormulaError> {
    if x.len() != f.cols {
        return Err(FormulaError::InvalidDimensions(f.rows, x.len()));
    }
    let mut xhat = vec![0i64; f.cols];
    let mut yhat = vec![0i64; f.rows];
    eval_wht_dual_into(f, x, &mut xhat, &mut yhat)?;
    Ok(yhat)
}

/// Dense integer matrix-vector multiplication `y = W * x` (`O(N^2)` reference).
pub fn matmul_dense_int(w: &[i32], rows: usize, cols: usize, x: &[i32]) -> Result<Vec<i64>, FormulaError> {
    if w.len() != rows * cols || x.len() != cols {
        return Err(FormulaError::InvalidDimensions(rows, cols));
    }
    let mut out = vec![0i64; rows];
    for i in 0..rows {
        let row = &w[i * cols..(i + 1) * cols];
        let mut acc = 0i64;
        for j in 0..cols {
            acc += (row[j] as i64) * (x[j] as i64);
        }
        out[i] = acc;
    }
    Ok(out)
}

// ============================================================================
// 2. Exact Integer Tensor-Train (`TtFormula`) & Factored Contraction
// ============================================================================

/// Exact integer 3-core Tensor-Train factorization matching `FormulaBank.lean`'s `TtFormula`:
/// `M(i, j) = sum_{r1 < rank1} sum_{r2 < rank2} U[i, r1] * G[r1, r2] * V[r2, j]`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtFormula {
    pub rows: usize,
    pub cols: usize,
    pub rank1: usize,
    pub rank2: usize,
    /// Row-major `rows x rank1`
    pub u_core: Vec<i32>,
    /// Row-major `rank1 x rank2`
    pub g_core: Vec<i32>,
    /// Row-major `rank2 x cols`
    pub v_core: Vec<i32>,
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn slice_gcd_i64(xs: &[i64]) -> i64 {
    let mut g = 0u64;
    for &v in xs {
        g = gcd_u64(g, v.unsigned_abs());
        if g == 1 {
            return 1;
        }
    }
    if g == 0 { 1 } else { g as i64 }
}

/// Pure-integer greedy rank-`r` (`r <= 8`) Tensor-Train skeleton fitter.
/// Recovers exact low-rank integer blocks with zero residual and zero floating-point ops.
pub fn fit_tt_int(
    weights: &[i32],
    rows: usize,
    cols: usize,
    max_rank: usize,
) -> Result<TtFormula, FormulaError> {
    if rows == 0 || cols == 0 || weights.len() != rows * cols {
        return Err(FormulaError::InvalidDimensions(rows, cols));
    }
    let rmax = max_rank.min(MAX_TT_RANK);
    let mut rem: Vec<i64> = weights.iter().map(|&w| w as i64).collect();

    let mut u_cols: Vec<Vec<i32>> = Vec::new();
    let mut g_diag: Vec<i32> = Vec::new();
    let mut v_rows: Vec<Vec<i32>> = Vec::new();

    for _ in 0..rmax {
        // Pick deterministic maximum-magnitude pivot `(pi, pj)`
        let mut best_abs: u64 = 0;
        let mut pi = 0usize;
        let mut pj = 0usize;
        for i in 0..rows {
            let base = i * cols;
            for j in 0..cols {
                let mag = rem[base + j].unsigned_abs();
                if mag > best_abs {
                    best_abs = mag;
                    pi = i;
                    pj = j;
                }
            }
        }
        if best_abs == 0 {
            break;
        }
        let pivot = rem[pi * cols + pj];
        let mut col_vec = vec![0i64; rows];
        for i in 0..rows {
            col_vec[i] = rem[i * cols + pj];
        }
        let mut row_vec = vec![0i64; cols];
        for j in 0..cols {
            row_vec[j] = rem[pi * cols + j];
        }

        let gc = slice_gcd_i64(&col_vec);
        let gr = slice_gcd_i64(&row_vec);
        let u_unit: Vec<i64> = col_vec.iter().map(|&v| v / gc).collect();
        let v_unit: Vec<i64> = row_vec.iter().map(|&v| v / gr).collect();

        let denom = u_unit[pi].saturating_mul(v_unit[pj]);
        let (u_final, g_val, v_final) = if denom != 0 {
            let g_cand = if pivot % denom == 0 {
                pivot / denom
            } else {
                round_div_i64(pivot, denom)
            };
            if g_cand != 0
                && g_cand >= i32::MIN as i64
                && g_cand <= i32::MAX as i64
                && u_unit.iter().all(|&x| x >= i32::MIN as i64 && x <= i32::MAX as i64)
                && v_unit.iter().all(|&x| x >= i32::MIN as i64 && x <= i32::MAX as i64)
            {
                (u_unit, g_cand, v_unit)
            } else {
                // Safe unit fallback on the pivot entry
                let mut u1 = vec![0i64; rows];
                let mut v1 = vec![0i64; cols];
                u1[pi] = 1;
                v1[pj] = 1;
                (u1, pivot.clamp(i32::MIN as i64, i32::MAX as i64), v1)
            }
        } else {
            break;
        };

        // Check whether this rank-1 component strictly reduces L1 error before accepting!
        let mut old_l1: u128 = 0;
        let mut new_l1: u128 = 0;
        for i in 0..rows {
            let ui_g = u_final[i].saturating_mul(g_val);
            let base = i * cols;
            for j in 0..cols {
                let cur = rem[base + j];
                old_l1 += cur.unsigned_abs() as u128;
                let upd = cur.saturating_sub(ui_g.saturating_mul(v_final[j]));
                new_l1 += upd.unsigned_abs() as u128;
            }
        }
        if new_l1 >= old_l1 {
            break;
        }
        for i in 0..rows {
            let ui_g = u_final[i].saturating_mul(g_val);
            let base = i * cols;
            for j in 0..cols {
                rem[base + j] = rem[base + j].saturating_sub(ui_g.saturating_mul(v_final[j]));
            }
        }
        u_cols.push(u_final.into_iter().map(|x| x as i32).collect());
        g_diag.push(g_val as i32);
        v_rows.push(v_final.into_iter().map(|x| x as i32).collect());
    }

    let r = u_cols.len();
    let mut u_core = vec![0i32; rows * r];
    for i in 0..rows {
        for r1 in 0..r {
            u_core[i * r + r1] = u_cols[r1][i];
        }
    }
    let mut g_core = vec![0i32; r * r];
    for k in 0..r {
        g_core[k * r + k] = g_diag[k];
    }
    let mut v_core = vec![0i32; r * cols];
    for r2 in 0..r {
        v_core[r2 * cols..(r2 + 1) * cols].copy_from_slice(&v_rows[r2]);
    }

    Ok(TtFormula {
        rows,
        cols,
        rank1: r,
        rank2: r,
        u_core,
        g_core,
        v_core,
    })
}

/// Expand a `TtFormula` into its dense `rows x cols` integer matrix.
pub fn expand_tt(f: &TtFormula) -> Vec<i32> {
    let mut out = vec![0i32; f.rows * f.cols];
    if f.rank1 == 0 || f.rank2 == 0 {
        return out;
    }
    // Precompute `ug[i, r2] = sum_{r1} U[i, r1] * G[r1, r2]`
    let mut ug = vec![0i64; f.rows * f.rank2];
    for i in 0..f.rows {
        for r1 in 0..f.rank1 {
            let u = f.u_core[i * f.rank1 + r1] as i64;
            if u == 0 {
                continue;
            }
            for r2 in 0..f.rank2 {
                ug[i * f.rank2 + r2] += u * (f.g_core[r1 * f.rank2 + r2] as i64);
            }
        }
    }
    for i in 0..f.rows {
        for j in 0..f.cols {
            let mut acc = 0i64;
            for r2 in 0..f.rank2 {
                acc += ug[i * f.rank2 + r2] * (f.v_core[r2 * f.cols + j] as i64);
            }
            out[i * f.cols + j] = acc as i32;
        }
    }
    out
}

/// Factored `O((rows + cols) * r + r^2)` Tensor-Train contraction `U * (G * (V * x))`.
/// Matches `FormulaBank.lean`'s `evalTtFactored` & `tt_factored_eval_exact` BIT-FOR-BIT!
pub fn eval_tt_factored(f: &TtFormula, x: &[i32]) -> Result<Vec<i64>, FormulaError> {
    if x.len() != f.cols {
        return Err(FormulaError::InvalidDimensions(f.rows, x.len()));
    }
    if f.rank1 == 0 || f.rank2 == 0 {
        return Ok(vec![0i64; f.rows]);
    }
    let mut vx = vec![0i64; f.rank2];
    for r2 in 0..f.rank2 {
        let mut acc = 0i64;
        let row = &f.v_core[r2 * f.cols..(r2 + 1) * f.cols];
        for j in 0..f.cols {
            acc += (row[j] as i64) * (x[j] as i64);
        }
        vx[r2] = acc;
    }
    let mut gvx = vec![0i64; f.rank1];
    for r1 in 0..f.rank1 {
        let mut acc = 0i64;
        for r2 in 0..f.rank2 {
            acc += (f.g_core[r1 * f.rank2 + r2] as i64) * vx[r2];
        }
        gvx[r1] = acc;
    }
    let mut y = vec![0i64; f.rows];
    for i in 0..f.rows {
        let mut acc = 0i64;
        for r1 in 0..f.rank1 {
            acc += (f.u_core[i * f.rank1 + r1] as i64) * gvx[r1];
        }
        y[i] = acc;
    }
    Ok(y)
}

// ============================================================================
// 3. Recursive Lobe Meta-Formulas (`LobeMetaFormula` + Compact Deltas)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LobeMetaFormula {
    pub rows: usize,
    pub cols: usize,
    pub base_terms: Vec<WhtTerm>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockFormulaDelta {
    pub coeff_deltas: Vec<i32>,
    pub extra_terms: Vec<WhtTerm>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackedLobe {
    pub meta: LobeMetaFormula,
    pub block_deltas: Vec<BlockFormulaDelta>,
    /// Compact zigzag-varint serialized byte representation of `meta` + all `block_deltas`.
    pub wire_bytes: Vec<u8>,
}

#[inline]
fn zigzag_encode_i32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline]
fn zigzag_decode_u32(z: u32) -> i32 {
    ((z >> 1) as i32) ^ (-((z & 1) as i32))
}

fn push_varint_u32(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        } else {
            out.push(byte | 0x80);
        }
    }
}

fn read_varint_u32(src: &[u8], pos: &mut usize) -> Result<u32, FormulaError> {
    let mut shift = 0u32;
    let mut out = 0u32;
    loop {
        if *pos >= src.len() {
            return Err(FormulaError::TruncatedPayload("varint_u32"));
        }
        let b = src[*pos];
        *pos += 1;
        if shift == 28 && (b & 0xf0) != 0 {
            return Err(FormulaError::CorruptResidual("varint_u32 final-byte overflow"));
        }
        out |= ((b & 0x7f) as u32) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
        if shift >= 35 {
            return Err(FormulaError::CorruptResidual("varint overflow"));
        }
    }
}

/// Compress a group of neighboring block `WhtFormula`s into ONE shared `LobeMetaFormula`
/// plus compact per-block `BlockFormulaDelta`s.
/// Exact inverse of `decode_lobe_meta` (matching `lobe_meta_decode_exact`).
pub fn pack_lobe_meta(blocks: &[WhtFormula]) -> Result<PackedLobe, FormulaError> {
    if blocks.is_empty() {
        return Err(FormulaError::LobeDecodeMismatch("empty lobe block list"));
    }
    let rows = blocks[0].rows;
    let cols = blocks[0].cols;
    for b in blocks {
        if b.rows != rows || b.cols != cols {
            return Err(FormulaError::InvalidDimensions(b.rows, b.cols));
        }
    }

    // Identify `(u, v)` coordinates shared by ALL blocks (or majority >= 50%)
    let mut coord_coeffs: HashMap<(u32, u32), Vec<i32>> = HashMap::new();
    for b in blocks {
        for t in &b.terms {
            coord_coeffs.entry((t.u, t.v)).or_default().push(t.coeff);
        }
    }
    let mut shared_coords: Vec<(u32, u32)> = coord_coeffs
        .iter()
        .filter(|(_, cs)| cs.len() == blocks.len())
        .map(|(&uv, _)| uv)
        .collect();
    shared_coords.sort_unstable();

    let mut base_terms = Vec::with_capacity(shared_coords.len());
    for &(u, v) in &shared_coords {
        let mut cs = coord_coeffs.get(&(u, v)).cloned().unwrap_or_default();
        cs.sort_unstable();
        let median = cs[cs.len() / 2];
        base_terms.push(WhtTerm { u, v, coeff: median });
    }

    let meta = LobeMetaFormula {
        rows,
        cols,
        base_terms,
    };

    let mut block_deltas = Vec::with_capacity(blocks.len());
    for b in blocks {
        let mut term_map: HashMap<(u32, u32), i32> = HashMap::new();
        for t in &b.terms {
            *term_map.entry((t.u, t.v)).or_insert(0) += t.coeff;
        }
        let mut coeff_deltas = Vec::with_capacity(meta.base_terms.len());
        for bt in &meta.base_terms {
            let c = term_map.remove(&(bt.u, bt.v)).unwrap_or(0);
            coeff_deltas.push(c.wrapping_sub(bt.coeff));
        }
        let mut extra_terms: Vec<WhtTerm> = term_map
            .into_iter()
            .filter(|(_, c)| *c != 0)
            .map(|((u, v), coeff)| WhtTerm { u, v, coeff })
            .collect();
        extra_terms.sort_unstable_by_key(|t| (t.u, t.v));
        block_deltas.push(BlockFormulaDelta {
            coeff_deltas,
            extra_terms,
        });
    }

    // Serialize compact lobe wire format
    let mut wire_bytes = Vec::new();
    push_varint_u32(&mut wire_bytes, rows as u32);
    push_varint_u32(&mut wire_bytes, cols as u32);
    push_varint_u32(&mut wire_bytes, meta.base_terms.len() as u32);
    for t in &meta.base_terms {
        push_varint_u32(&mut wire_bytes, t.u);
        push_varint_u32(&mut wire_bytes, t.v);
        push_varint_u32(&mut wire_bytes, zigzag_encode_i32(t.coeff));
    }
    push_varint_u32(&mut wire_bytes, block_deltas.len() as u32);
    for d in &block_deltas {
        for &cd in &d.coeff_deltas {
            push_varint_u32(&mut wire_bytes, zigzag_encode_i32(cd));
        }
        push_varint_u32(&mut wire_bytes, d.extra_terms.len() as u32);
        for et in &d.extra_terms {
            push_varint_u32(&mut wire_bytes, et.u);
            push_varint_u32(&mut wire_bytes, et.v);
            push_varint_u32(&mut wire_bytes, zigzag_encode_i32(et.coeff));
        }
    }

    Ok(PackedLobe {
        meta,
        block_deltas,
        wire_bytes,
    })
}

/// Reconstruct a block `WhtFormula` from `LobeMetaFormula` + `BlockFormulaDelta`.
/// Matches `FormulaBank.lean`'s `decodeLobeBlock` & `lobe_meta_decode_exact`.
pub fn decode_lobe_meta(meta: &LobeMetaFormula, delta: &BlockFormulaDelta) -> Result<WhtFormula, FormulaError> {
    if delta.coeff_deltas.len() != meta.base_terms.len() {
        return Err(FormulaError::LobeDecodeMismatch(
            "coeff_deltas length differs from base_terms length",
        ));
    }
    let mut terms = Vec::with_capacity(meta.base_terms.len() + delta.extra_terms.len());
    for (bt, &cd) in meta.base_terms.iter().zip(delta.coeff_deltas.iter()) {
        terms.push(WhtTerm {
            u: bt.u,
            v: bt.v,
            coeff: bt.coeff.wrapping_add(cd),
        });
    }
    terms.extend_from_slice(&delta.extra_terms);
    Ok(WhtFormula {
        rows: meta.rows,
        cols: meta.cols,
        terms,
    })
}

fn push_varint_u64(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        } else {
            out.push(byte | 0x80);
        }
    }
}

fn read_varint_u64(src: &[u8], pos: &mut usize) -> Result<u64, FormulaError> {
    let mut shift = 0u32;
    let mut out = 0u64;
    loop {
        if *pos >= src.len() {
            return Err(FormulaError::TruncatedPayload("varint_u64"));
        }
        let b = src[*pos];
        *pos += 1;
        if shift == 63 && (b & 0xfe) != 0 {
            return Err(FormulaError::CorruptResidual("varint_u64 final-byte overflow"));
        }
        out |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
        if shift >= 64 {
            return Err(FormulaError::CorruptResidual("varint_u64 overflow"));
        }
    }
}

/// Deserialize a `PackedLobe` from its compact wire bytes (bounds-checked, no untrusted pre-allocation).
pub fn unpack_lobe_wire(wire: &[u8]) -> Result<(LobeMetaFormula, Vec<BlockFormulaDelta>), FormulaError> {
    let mut pos = 0usize;
    let rows = read_varint_u32(wire, &mut pos)? as usize;
    let cols = read_varint_u32(wire, &mut pos)? as usize;
    if rows == 0 || cols == 0 || rows > u16::MAX as usize || cols > u16::MAX as usize {
        return Err(FormulaError::InvalidDimensions(rows, cols));
    }
    let base_len = read_varint_u32(wire, &mut pos)? as usize;
    if base_len > MAX_WHT_TERMS || base_len.saturating_mul(3) > wire.len().saturating_sub(pos) {
        return Err(FormulaError::TruncatedPayload("lobe base_terms"));
    }
    let mut base_terms = Vec::with_capacity(base_len);
    for _ in 0..base_len {
        let u = read_varint_u32(wire, &mut pos)?;
        let v = read_varint_u32(wire, &mut pos)?;
        let coeff = zigzag_decode_u32(read_varint_u32(wire, &mut pos)?);
        base_terms.push(WhtTerm { u, v, coeff });
    }
    let num_blocks = read_varint_u32(wire, &mut pos)? as usize;
    let min_bytes_per_block = base_len.saturating_add(1);
    if num_blocks.saturating_mul(min_bytes_per_block) > wire.len().saturating_sub(pos) {
        return Err(FormulaError::TruncatedPayload("lobe num_blocks"));
    }
    let mut deltas = Vec::with_capacity(num_blocks);
    for _ in 0..num_blocks {
        let mut coeff_deltas = Vec::with_capacity(base_len);
        for _ in 0..base_len {
            coeff_deltas.push(zigzag_decode_u32(read_varint_u32(wire, &mut pos)?));
        }
        let extra_len = read_varint_u32(wire, &mut pos)? as usize;
        if extra_len > MAX_WHT_TERMS || extra_len.saturating_mul(3) > wire.len().saturating_sub(pos) {
            return Err(FormulaError::TruncatedPayload("lobe extra_terms"));
        }
        let mut extra_terms = Vec::with_capacity(extra_len);
        for _ in 0..extra_len {
            let u = read_varint_u32(wire, &mut pos)?;
            let v = read_varint_u32(wire, &mut pos)?;
            let coeff = zigzag_decode_u32(read_varint_u32(wire, &mut pos)?);
            extra_terms.push(WhtTerm { u, v, coeff });
        }
        deltas.push(BlockFormulaDelta {
            coeff_deltas,
            extra_terms,
        });
    }
    if pos != wire.len() {
        return Err(FormulaError::CorruptResidual("trailing bytes in PackedLobe wire"));
    }
    Ok((LobeMetaFormula { rows, cols, base_terms }, deltas))
}

// ============================================================================
// 4. Elias-Fano Index Gaps + 32-Way GPU-Parallel Interleaved tANS Residual Codec
// ============================================================================

/// Sparse residual exception entry matching `FormulaBank.lean`'s `SparseEntry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseEntry {
    pub row: u16,
    pub col: u16,
    pub val: i32,
}

/// Elias-Fano encoded strictly increasing index sequence in `[0, universe)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EliasFanoIndices {
    pub count: u32,
    pub universe: u32,
    pub low_bits: u8,
    pub low_data: Vec<u8>,
    pub high_bits: Vec<u8>,
}

/// Encode strictly increasing linear indices via Elias-Fano (low-bit packed + unary high gaps).
pub fn elias_fano_encode(indices: &[u32], universe: u32) -> Result<EliasFanoIndices, FormulaError> {
    let count = indices.len();
    if count == 0 {
        return Ok(EliasFanoIndices {
            count: 0,
            universe,
            low_bits: 0,
            low_data: Vec::new(),
            high_bits: Vec::new(),
        });
    }
    for w in indices.windows(2) {
        if w[1] <= w[0] {
            return Err(FormulaError::CorruptResidual(
                "Elias-Fano indices must be strictly increasing",
            ));
        }
    }
    if *indices.last().unwrap() >= universe {
        return Err(FormulaError::CorruptResidual("Elias-Fano index >= universe"));
    }

    let ratio = (universe as usize) / count.max(1);
    let low_bits = if ratio <= 1 {
        0u8
    } else {
        (usize::BITS - 1 - ratio.leading_zeros()).min(24) as u8
    };
    let low_mask: u32 = if low_bits == 0 { 0 } else { (1u32 << low_bits) - 1 };

    // Pack low bits LSB-first
    let total_low_bits = count * (low_bits as usize);
    let mut low_data = vec![0u8; (total_low_bits + 7) / 8];
    if low_bits > 0 {
        let mut bit_pos = 0usize;
        for &idx in indices {
            let lo = idx & low_mask;
            for b in 0..(low_bits as usize) {
                if ((lo >> b) & 1) != 0 {
                    low_data[bit_pos >> 3] |= 1u8 << (bit_pos & 7);
                }
                bit_pos += 1;
            }
        }
    }

    // Unary high bits: bit set at position `(idx >> low_bits) + k`
    let max_high = (*indices.last().unwrap() >> low_bits) as usize;
    let total_high_bits = max_high + count + 1;
    let mut high_bits = vec![0u8; (total_high_bits + 7) / 8];
    for (k, &idx) in indices.iter().enumerate() {
        let pos = ((idx >> low_bits) as usize) + k;
        high_bits[pos >> 3] |= 1u8 << (pos & 7);
    }

    Ok(EliasFanoIndices {
        count: count as u32,
        universe,
        low_bits,
        low_data,
        high_bits,
    })
}

/// Exact lossless decoder for `EliasFanoIndices`.
pub fn elias_fano_decode(ef: &EliasFanoIndices) -> Result<Vec<u32>, FormulaError> {
    let count = ef.count as usize;
    if count == 0 {
        return Ok(Vec::new());
    }
    if ef.low_bits > 24 {
        return Err(FormulaError::CorruptResidual("invalid Elias-Fano low_bits"));
    }
    if count > ef.universe as usize {
        return Err(FormulaError::CorruptResidual("Elias-Fano count > universe"));
    }
    // Every encoded element contributes one `1`-bit to `high_bits`, so `count <= 8 * high_bits.len()`.
    let total_hbits = ef.high_bits.len().saturating_mul(8);
    if count > total_hbits {
        return Err(FormulaError::CorruptResidual("Elias-Fano count exceeds high_bits capacity"));
    }
    let total_low_bits = count
        .checked_mul(ef.low_bits as usize)
        .ok_or(FormulaError::CorruptResidual("Elias-Fano low_bits size overflow"))?;
    let expected_low_bytes = total_low_bits.saturating_add(7) / 8;
    if ef.low_data.len() < expected_low_bytes {
        return Err(FormulaError::TruncatedPayload("elias_fano low_data"));
    }

    let mut highs = Vec::with_capacity(count);
    let mut seen = 0usize;
    for pos in 0..total_hbits {
        if ((ef.high_bits[pos >> 3] >> (pos & 7)) & 1) != 0 {
            let hi = pos - seen;
            if hi > u32::MAX as usize {
                return Err(FormulaError::CorruptResidual("Elias-Fano high value overflow"));
            }
            highs.push(hi as u32);
            seen += 1;
            if seen == count {
                break;
            }
        }
    }
    if highs.len() != count {
        return Err(FormulaError::CorruptResidual("Elias-Fano high bit count mismatch"));
    }

    let mut out = Vec::with_capacity(count);
    let mut bit_pos = 0usize;
    let mut prev: Option<u32> = None;
    for k in 0..count {
        let mut lo = 0u32;
        for b in 0..(ef.low_bits as usize) {
            if ((ef.low_data[bit_pos >> 3] >> (bit_pos & 7)) & 1) != 0 {
                lo |= 1u32 << b;
            }
            bit_pos += 1;
        }
        // Compute in u64 to prevent silent u32 left-shift wraparound on crafted streams!
        let idx_u64 = ((highs[k] as u64) << (ef.low_bits as u64)) | (lo as u64);
        if idx_u64 >= ef.universe as u64 {
            return Err(FormulaError::CorruptResidual("decoded Elias-Fano index >= universe"));
        }
        let idx = idx_u64 as u32;
        if let Some(p) = prev {
            if idx <= p {
                return Err(FormulaError::CorruptResidual(
                    "decoded Elias-Fano indices are not strictly increasing",
                ));
            }
        }
        prev = Some(idx);
        out.push(idx);
    }
    Ok(out)
}

/// 32-way GPU-parallel interleaved rANS/tANS stream for sparse residual values.
/// Each of the 32 lanes decodes independently in parallel on a 32-thread GPU subgroup!
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterleavedTans32 {
    pub count: u32,
    /// Alphabet of unique zigzagged values present in this slab (max 256; escape if larger).
    pub alphabet: Vec<i32>,
    /// Normalized frequency table summing to `TANS_PROB_SCALE = 256` (length == `alphabet.len()`).
    pub freqs: Vec<u16>,
    /// Final 32-bit rANS state for each of the 32 independent GPU lanes.
    pub lane_states: [u32; TANS_LANES],
    /// Per-lane reversed renormalization byte streams (concatenated with `lane_offsets`, len = 33).
    pub lane_offsets: Vec<u32>,
    pub lane_bytes: Vec<u8>,
    /// Overflow values when distinct residual magnitudes exceed 255 symbols (index-matched).
    pub escape_values: Vec<i32>,
}

fn normalize_freqs(raw_counts: &[u64]) -> Vec<u16> {
    let k = raw_counts.len();
    debug_assert!(k > 0 && k <= TANS_PROB_SCALE as usize);
    let total: u64 = raw_counts.iter().sum();
    let scale = TANS_PROB_SCALE as u64;
    let mut freqs = vec![1u16; k];
    let mut assigned: u64 = k as u64;
    let remaining_budget = scale - assigned;
    if total > 0 && remaining_budget > 0 {
        for i in 0..k {
            let extra = ((raw_counts[i] * remaining_budget) / total) as u16;
            freqs[i] += extra;
            assigned += extra as u64;
        }
    }
    // Distribute rounding slack deterministically to highest-frequency symbols
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| raw_counts[b].cmp(&raw_counts[a]).then_with(|| a.cmp(&b)));
    let mut idx = 0usize;
    while assigned < scale {
        freqs[order[idx % k]] += 1;
        assigned += 1;
        idx += 1;
    }
    freqs
}

/// Encode `values` using 32-way GPU-parallel interleaved rANS/tANS.
pub fn tans32_encode(values: &[i32]) -> InterleavedTans32 {
    let count = values.len();
    if count == 0 {
        return InterleavedTans32 {
            count: 0,
            alphabet: Vec::new(),
            freqs: Vec::new(),
            lane_states: [TANS_STATE_LOWER; TANS_LANES],
            lane_offsets: vec![0u32; TANS_LANES + 1],
            lane_bytes: Vec::new(),
            escape_values: Vec::new(),
        };
    }

    // Count distinct values deterministically
    let mut hist: HashMap<i32, u64> = HashMap::new();
    for &v in values {
        *hist.entry(v).or_insert(0) += 1;
    }
    let mut sorted_vals: Vec<(i32, u64)> = hist.into_iter().collect();
    sorted_vals.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let use_escape = sorted_vals.len() > 256;
    let max_direct = if use_escape { 255 } else { sorted_vals.len() };
    let mut alphabet: Vec<i32> = sorted_vals[..max_direct].iter().map(|&(v, _)| v).collect();
    let mut raw_counts: Vec<u64> = sorted_vals[..max_direct].iter().map(|&(_, c)| c).collect();
    let mut sym_map: HashMap<i32, usize> = HashMap::with_capacity(alphabet.len());
    for (i, &v) in alphabet.iter().enumerate() {
        sym_map.insert(v, i);
    }
    let esc_sym = if use_escape {
        let esc_cnt: u64 = sorted_vals[max_direct..].iter().map(|&(_, c)| c).sum();
        alphabet.push(i32::MIN); // sentinel slot for escape symbol
        raw_counts.push(esc_cnt);
        Some(max_direct)
    } else {
        None
    };

    let freqs = normalize_freqs(&raw_counts);
    let mut cum = vec![0u32; freqs.len()];
    let mut acc = 0u32;
    for i in 0..freqs.len() {
        cum[i] = acc;
        acc += freqs[i] as u32;
    }

    // Partition symbols across 32 independent GPU lanes (`lane = idx % 32`)
    let mut lane_syms: Vec<Vec<usize>> = vec![Vec::new(); TANS_LANES];
    let mut escape_values = Vec::new();
    for (idx, &v) in values.iter().enumerate() {
        let lane = idx & (TANS_LANES - 1);
        if let Some(&s) = sym_map.get(&v) {
            lane_syms[lane].push(s);
        } else {
            lane_syms[lane].push(esc_sym.unwrap());
            escape_values.push(v);
        }
    }

    // Encode each lane independently in reverse order (LIFO rANS)
    let mut lane_states = [TANS_STATE_LOWER; TANS_LANES];
    let mut lane_offsets = vec![0u32; TANS_LANES + 1];
    let mut lane_bytes = Vec::new();
    for lane in 0..TANS_LANES {
        let mut x = TANS_STATE_LOWER;
        let mut out_rev = Vec::new();
        for &s in lane_syms[lane].iter().rev() {
            let f = freqs[s] as u32;
            let c = cum[s];
            let x_max = ((TANS_STATE_LOWER >> TANS_PROB_BITS) << 8) * f;
            while x >= x_max {
                out_rev.push((x & 0xff) as u8);
                x >>= 8;
            }
            x = ((x / f) << TANS_PROB_BITS) + (x % f) + c;
        }
        out_rev.reverse();
        lane_states[lane] = x;
        lane_bytes.extend_from_slice(&out_rev);
        lane_offsets[lane + 1] = lane_bytes.len() as u32;
    }

    InterleavedTans32 {
        count: count as u32,
        alphabet,
        freqs,
        lane_states,
        lane_offsets,
        lane_bytes,
        escape_values,
    }
}

/// Exact lossless 32-way parallel decoder for `InterleavedTans32`.
pub fn tans32_decode(t: &InterleavedTans32) -> Result<Vec<i32>, FormulaError> {
    let count = t.count as usize;
    if count == 0 {
        return Ok(Vec::new());
    }
    // Cap direct standalone calls at 16M entries (far above any cortical block) to prevent OOM DoS
    if count > 16_777_216 {
        return Err(FormulaError::CorruptResidual("tANS count exceeds safe maximum"));
    }
    if t.alphabet.len() != t.freqs.len()
        || t.alphabet.is_empty()
        || t.alphabet.len() > TANS_PROB_SCALE as usize
    {
        return Err(FormulaError::CorruptResidual("invalid tANS alphabet/freq table"));
    }
    let freq_sum: u64 = t.freqs.iter().map(|&f| f as u64).sum();
    if freq_sum != TANS_PROB_SCALE as u64 {
        return Err(FormulaError::CorruptResidual("tANS frequencies do not sum to 256"));
    }
    if t.lane_offsets.len() != TANS_LANES + 1
        || t.lane_offsets[TANS_LANES] as usize != t.lane_bytes.len()
    {
        return Err(FormulaError::CorruptResidual("tANS lane_offsets mismatch"));
    }

    // Build 256-entry O(1) lookup table `(sym, start, freq)`
    let mut slot_sym = [0u16; TANS_PROB_SCALE as usize];
    let mut cum = vec![0u32; t.freqs.len()];
    let mut acc = 0u32;
    for (s, &f) in t.freqs.iter().enumerate() {
        cum[s] = acc;
        for slot in acc..(acc + f as u32) {
            slot_sym[slot as usize] = s as u16;
        }
        acc += f as u32;
    }

    let has_escape = !t.escape_values.is_empty();
    let esc_sym = if has_escape {
        Some(t.alphabet.len() - 1)
    } else {
        None
    };

    // Decode all 32 lanes independently (directly parallelizable on GPU subgroups!)
    let mut lane_decoded: Vec<Vec<usize>> = Vec::with_capacity(TANS_LANES);
    for lane in 0..TANS_LANES {
        let lane_count = if count > lane {
            1 + (count - 1 - lane) / TANS_LANES
        } else {
            0
        };
        let start = t.lane_offsets[lane] as usize;
        let end = t.lane_offsets[lane + 1] as usize;
        if end < start || end > t.lane_bytes.len() {
            return Err(FormulaError::CorruptResidual("tANS lane slice out of bounds"));
        }
        let stream = &t.lane_bytes[start..end];
        let mut cursor = 0usize;
        let mut x = t.lane_states[lane];
        let mut syms = Vec::with_capacity(lane_count);
        for _ in 0..lane_count {
            let slot = (x & (TANS_PROB_SCALE - 1)) as usize;
            let s = slot_sym[slot] as usize;
            let f = t.freqs[s] as u32;
            let c = cum[s];
            syms.push(s);
            x = f * (x >> TANS_PROB_BITS) + (slot as u32) - c;
            while x < TANS_STATE_LOWER && cursor < stream.len() {
                x = (x << 8) | (stream[cursor] as u32);
                cursor += 1;
            }
        }
        if x != TANS_STATE_LOWER || cursor != stream.len() {
            return Err(FormulaError::CorruptResidual("tANS final state verification failed"));
        }
        lane_decoded.push(syms);
    }

    let mut out = Vec::with_capacity(count);
    let mut esc_cursor = 0usize;
    for idx in 0..count {
        let lane = idx & (TANS_LANES - 1);
        let pos_in_lane = idx >> 5;
        let s = lane_decoded[lane][pos_in_lane];
        if Some(s) == esc_sym {
            if esc_cursor >= t.escape_values.len() {
                return Err(FormulaError::CorruptResidual("tANS escape stream underflow"));
            }
            out.push(t.escape_values[esc_cursor]);
            esc_cursor += 1;
        } else {
            out.push(t.alphabet[s]);
        }
    }
    if esc_cursor != t.escape_values.len() {
        return Err(FormulaError::CorruptResidual("tANS unconsumed trailing escape values"));
    }
    Ok(out)
}

/// Compressed sparse residual payload (Elias-Fano indices + 32-way GPU-parallel tANS values).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompressedResidual {
    pub rows: usize,
    pub cols: usize,
    pub indices: EliasFanoIndices,
    pub values: InterleavedTans32,
    /// FNV-1a 64-bit integrity digest over the serialized residual payload.
    pub digest: u64,
}

impl CompressedResidual {
    pub fn encode(rows: usize, cols: usize, entries: &[SparseEntry]) -> Result<Self, FormulaError> {
        if rows == 0 || cols == 0 || rows > u16::MAX as usize || cols > u16::MAX as usize {
            return Err(FormulaError::InvalidDimensions(rows, cols));
        }
        let universe = rows
            .checked_mul(cols)
            .ok_or(FormulaError::InvalidDimensions(rows, cols))?;
        let mut sorted: Vec<SparseEntry> = Vec::new();
        for &e in entries {
            if e.val == 0 {
                continue;
            }
            if (e.row as usize) >= rows || (e.col as usize) >= cols {
                return Err(FormulaError::CorruptResidual(
                    "SparseEntry coordinate out of matrix bounds",
                ));
            }
            sorted.push(e);
        }
        sorted.sort_unstable_by_key(|e| (e.row as u32) * (cols as u32) + (e.col as u32));
        let indices_raw: Vec<u32> = sorted
            .iter()
            .map(|e| (e.row as u32) * (cols as u32) + (e.col as u32))
            .collect();
        let vals_raw: Vec<i32> = sorted.iter().map(|e| e.val).collect();
        let indices = elias_fano_encode(&indices_raw, universe as u32)?;
        let values = tans32_encode(&vals_raw);
        let mut out = Self {
            rows,
            cols,
            indices,
            values,
            digest: 0,
        };
        out.digest = out.compute_digest();
        Ok(out)
    }

    pub fn compute_digest(&self) -> u64 {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(self.rows as u32).to_le_bytes());
        buf.extend_from_slice(&(self.cols as u32).to_le_bytes());
        buf.extend_from_slice(&self.indices.count.to_le_bytes());
        buf.extend_from_slice(&self.indices.universe.to_le_bytes());
        buf.push(self.indices.low_bits);
        buf.extend_from_slice(&(self.indices.low_data.len() as u32).to_le_bytes());
        buf.extend_from_slice(&self.indices.low_data);
        buf.extend_from_slice(&(self.indices.high_bits.len() as u32).to_le_bytes());
        buf.extend_from_slice(&self.indices.high_bits);
        buf.extend_from_slice(&self.values.count.to_le_bytes());
        buf.extend_from_slice(&(self.values.alphabet.len() as u32).to_le_bytes());
        for &a in &self.values.alphabet {
            buf.extend_from_slice(&a.to_le_bytes());
        }
        buf.extend_from_slice(&(self.values.freqs.len() as u32).to_le_bytes());
        for &f in &self.values.freqs {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        for &s in &self.values.lane_states {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        buf.extend_from_slice(&(self.values.lane_offsets.len() as u32).to_le_bytes());
        for &o in &self.values.lane_offsets {
            buf.extend_from_slice(&o.to_le_bytes());
        }
        buf.extend_from_slice(&(self.values.lane_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&self.values.lane_bytes);
        buf.extend_from_slice(&(self.values.escape_values.len() as u32).to_le_bytes());
        for &ev in &self.values.escape_values {
            buf.extend_from_slice(&ev.to_le_bytes());
        }
        fnv1a64(&buf)
    }

    pub fn verify_digest(&self) -> Result<(), FormulaError> {
        let actual = self.compute_digest();
        if actual != self.digest {
            return Err(FormulaError::ChecksumMismatch {
                expected: self.digest,
                actual,
            });
        }
        Ok(())
    }

    /// Validate structural bounds of the Elias-Fano + tANS container before decoding or allocating.
    pub fn validate_structure(&self) -> Result<(), FormulaError> {
        if self.rows == 0
            || self.cols == 0
            || self.rows > u16::MAX as usize
            || self.cols > u16::MAX as usize
        {
            return Err(FormulaError::InvalidDimensions(self.rows, self.cols));
        }
        let expected_universe = self
            .rows
            .checked_mul(self.cols)
            .ok_or(FormulaError::InvalidDimensions(self.rows, self.cols))?;
        if self.indices.universe as usize != expected_universe {
            return Err(FormulaError::CorruptResidual(
                "Elias-Fano universe does not match rows * cols",
            ));
        }
        if self.indices.count != self.values.count {
            return Err(FormulaError::CorruptResidual(
                "Elias-Fano count disagrees with tANS count",
            ));
        }
        let count = self.indices.count as usize;
        if count > expected_universe {
            return Err(FormulaError::CorruptResidual(
                "residual count exceeds rows * cols",
            ));
        }
        if count > 0 {
            if self.indices.low_bits > 24 {
                return Err(FormulaError::CorruptResidual("invalid Elias-Fano low_bits"));
            }
            if count > self.indices.high_bits.len().saturating_mul(8) {
                return Err(FormulaError::CorruptResidual(
                    "residual count exceeds Elias-Fano high_bits capacity",
                ));
            }
            let expected_low_bytes = count
                .checked_mul(self.indices.low_bits as usize)
                .ok_or(FormulaError::CorruptResidual("Elias-Fano low_bits overflow"))?
                .saturating_add(7)
                / 8;
            if self.indices.low_data.len() < expected_low_bytes {
                return Err(FormulaError::TruncatedPayload("elias_fano low_data"));
            }
        }
        Ok(())
    }

    pub fn decode(&self) -> Result<Vec<SparseEntry>, FormulaError> {
        self.verify_digest()?;
        self.validate_structure()?;
        let idxs = elias_fano_decode(&self.indices)?;
        let vals = tans32_decode(&self.values)?;
        if idxs.len() != vals.len() {
            return Err(FormulaError::CorruptResidual("Elias-Fano vs tANS count mismatch"));
        }
        let cols_u32 = self.cols as u32;
        Ok(idxs
            .into_iter()
            .zip(vals)
            .map(|(idx, val)| SparseEntry {
                row: (idx / cols_u32) as u16,
                col: (idx % cols_u32) as u16,
                val,
            })
            .collect())
    }

    /// Serialize this compressed residual into a compact self-contained binary wire payload.
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        push_varint_u32(&mut out, self.rows as u32);
        push_varint_u32(&mut out, self.cols as u32);
        push_varint_u32(&mut out, self.indices.count);
        if self.indices.count == 0 {
            out.extend_from_slice(&self.digest.to_le_bytes());
            return out;
        }
        push_varint_u32(&mut out, self.indices.universe);
        out.push(self.indices.low_bits);
        push_varint_u32(&mut out, self.indices.low_data.len() as u32);
        out.extend_from_slice(&self.indices.low_data);
        push_varint_u32(&mut out, self.indices.high_bits.len() as u32);
        out.extend_from_slice(&self.indices.high_bits);

        push_varint_u32(&mut out, self.values.alphabet.len() as u32);
        for &a in &self.values.alphabet {
            push_varint_u32(&mut out, zigzag_encode_i32(a));
        }
        for &f in &self.values.freqs {
            push_varint_u32(&mut out, f as u32);
        }
        let active_lanes = (self.values.count as usize).min(TANS_LANES);
        for lane in 0..active_lanes {
            out.extend_from_slice(&self.values.lane_states[lane].to_le_bytes());
            let len = self.values.lane_offsets[lane + 1] - self.values.lane_offsets[lane];
            push_varint_u32(&mut out, len);
        }
        out.extend_from_slice(&self.values.lane_bytes);
        push_varint_u32(&mut out, self.values.escape_values.len() as u32);
        for &ev in &self.values.escape_values {
            push_varint_u32(&mut out, zigzag_encode_i32(ev));
        }
        out.extend_from_slice(&self.digest.to_le_bytes());
        out
    }

    /// Deserialize a `CompressedResidual` from wire bytes and verify its FNV-1a64 digest.
    pub fn from_wire_bytes(src: &[u8], pos: &mut usize) -> Result<Self, FormulaError> {
        let rows = read_varint_u32(src, pos)? as usize;
        let cols = read_varint_u32(src, pos)? as usize;
        if rows == 0 || cols == 0 || rows > u16::MAX as usize || cols > u16::MAX as usize {
            return Err(FormulaError::InvalidDimensions(rows, cols));
        }
        let expected_universe = rows
            .checked_mul(cols)
            .ok_or(FormulaError::InvalidDimensions(rows, cols))?;
        let count = read_varint_u32(src, pos)?;
        if count as usize > expected_universe {
            return Err(FormulaError::CorruptResidual("wire residual count > rows * cols"));
        }
        if count == 0 {
            if 8 > src.len().saturating_sub(*pos) {
                return Err(FormulaError::TruncatedPayload("residual empty digest"));
            }
            let digest = u64::from_le_bytes(src[*pos..*pos + 8].try_into().unwrap());
            *pos += 8;
            let out = Self {
                rows,
                cols,
                indices: EliasFanoIndices {
                    count: 0,
                    universe: expected_universe as u32,
                    low_bits: 0,
                    low_data: Vec::new(),
                    high_bits: Vec::new(),
                },
                values: InterleavedTans32 {
                    count: 0,
                    alphabet: Vec::new(),
                    freqs: Vec::new(),
                    lane_states: [TANS_STATE_LOWER; TANS_LANES],
                    lane_offsets: vec![0u32; TANS_LANES + 1],
                    lane_bytes: Vec::new(),
                    escape_values: Vec::new(),
                },
                digest,
            };
            out.verify_digest()?;
            return Ok(out);
        }
        let universe = read_varint_u32(src, pos)?;
        if universe as usize != expected_universe {
            return Err(FormulaError::CorruptResidual("wire universe != rows * cols"));
        }
        if *pos >= src.len() {
            return Err(FormulaError::TruncatedPayload("elias_fano low_bits"));
        }
        let low_bits = src[*pos];
        *pos += 1;
        if low_bits > 24 {
            return Err(FormulaError::CorruptResidual("wire Elias-Fano low_bits > 24"));
        }
        let low_len = read_varint_u32(src, pos)? as usize;
        let expected_low_bytes = (count as usize)
            .checked_mul(low_bits as usize)
            .ok_or(FormulaError::CorruptResidual("wire Elias-Fano low_bits overflow"))?
            .saturating_add(7)
            / 8;
        if low_len < expected_low_bytes || low_len > src.len().saturating_sub(*pos) {
            return Err(FormulaError::TruncatedPayload("elias_fano low_data"));
        }
        let low_data = src[*pos..*pos + low_len].to_vec();
        *pos += low_len;
        let high_len = read_varint_u32(src, pos)? as usize;
        if (count as usize) > high_len.saturating_mul(8) || high_len > src.len().saturating_sub(*pos) {
            return Err(FormulaError::TruncatedPayload("elias_fano high_bits"));
        }
        let high_bits = src[*pos..*pos + high_len].to_vec();
        *pos += high_len;

        let alpha_len = read_varint_u32(src, pos)? as usize;
        if alpha_len == 0
            || alpha_len > TANS_PROB_SCALE as usize
            || alpha_len.saturating_mul(2) > src.len().saturating_sub(*pos)
        {
            return Err(FormulaError::CorruptResidual("invalid wire tANS alphabet length"));
        }
        let mut alphabet = Vec::with_capacity(alpha_len);
        for _ in 0..alpha_len {
            alphabet.push(zigzag_decode_u32(read_varint_u32(src, pos)?));
        }
        let mut freqs = Vec::with_capacity(alpha_len);
        for _ in 0..alpha_len {
            let fv = read_varint_u32(src, pos)?;
            if fv == 0 || fv > TANS_PROB_SCALE {
                return Err(FormulaError::CorruptResidual("wire tANS frequency out of 1..=256"));
            }
            freqs.push(fv as u16);
        }
        let active_lanes = (count as usize).min(TANS_LANES);
        let mut lane_states = [TANS_STATE_LOWER; TANS_LANES];
        let mut lane_offsets = vec![0u32; TANS_LANES + 1];
        let mut running = 0u32;
        for lane in 0..TANS_LANES {
            if lane < active_lanes {
                if 4 > src.len().saturating_sub(*pos) {
                    return Err(FormulaError::TruncatedPayload("tans lane_state"));
                }
                lane_states[lane] = u32::from_le_bytes(src[*pos..*pos + 4].try_into().unwrap());
                *pos += 4;
                let len = read_varint_u32(src, pos)?;
                running = running
                    .checked_add(len)
                    .ok_or(FormulaError::CorruptResidual("tANS lane_offsets overflow"))?;
            }
            lane_offsets[lane + 1] = running;
        }
        let total_lane_bytes = running as usize;
        if total_lane_bytes > src.len().saturating_sub(*pos) {
            return Err(FormulaError::TruncatedPayload("tans lane_bytes"));
        }
        let lane_bytes = src[*pos..*pos + total_lane_bytes].to_vec();
        *pos += total_lane_bytes;

        let esc_len = read_varint_u32(src, pos)? as usize;
        if esc_len > count as usize || esc_len > src.len().saturating_sub(*pos) {
            return Err(FormulaError::TruncatedPayload("tans escape_values"));
        }
        let mut escape_values = Vec::with_capacity(esc_len);
        for _ in 0..esc_len {
            escape_values.push(zigzag_decode_u32(read_varint_u32(src, pos)?));
        }
        if 8 > src.len().saturating_sub(*pos) {
            return Err(FormulaError::TruncatedPayload("residual digest"));
        }
        let digest = u64::from_le_bytes(src[*pos..*pos + 8].try_into().unwrap());
        *pos += 8;

        let out = Self {
            rows,
            cols,
            indices: EliasFanoIndices {
                count,
                universe,
                low_bits,
                low_data,
                high_bits,
            },
            values: InterleavedTans32 {
                count,
                alphabet,
                freqs,
                lane_states,
                lane_offsets,
                lane_bytes,
                escape_values,
            },
            digest,
        };
        out.verify_digest()?;
        Ok(out)
    }

    /// Exact serialized wire byte footprint of this sparse residual payload.
    pub fn compressed_byte_size(&self) -> usize {
        if self.indices.count == 0 {
            0
        } else {
            self.to_wire_bytes().len()
        }
    }
}

// ============================================================================
// 5. Self-Contained `FormulaSlab`, Zero-SSD Bypass (`DefectM`), and Sleep Distillation
// ============================================================================

/// Self-contained per-block formula slab (`W = P + R`, with exact bitwise XOR reconstruction
/// `W ^ P` supported alongside additive residual `W - P`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormulaSlab {
    pub block_id: u32,
    pub rows: usize,
    pub cols: usize,
    pub wht: WhtFormula,
    pub tt: Option<TtFormula>,
    pub residual: CompressedResidual,
    /// RAM-resident syndrome/defect count (`0` => ZERO sparse residuals => zero-SSD bypass!).
    pub defect_mask: u64,
    /// FNV-1a 64-bit checksum over the entire slab.
    pub slab_checksum: u64,
}

impl FormulaSlab {
    /// Fit a lossless `FormulaSlab` (`WhtFormula` + optional `TtFormula` + exact `CompressedResidual`)
    /// to dense integer block `weights` (`rows x cols`).
    pub fn fit_lossless(
        block_id: u32,
        weights: &[i32],
        rows: usize,
        cols: usize,
        max_wht_k: usize,
        max_tt_rank: usize,
    ) -> Result<Self, FormulaError> {
        if rows == 0
            || cols == 0
            || rows > u16::MAX as usize
            || cols > u16::MAX as usize
            || weights.len() != rows.saturating_mul(cols)
        {
            return Err(FormulaError::InvalidDimensions(rows, cols));
        }
        let wht = if rows == cols && rows.is_power_of_two() && max_wht_k > 0 {
            fit_wht_topk(weights, rows, max_wht_k)?
        } else {
            WhtFormula {
                rows,
                cols,
                terms: Vec::new(),
            }
        };
        let mut pred_i64 = expand_wht_i64(&wht);
        let tt = if max_tt_rank > 0 {
            let mut rem_after_wht = Vec::with_capacity(weights.len());
            for (&w, &p) in weights.iter().zip(pred_i64.iter()) {
                let diff = (w as i64) - p;
                if diff < i32::MIN as i64 || diff > i32::MAX as i64 {
                    return Err(FormulaError::CorruptResidual(
                        "post-WHT residual exceeds i32 exact range",
                    ));
                }
                rem_after_wht.push(diff as i32);
            }
            let fitted = fit_tt_int(&rem_after_wht, rows, cols, max_tt_rank)?;
            if fitted.rank1 > 0 {
                // Exact i64 TT expansion to avoid i32 truncation relative to i64 eval_dual
                let mut ug = vec![0i64; rows * fitted.rank2];
                for i in 0..rows {
                    for r1 in 0..fitted.rank1 {
                        let u = fitted.u_core[i * fitted.rank1 + r1] as i64;
                        if u == 0 {
                            continue;
                        }
                        for r2 in 0..fitted.rank2 {
                            ug[i * fitted.rank2 + r2] +=
                                u * (fitted.g_core[r1 * fitted.rank2 + r2] as i64);
                        }
                    }
                }
                for i in 0..rows {
                    for j in 0..cols {
                        let mut acc = 0i64;
                        for r2 in 0..fitted.rank2 {
                            acc += ug[i * fitted.rank2 + r2]
                                * (fitted.v_core[r2 * cols + j] as i64);
                        }
                        pred_i64[i * cols + j] += acc;
                    }
                }
                Some(fitted)
            } else {
                None
            }
        } else {
            None
        };

        let mut entries = Vec::new();
        for i in 0..rows {
            let base = i * cols;
            for j in 0..cols {
                let d_i64 = (weights[base + j] as i64) - pred_i64[base + j];
                if d_i64 != 0 {
                    if d_i64 < i32::MIN as i64 || d_i64 > i32::MAX as i64 {
                        return Err(FormulaError::CorruptResidual(
                            "residual entry exceeds exact i32 range",
                        ));
                    }
                    entries.push(SparseEntry {
                        row: i as u16,
                        col: j as u16,
                        val: d_i64 as i32,
                    });
                }
            }
        }
        let residual = CompressedResidual::encode(rows, cols, &entries)?;
        let defect_mask = entries.len() as u64;
        let mut slab = Self {
            block_id,
            rows,
            cols,
            wht,
            tt,
            residual,
            defect_mask,
            slab_checksum: 0,
        };
        slab.slab_checksum = slab.compute_checksum();
        Ok(slab)
    }

    pub fn compute_checksum(&self) -> u64 {
        let mut buf = Vec::new();
        buf.extend_from_slice(&FORMULA_SLAB_MAGIC);
        buf.extend_from_slice(&FORMULA_SLAB_VERSION.to_le_bytes());
        buf.extend_from_slice(&self.block_id.to_le_bytes());
        buf.extend_from_slice(&(self.rows as u32).to_le_bytes());
        buf.extend_from_slice(&(self.cols as u32).to_le_bytes());
        buf.extend_from_slice(&self.defect_mask.to_le_bytes());
        buf.extend_from_slice(&(self.wht.terms.len() as u32).to_le_bytes());
        for t in &self.wht.terms {
            buf.extend_from_slice(&t.u.to_le_bytes());
            buf.extend_from_slice(&t.v.to_le_bytes());
            buf.extend_from_slice(&t.coeff.to_le_bytes());
        }
        if let Some(tt) = &self.tt {
            buf.push(1);
            buf.extend_from_slice(&(tt.rank1 as u32).to_le_bytes());
            buf.extend_from_slice(&(tt.rank2 as u32).to_le_bytes());
            for &v in &tt.u_core {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &tt.g_core {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &tt.v_core {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        } else {
            buf.push(0);
        }
        buf.extend_from_slice(&self.residual.compute_digest().to_le_bytes());
        fnv1a64(&buf)
    }

    pub fn verify_integrity(&self) -> Result<(), FormulaError> {
        if self.rows == 0
            || self.cols == 0
            || self.rows > u16::MAX as usize
            || self.cols > u16::MAX as usize
        {
            return Err(FormulaError::InvalidDimensions(self.rows, self.cols));
        }
        if self.wht.rows != self.rows || self.wht.cols != self.cols {
            return Err(FormulaError::InvalidDimensions(self.wht.rows, self.wht.cols));
        }
        if self.wht.terms.len() > MAX_WHT_TERMS {
            return Err(FormulaError::CorruptResidual("wht term count exceeds MAX_WHT_TERMS"));
        }
        for t in &self.wht.terms {
            if (t.u as usize) >= self.rows || (t.v as usize) >= self.cols {
                return Err(FormulaError::CorruptResidual(
                    "wht term coordinate out of matrix bounds",
                ));
            }
        }
        if let Some(tt) = &self.tt {
            if tt.rows != self.rows
                || tt.cols != self.cols
                || tt.rank1 > MAX_TT_RANK
                || tt.rank2 > MAX_TT_RANK
                || tt.u_core.len() != self.rows.saturating_mul(tt.rank1)
                || tt.g_core.len() != tt.rank1.saturating_mul(tt.rank2)
                || tt.v_core.len() != tt.rank2.saturating_mul(self.cols)
            {
                return Err(FormulaError::CorruptResidual("TT core dimensions mismatch"));
            }
        }
        if self.residual.rows != self.rows || self.residual.cols != self.cols {
            return Err(FormulaError::CorruptResidual("residual dimensions mismatch"));
        }
        self.residual.validate_structure()?;
        if self.defect_mask != self.residual.indices.count as u64 {
            return Err(FormulaError::CorruptResidual(
                "defect_mask disagrees with sparse residual count",
            ));
        }
        self.residual.verify_digest()?;
        let actual = self.compute_checksum();
        if actual != self.slab_checksum {
            return Err(FormulaError::ChecksumMismatch {
                expected: self.slab_checksum,
                actual,
            });
        }
        Ok(())
    }

    /// Evaluate the formula part ONLY (`evalWhtDual + evalTtFactored`) without touching residual storage.
    pub fn eval_formula_only(&self, x: &[i32]) -> Result<Vec<i64>, FormulaError> {
        let mut y = eval_wht_dual(&self.wht, x)?;
        if let Some(tt) = &self.tt {
            let yt = eval_tt_factored(tt, x)?;
            for (a, b) in y.iter_mut().zip(yt.iter()) {
                *a += *b;
            }
        }
        Ok(y)
    }

    /// Full dual-space evaluation `evalFormulaDual = eval_formula_only + sparse_residual * x`.
    /// When `defect_mask == 0`, skips decoding `SparseResidual` completely (zero-SSD bypass!).
    pub fn eval_dual(&self, x: &[i32]) -> Result<(Vec<i64>, bool), FormulaError> {
        self.verify_integrity()?;
        let mut y = self.eval_formula_only(x)?;
        if self.defect_mask == 0 {
            return Ok((y, true)); // bypassed SSD residual read!
        }
        let entries = self.residual.decode()?;
        for e in entries {
            y[e.row as usize] += (e.val as i64) * (x[e.col as usize] as i64);
        }
        Ok((y, false))
    }

    /// Verify that `eval_dual(x) == matmul_dense_int(target, x)` bit-for-bit; rejects mismatches!
    pub fn verify_exact_on_input(&self, target: &[i32], x: &[i32]) -> Result<(), FormulaError> {
        let (got, _) = self.eval_dual(x)?;
        let expected = matmul_dense_int(target, self.rows, self.cols, x)?;
        for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            if g != e {
                return Err(FormulaError::ResidualMismatch {
                    index: idx,
                    expected: e,
                    actual: g,
                });
            }
        }
        Ok(())
    }

    /// Exact bitwise-XOR lossless weight reconstruction `W(i, j) = P(i, j) ^ R_xor(i, j)`.
    pub fn fit_xor_residual(&self, target: &[i32]) -> Result<Vec<u32>, FormulaError> {
        if target.len() != self.rows * self.cols {
            return Err(FormulaError::InvalidDimensions(self.rows, self.cols));
        }
        let mut p = expand_wht(&self.wht);
        if let Some(tt) = &self.tt {
            let te = expand_tt(tt);
            for (a, &b) in p.iter_mut().zip(te.iter()) {
                *a = a.wrapping_add(b);
            }
        }
        Ok(target
            .iter()
            .zip(p.iter())
            .map(|(&w, &pv)| (w as u32) ^ (pv as u32))
            .collect())
    }

    pub fn reconstruct_xor(&self, xor_res: &[u32]) -> Result<Vec<i32>, FormulaError> {
        if xor_res.len() != self.rows * self.cols {
            return Err(FormulaError::InvalidDimensions(self.rows, self.cols));
        }
        let mut p = expand_wht(&self.wht);
        if let Some(tt) = &self.tt {
            let te = expand_tt(tt);
            for (a, &b) in p.iter_mut().zip(te.iter()) {
                *a = a.wrapping_add(b);
            }
        }
        Ok(p.iter()
            .zip(xor_res.iter())
            .map(|(&pv, &rv)| ((pv as u32) ^ rv) as i32)
            .collect())
    }

    /// Serialize this standalone `FormulaSlab` into a self-contained `.wfmb` binary wire payload.
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&FORMULA_SLAB_MAGIC);
        out.extend_from_slice(&FORMULA_SLAB_VERSION.to_le_bytes());
        push_varint_u32(&mut out, self.block_id);
        push_varint_u32(&mut out, self.rows as u32);
        push_varint_u32(&mut out, self.cols as u32);
        push_varint_u64(&mut out, self.defect_mask);
        push_varint_u32(&mut out, self.wht.terms.len() as u32);
        for t in &self.wht.terms {
            push_varint_u32(&mut out, t.u);
            push_varint_u32(&mut out, t.v);
            push_varint_u32(&mut out, zigzag_encode_i32(t.coeff));
        }
        if let Some(tt) = &self.tt {
            out.push(1);
            push_varint_u32(&mut out, tt.rank1 as u32);
            push_varint_u32(&mut out, tt.rank2 as u32);
            for &v in tt.u_core.iter().chain(&tt.g_core).chain(&tt.v_core) {
                push_varint_u32(&mut out, zigzag_encode_i32(v));
            }
        } else {
            out.push(0);
        }
        if self.defect_mask > 0 {
            let rbytes = self.residual.to_wire_bytes();
            push_varint_u32(&mut out, rbytes.len() as u32);
            out.extend_from_slice(&rbytes);
        }
        out.extend_from_slice(&self.slab_checksum.to_le_bytes());
        out
    }

    /// Deserialize a standalone `FormulaSlab` from `.wfmb` wire bytes and verify its checksum.
    pub fn from_wire_bytes(src: &[u8]) -> Result<Self, FormulaError> {
        if src.len() < 14 {
            return Err(FormulaError::TruncatedPayload("slab header"));
        }
        if src[0..4] != FORMULA_SLAB_MAGIC {
            return Err(FormulaError::InvalidMagic);
        }
        let version = u16::from_le_bytes([src[4], src[5]]);
        if version != FORMULA_SLAB_VERSION {
            return Err(FormulaError::UnsupportedVersion(version));
        }
        let mut pos = 6usize;
        let block_id = read_varint_u32(src, &mut pos)?;
        let rows = read_varint_u32(src, &mut pos)? as usize;
        let cols = read_varint_u32(src, &mut pos)? as usize;
        if rows == 0 || cols == 0 || rows > u16::MAX as usize || cols > u16::MAX as usize {
            return Err(FormulaError::InvalidDimensions(rows, cols));
        }
        let defect_mask = read_varint_u64(src, &mut pos)?;
        let wht_len = read_varint_u32(src, &mut pos)? as usize;
        if wht_len > MAX_WHT_TERMS || wht_len.saturating_mul(3) > src.len().saturating_sub(pos) {
            return Err(FormulaError::TruncatedPayload("slab wht_terms"));
        }
        let mut terms = Vec::with_capacity(wht_len);
        for _ in 0..wht_len {
            let u = read_varint_u32(src, &mut pos)?;
            let v = read_varint_u32(src, &mut pos)?;
            let coeff = zigzag_decode_u32(read_varint_u32(src, &mut pos)?);
            terms.push(WhtTerm { u, v, coeff });
        }
        if pos >= src.len() {
            return Err(FormulaError::TruncatedPayload("tt flag"));
        }
        let has_tt = src[pos];
        pos += 1;
        let tt = match has_tt {
            0 => None,
            1 => {
                let rank1 = read_varint_u32(src, &mut pos)? as usize;
                let rank2 = read_varint_u32(src, &mut pos)? as usize;
                if rank1 > MAX_TT_RANK || rank2 > MAX_TT_RANK {
                    return Err(FormulaError::CorruptResidual("wire TT rank exceeds MAX_TT_RANK"));
                }
                let u_len = rows
                    .checked_mul(rank1)
                    .ok_or(FormulaError::InvalidDimensions(rows, rank1))?;
                let g_len = rank1
                    .checked_mul(rank2)
                    .ok_or(FormulaError::InvalidDimensions(rank1, rank2))?;
                let v_len = rank2
                    .checked_mul(cols)
                    .ok_or(FormulaError::InvalidDimensions(rank2, cols))?;
                let total_tt = u_len
                    .checked_add(g_len)
                    .and_then(|x| x.checked_add(v_len))
                    .ok_or(FormulaError::CorruptResidual("wire TT core size overflow"))?;
                if total_tt > src.len().saturating_sub(pos) {
                    return Err(FormulaError::TruncatedPayload("slab tt cores"));
                }
                let mut u_core = Vec::with_capacity(u_len);
                for _ in 0..u_len {
                    u_core.push(zigzag_decode_u32(read_varint_u32(src, &mut pos)?));
                }
                let mut g_core = Vec::with_capacity(g_len);
                for _ in 0..g_len {
                    g_core.push(zigzag_decode_u32(read_varint_u32(src, &mut pos)?));
                }
                let mut v_core = Vec::with_capacity(v_len);
                for _ in 0..v_len {
                    v_core.push(zigzag_decode_u32(read_varint_u32(src, &mut pos)?));
                }
                Some(TtFormula {
                    rows,
                    cols,
                    rank1,
                    rank2,
                    u_core,
                    g_core,
                    v_core,
                })
            }
            _ => return Err(FormulaError::CorruptResidual("invalid has_tt tag byte")),
        };
        let residual = if defect_mask > 0 {
            let rlen = read_varint_u32(src, &mut pos)? as usize;
            if rlen > src.len().saturating_sub(pos) {
                return Err(FormulaError::TruncatedPayload("slab residual"));
            }
            let mut rpos = 0usize;
            let r = CompressedResidual::from_wire_bytes(&src[pos..pos + rlen], &mut rpos)?;
            if rpos != rlen {
                return Err(FormulaError::CorruptResidual("trailing bytes in slab residual"));
            }
            pos += rlen;
            r
        } else {
            CompressedResidual::encode(rows, cols, &[])?
        };
        if 8 > src.len().saturating_sub(pos) {
            return Err(FormulaError::TruncatedPayload("slab checksum"));
        }
        let slab_checksum = u64::from_le_bytes(src[pos..pos + 8].try_into().unwrap());
        pos += 8;
        if pos != src.len() {
            return Err(FormulaError::CorruptResidual("trailing bytes after slab checksum"));
        }
        let slab = Self {
            block_id,
            rows,
            cols,
            wht: WhtFormula { rows, cols, terms },
            tt,
            residual,
            defect_mask,
            slab_checksum,
        };
        slab.verify_integrity()?;
        Ok(slab)
    }

    /// Exact serialized standalone `.wfmb` wire byte footprint of this `FormulaSlab`.
    pub fn standalone_byte_size(&self) -> usize {
        self.to_wire_bytes().len()
    }
}

/// Exact integer L1-margin certificate checker matching `FormulaBank.lean`'s `checkSleepDistillCert`.
pub fn check_sleep_distill_cert(
    rows: usize,
    dropped: &[SparseEntry],
    x_max_abs: u64,
    margin: u64,
) -> Result<(), FormulaError> {
    let mut row_l1 = vec![0u64; rows];
    for e in dropped {
        let r = e.row as usize;
        if r < rows {
            row_l1[r] = row_l1[r].saturating_add((e.val as i64).unsigned_abs());
        }
    }
    for (r, &l1) in row_l1.iter().enumerate() {
        if (l1 as u128) * (x_max_abs as u128) > (margin as u128) {
            return Err(FormulaError::SleepPruningMarginExceeded {
                row: r,
                row_l1: l1,
                x_max_abs,
                margin,
            });
        }
    }
    Ok(())
}

/// Prune `dropped` entries from `slab` ONLY if:
/// 1. `slab.verify_integrity()` passes,
/// 2. `kept ++ dropped` is an EXACT multiset partition of `slab.residual` (matching Lean's
///    `hSplit : orig.residual = kept ++ dropped` in `sleep_distill_preserves_decisions`), AND
/// 3. `check_sleep_distill_cert` certifies every row L1 bound inside `margin`.
pub fn apply_certified_sleep_pruning(
    slab: &FormulaSlab,
    kept: &[SparseEntry],
    dropped: &[SparseEntry],
    x_max_abs: u64,
    margin: u64,
) -> Result<FormulaSlab, FormulaError> {
    slab.verify_integrity()?;
    // Enforce exact partition `orig.residual == kept ++ dropped` (ignoring zero-valued no-ops)
    let mut orig_entries: Vec<(u16, u16, i32)> = slab
        .residual
        .decode()?
        .into_iter()
        .filter(|e| e.val != 0)
        .map(|e| (e.row, e.col, e.val))
        .collect();
    let mut combined: Vec<(u16, u16, i32)> = kept
        .iter()
        .chain(dropped.iter())
        .filter(|e| e.val != 0)
        .map(|e| (e.row, e.col, e.val))
        .collect();
    orig_entries.sort_unstable();
    combined.sort_unstable();
    if orig_entries != combined {
        return Err(FormulaError::CorruptResidual(
            "kept ++ dropped does not partition orig.residual",
        ));
    }

    check_sleep_distill_cert(slab.rows, dropped, x_max_abs, margin)?;
    let residual = CompressedResidual::encode(slab.rows, slab.cols, kept)?;
    let defect_mask = residual.indices.count as u64;
    let mut out = FormulaSlab {
        block_id: slab.block_id,
        rows: slab.rows,
        cols: slab.cols,
        wht: slab.wht.clone(),
        tt: slab.tt.clone(),
        residual,
        defect_mask,
        slab_checksum: 0,
    };
    out.slab_checksum = out.compute_checksum();
    Ok(out)
}

/// Summary report from unified awake-to-sleep distillation (`sleep_distill_bank`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SleepDistillReport {
    pub block_count: usize,
    pub total_weights: usize,
    /// Raw E8 `0.375 bits/weight` baseline footprint in bytes (`ceil(total_weights * 3 / 64)`).
    pub raw_e8_bytes: usize,
    /// Total compressed `FormulaBank` bytes (shared lobe meta-formula + deltas + residuals).
    pub compressed_bank_bytes: usize,
    /// Exact integer compression ratio scaled by 100 (`ratio_x100 = raw_e8 * 100 / compressed`).
    pub compression_ratio_x100: u64,
    pub zero_ssd_bypass_blocks: usize,
    pub total_residual_entries_before_prune: usize,
    pub total_residual_entries_after_prune: usize,
    pub wht_fit_us_per_block: u64,
}

/// Distilled cortical bank holding the shared `PackedLobe` meta-formula + per-block `FormulaSlab`s
/// with RAM-resident `defect_masks` for zero-SSD bypass and exact serialized `bank_wire_bytes`.
#[derive(Clone, Debug)]
pub struct DistilledFormulaBank {
    pub lobe: PackedLobe,
    pub slabs: Vec<FormulaSlab>,
    pub ram_defect_masks: Vec<u64>,
    pub bank_wire_bytes: Vec<u8>,
    pub report: SleepDistillReport,
}

impl DistilledFormulaBank {
    /// Verify the trailing FNV-1a64 checksum and decode all `FormulaSlab`s from `bank_wire_bytes`.
    pub fn from_bank_wire_bytes(wire: &[u8]) -> Result<Vec<FormulaSlab>, FormulaError> {
        if wire.len() < 14 {
            return Err(FormulaError::TruncatedPayload("bank header"));
        }
        if wire[0..4] != FORMULA_SLAB_MAGIC {
            return Err(FormulaError::InvalidMagic);
        }
        let version = u16::from_le_bytes([wire[4], wire[5]]);
        if version != FORMULA_SLAB_VERSION {
            return Err(FormulaError::UnsupportedVersion(version));
        }
        let body_len = wire.len() - 8;
        let expected_ck = u64::from_le_bytes(wire[body_len..].try_into().unwrap());
        let actual_ck = fnv1a64(&wire[..body_len]);
        if actual_ck != expected_ck {
            return Err(FormulaError::ChecksumMismatch {
                expected: expected_ck,
                actual: actual_ck,
            });
        }
        let body = &wire[..body_len];
        let mut pos = 6usize;
        let lobe_len = read_varint_u32(body, &mut pos)? as usize;
        if lobe_len > body.len().saturating_sub(pos) {
            return Err(FormulaError::TruncatedPayload("bank lobe_wire"));
        }
        let (meta, deltas) = unpack_lobe_wire(&body[pos..pos + lobe_len])?;
        pos += lobe_len;
        let n_blocks = deltas.len();
        let mask_bytes_len = (n_blocks + 7) / 8;
        if mask_bytes_len > body.len().saturating_sub(pos) {
            return Err(FormulaError::TruncatedPayload("bank defect mask"));
        }
        let mask_bits = &body[pos..pos + mask_bytes_len];
        pos += mask_bytes_len;

        let mut slabs = Vec::with_capacity(n_blocks);
        for (bid, delta) in deltas.iter().enumerate() {
            let wht = decode_lobe_meta(&meta, delta)?;
            if pos >= body.len() {
                return Err(FormulaError::TruncatedPayload("bank slab tt flag"));
            }
            let has_tt = body[pos];
            pos += 1;
            let tt = match has_tt {
                0 => None,
                1 => {
                    let rank1 = read_varint_u32(body, &mut pos)? as usize;
                    let rank2 = read_varint_u32(body, &mut pos)? as usize;
                    if rank1 > MAX_TT_RANK || rank2 > MAX_TT_RANK {
                        return Err(FormulaError::CorruptResidual("bank TT rank > MAX_TT_RANK"));
                    }
                    let u_len = meta.rows.checked_mul(rank1).ok_or(FormulaError::InvalidDimensions(meta.rows, rank1))?;
                    let g_len = rank1.checked_mul(rank2).ok_or(FormulaError::InvalidDimensions(rank1, rank2))?;
                    let v_len = rank2.checked_mul(meta.cols).ok_or(FormulaError::InvalidDimensions(rank2, meta.cols))?;
                    let total_tt = u_len.checked_add(g_len).and_then(|x| x.checked_add(v_len))
                        .ok_or(FormulaError::CorruptResidual("bank TT size overflow"))?;
                    if total_tt > body.len().saturating_sub(pos) {
                        return Err(FormulaError::TruncatedPayload("bank TT cores"));
                    }
                    let mut u_core = Vec::with_capacity(u_len);
                    for _ in 0..u_len {
                        u_core.push(zigzag_decode_u32(read_varint_u32(body, &mut pos)?));
                    }
                    let mut g_core = Vec::with_capacity(g_len);
                    for _ in 0..g_len {
                        g_core.push(zigzag_decode_u32(read_varint_u32(body, &mut pos)?));
                    }
                    let mut v_core = Vec::with_capacity(v_len);
                    for _ in 0..v_len {
                        v_core.push(zigzag_decode_u32(read_varint_u32(body, &mut pos)?));
                    }
                    Some(TtFormula {
                        rows: meta.rows,
                        cols: meta.cols,
                        rank1,
                        rank2,
                        u_core,
                        g_core,
                        v_core,
                    })
                }
                _ => return Err(FormulaError::CorruptResidual("bank invalid has_tt tag")),
            };
            let has_res = ((mask_bits[bid >> 3] >> (bid & 7)) & 1) != 0;
            let residual = if has_res {
                let rlen = read_varint_u32(body, &mut pos)? as usize;
                if rlen > body.len().saturating_sub(pos) {
                    return Err(FormulaError::TruncatedPayload("bank slab residual"));
                }
                let mut rpos = 0usize;
                let r = CompressedResidual::from_wire_bytes(&body[pos..pos + rlen], &mut rpos)?;
                if rpos != rlen {
                    return Err(FormulaError::CorruptResidual("trailing bytes in bank residual"));
                }
                pos += rlen;
                r
            } else {
                CompressedResidual::encode(meta.rows, meta.cols, &[])?
            };
            let defect_mask = residual.indices.count as u64;
            let mut slab = FormulaSlab {
                block_id: bid as u32,
                rows: meta.rows,
                cols: meta.cols,
                wht,
                tt,
                residual,
                defect_mask,
                slab_checksum: 0,
            };
            slab.slab_checksum = slab.compute_checksum();
            slab.verify_integrity()?;
            slabs.push(slab);
        }
        if pos != body.len() {
            return Err(FormulaError::CorruptResidual("trailing bytes in bank wire"));
        }
        Ok(slabs)
    }
}

/// Unified Awake-to-Sleep Distiller (`sleep_distill_bank`):
/// Combines fast 2D WHT + integer Tensor-Train fitting, `RobustnessCert` L1-margin
/// residual pruning, recursive `LobeMetaFormula` packing, and 32-way tANS + Elias-Fano coding.
pub fn sleep_distill_bank(
    awake_blocks: &[Vec<i32>],
    rows: usize,
    cols: usize,
    max_wht_k: usize,
    max_tt_rank: usize,
    x_max_abs: u64,
    robustness_margin: u64,
) -> Result<DistilledFormulaBank, FormulaError> {
    if awake_blocks.is_empty() {
        return Err(FormulaError::LobeDecodeMismatch("no blocks to distill"));
    }
    let t0 = std::time::Instant::now();
    let mut raw_slabs = Vec::with_capacity(awake_blocks.len());
    for (bid, blk) in awake_blocks.iter().enumerate() {
        raw_slabs.push(FormulaSlab::fit_lossless(
            bid as u32,
            blk,
            rows,
            cols,
            max_wht_k,
            max_tt_rank,
        )?);
    }
    let fit_elapsed_us = t0.elapsed().as_micros() as u64;

    let mut total_before = 0usize;
    let mut total_after = 0usize;
    let mut distilled_slabs = Vec::with_capacity(raw_slabs.len());

    // Per-block RobustnessCert L1-margin pruning
    for slab in &raw_slabs {
        let entries = slab.residual.decode()?;
        total_before += entries.len();

        // Group by row and greedily prune smallest-magnitude residuals inside `robustness_margin`
        let mut by_row: Vec<Vec<SparseEntry>> = vec![Vec::new(); rows];
        for e in entries {
            by_row[e.row as usize].push(e);
        }
        let mut kept = Vec::new();
        let mut dropped = Vec::new();
        for r_entries in by_row.iter_mut() {
            r_entries.sort_by_key(|e| (e.val as i64).unsigned_abs());
            let mut row_l1 = 0u64;
            for &e in r_entries.iter() {
                let cand_l1 = row_l1.saturating_add((e.val as i64).unsigned_abs());
                if (cand_l1 as u128) * (x_max_abs as u128) <= (robustness_margin as u128) {
                    row_l1 = cand_l1;
                    dropped.push(e);
                } else {
                    kept.push(e);
                }
            }
        }
        total_after += kept.len();
        let pruned = apply_certified_sleep_pruning(
            slab,
            &kept,
            &dropped,
            x_max_abs,
            robustness_margin,
        )?;
        distilled_slabs.push(pruned);
    }

    let wht_list: Vec<WhtFormula> = distilled_slabs.iter().map(|s| s.wht.clone()).collect();
    let lobe = pack_lobe_meta(&wht_list)?;

    let ram_defect_masks: Vec<u64> = distilled_slabs.iter().map(|s| s.defect_mask).collect();
    let zero_ssd_bypass_blocks = ram_defect_masks.iter().filter(|&&m| m == 0).count();

    let total_weights = awake_blocks.len() * rows * cols;
    // 0.375 bits/weight = 3/8 bits/weight = 3/64 bytes/weight
    let raw_e8_bytes = (total_weights * 3 + 63) / 64;

    let mut bank_wire_bytes = Vec::new();
    bank_wire_bytes.extend_from_slice(&FORMULA_SLAB_MAGIC);
    bank_wire_bytes.extend_from_slice(&FORMULA_SLAB_VERSION.to_le_bytes());
    push_varint_u32(&mut bank_wire_bytes, lobe.wire_bytes.len() as u32);
    bank_wire_bytes.extend_from_slice(&lobe.wire_bytes);
    // 1-bit RAM-resident defect bypass bitset
    let mask_bytes_len = (distilled_slabs.len() + 7) / 8;
    let mut mask_bits = vec![0u8; mask_bytes_len];
    for (idx, &m) in ram_defect_masks.iter().enumerate() {
        if m != 0 {
            mask_bits[idx >> 3] |= 1u8 << (idx & 7);
        }
    }
    bank_wire_bytes.extend_from_slice(&mask_bits);
    for s in &distilled_slabs {
        if let Some(tt) = &s.tt {
            bank_wire_bytes.push(1);
            push_varint_u32(&mut bank_wire_bytes, tt.rank1 as u32);
            push_varint_u32(&mut bank_wire_bytes, tt.rank2 as u32);
            for &v in tt.u_core.iter().chain(&tt.g_core).chain(&tt.v_core) {
                push_varint_u32(&mut bank_wire_bytes, zigzag_encode_i32(v));
            }
        } else {
            bank_wire_bytes.push(0);
        }
        if s.defect_mask > 0 {
            let rbytes = s.residual.to_wire_bytes();
            push_varint_u32(&mut bank_wire_bytes, rbytes.len() as u32);
            bank_wire_bytes.extend_from_slice(&rbytes);
        }
    }
    let bank_checksum = fnv1a64(&bank_wire_bytes);
    bank_wire_bytes.extend_from_slice(&bank_checksum.to_le_bytes());

    let compressed_bank_bytes = bank_wire_bytes.len().max(1);
    let compression_ratio_x100 = (raw_e8_bytes as u64).saturating_mul(100) / (compressed_bank_bytes as u64);

    let report = SleepDistillReport {
        block_count: awake_blocks.len(),
        total_weights,
        raw_e8_bytes,
        compressed_bank_bytes,
        compression_ratio_x100,
        zero_ssd_bypass_blocks,
        total_residual_entries_before_prune: total_before,
        total_residual_entries_after_prune: total_after,
        wht_fit_us_per_block: fit_elapsed_us / (awake_blocks.len() as u64),
    };

    Ok(DistilledFormulaBank {
        lobe,
        slabs: distilled_slabs,
        ram_defect_masks,
        bank_wire_bytes,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_matches_direct_signed_basis() {
        // Dot products give a reference independent of the butterfly layout.
        for n in [1usize, 2, 4, 8, 16] {
            let len = n * n;
            for extreme in [false, true] {
                let weights: Vec<i32> = (0..len)
                    .map(|i| match (extreme, i % 3) {
                        (true, 0) => i32::MIN,
                        (true, 1) => i32::MAX,
                        _ => (i * 17 % 43) as i32 - 20,
                    })
                    .collect();
                let mut terms = Vec::new();
                for frequency in 0..len {
                    let sum: i128 = weights.iter().enumerate().map(|(i, &w)| {
                        let sign = if (frequency & i).count_ones() % 2 == 0 { 1 } else { -1 };
                        i128::from(w) * sign
                    }).sum();
                    let rounded = (sum.abs() + (len / 2) as i128) / len as i128 * sum.signum();
                    let coeff = rounded.clamp(i32::MIN as i128, i32::MAX as i128) as i32;
                    if coeff != 0 {
                        terms.push(WhtTerm { u: (frequency / n) as u32, v: (frequency % n) as u32, coeff });
                    }
                }
                terms.sort_by_key(|t| (std::cmp::Reverse(t.coeff.unsigned_abs()), t.u, t.v));
                terms.truncate(13);
                assert_eq!(fit_wht_topk(&weights, n, 13).unwrap().terms, terms);
            }
        }
        let invalid = 1 << (usize::BITS / 2);
        assert_eq!(
            fit_wht_topk(&[], invalid, 1),
            Err(FormulaError::InvalidDimensions(invalid, invalid))
        );
    }

    fn synthetic_wht_block(n: usize, seed: u64, sparse_exceptions: usize) -> Vec<i32> {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next = || -> u64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s >> 32
        };
        // 12 structured WHT basis terms (shared low-frequency spectral skeleton + per-block modulation)
        let base_coords: [(u32, u32); 12] = [
            (0, 0), (1, 1), (2, 2), (3, 1), (4, 4), (5, 2),
            (8, 8), (12, 4), (16, 16), (24, 8), (32, 32), (48, 16),
        ];
        let terms: Vec<WhtTerm> = base_coords
            .iter()
            .enumerate()
            .map(|(idx, &(u, v))| {
                let jitter = ((next() % 5) as i32) - 2;
                let base = if idx % 2 == 0 { 16 } else { -12 };
                WhtTerm {
                    u: u % (n as u32),
                    v: v % (n as u32),
                    coeff: base + jitter,
                }
            })
            .collect();
        let f = WhtFormula { rows: n, cols: n, terms };
        let mut mat = expand_wht(&f);
        for _ in 0..sparse_exceptions {
            let r = (next() as usize) % n;
            let c = (next() as usize) % n;
            let delta = ((next() % 3) as i32) + 1;
            mat[r * n + c] = mat[r * n + c].wrapping_add(delta);
        }
        mat
    }

    #[test]
    fn wht_dual_eval_matches_dense_bit_exact() {
        let n = 64;
        let mat = synthetic_wht_block(n, 42, 0);
        let fitted = fit_wht_topk(&mat, n, 16).unwrap();
        let x: Vec<i32> = (0..n).map(|i| ((i as i32 * 7) % 19) - 9).collect();
        let dual = eval_wht_dual(&fitted, &x).unwrap();
        let dense = matmul_dense_int(&mat, n, n, &x).unwrap();
        assert_eq!(dual, dense);
    }

    #[test]
    fn tt_factored_eval_matches_dense_bit_exact() {
        let rows = 64;
        let cols = 64;
        // Exact rank-3 integer block: sum_{k=0..3} u_k * g_k * v_k^T
        let mut mat = vec![0i32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                let v0 = ((i as i32 % 5) - 2) * 3 * ((j as i32 % 7) - 3);
                let v1 = ((i as i32 % 3) - 1) * (-2) * ((j as i32 % 4) - 2);
                let v2 = (if i % 2 == 0 { 1 } else { -1 }) * 4 * (if j % 3 == 0 { 2 } else { -1 });
                mat[i * cols + j] = v0 + v1 + v2;
            }
        }
        let tt = fit_tt_int(&mat, rows, cols, 4).unwrap();
        assert!(tt.rank1 >= 1 && tt.rank1 <= 4);
        let exp = expand_tt(&tt);
        let x: Vec<i32> = (0..cols).map(|j| ((j as i32 * 11) % 13) - 6).collect();
        let factored = eval_tt_factored(&tt, &x).unwrap();
        let dense_exp = matmul_dense_int(&exp, rows, cols, &x).unwrap();
        assert_eq!(factored, dense_exp);
        // Also verify lossless FormulaSlab with TT recovers original `mat` bit-for-bit!
        let slab = FormulaSlab::fit_lossless(7, &mat, rows, cols, 0, 4).unwrap();
        slab.verify_exact_on_input(&mat, &x).unwrap();
    }

    #[test]
    fn elias_fano_and_tans32_lossless_roundtrip() {
        let mut idxs = Vec::new();
        let mut vals = Vec::new();
        for k in 0..512u32 {
            idxs.push(k * 97 + (k % 13));
            vals.push(((k as i32 * 5) % 17) - 8);
        }
        let ef = elias_fano_encode(&idxs, 65536).unwrap();
        assert_eq!(elias_fano_decode(&ef).unwrap(), idxs);

        let tans = tans32_encode(&vals);
        assert_eq!(tans32_decode(&tans).unwrap(), vals);
    }

    #[test]
    fn formula_slab_lossless_xor_and_tamper_rejection() {
        let n = 64;
        let mat = synthetic_wht_block(n, 99, 25);
        let slab = FormulaSlab::fit_lossless(1, &mat, n, n, 16, 2).unwrap();
        let x: Vec<i32> = (0..n).map(|i| (i as i32) - 32).collect();

        // Exact additive dual-space matmul
        slab.verify_exact_on_input(&mat, &x).unwrap();
        // Exact bitwise-XOR reconstruction `W = P ^ R`
        let xor_res = slab.fit_xor_residual(&mat).unwrap();
        assert_eq!(slab.reconstruct_xor(&xor_res).unwrap(), mat);

        // Tamper 1 bit in compressed residual -> MUST fail integrity check!
        let mut bad = slab.clone();
        bad.residual.indices.low_data[0] ^= 1;
        assert!(matches!(
            bad.eval_dual(&x),
            Err(FormulaError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn lobe_meta_and_sleep_distill_compression_and_rejection() {
        let n = 128;
        let blocks: Vec<Vec<i32>> = (0..8)
            .map(|b| synthetic_wht_block(n, 100 + b as u64, 6))
            .collect();
        let bank = sleep_distill_bank(&blocks, n, n, 16, 0, 8, 64).unwrap();
        // Verify lobe meta-formula decode matches every block's WHT formula bit-for-bit
        let (meta_u, deltas_u) = unpack_lobe_wire(&bank.lobe.wire_bytes).unwrap();
        assert_eq!(meta_u, bank.lobe.meta);
        for (i, slab) in bank.slabs.iter().enumerate() {
            let dec = decode_lobe_meta(&meta_u, &deltas_u[i]).unwrap();
            assert_eq!(expand_wht(&dec), expand_wht(&slab.wht));
        }
        // Oversized sleep pruning MUST be rejected!
        let bad_drop = vec![SparseEntry { row: 0, col: 0, val: 25 }];
        let err = check_sleep_distill_cert(n, &bad_drop, 8, 64).unwrap_err();
        assert!(matches!(err, FormulaError::SleepPruningMarginExceeded { .. }));
        // Compression over raw 0.375 b/w E8 must be >> 10x!
        assert!(
            bank.report.compression_ratio_x100 >= 1000,
            "expected >= 10x over 0.375 b/w E8, got {:.2}x",
            bank.report.compression_ratio_x100 as f64 / 100.0
        );
        // Full bank wire format round-trip!
        let decoded_slabs = DistilledFormulaBank::from_bank_wire_bytes(&bank.bank_wire_bytes).unwrap();
        assert_eq!(decoded_slabs.len(), bank.slabs.len());
        let x: Vec<i32> = (0..n).map(|j| ((j as i32) % 7) - 3).collect();
        for (orig, dec) in bank.slabs.iter().zip(decoded_slabs.iter()) {
            assert_eq!(orig.eval_dual(&x).unwrap(), dec.eval_dual(&x).unwrap());
        }
    }

    #[test]
    fn phase28_round2_hardening_partition_wire_bounds_and_zero_k() {
        let n = 32;
        let mat = synthetic_wht_block(n, 777, 10);

        // 1. fit_wht_topk with max_k == 0 returns empty formula without panic
        let empty_wht = fit_wht_topk(&mat, n, 0).unwrap();
        assert!(empty_wht.terms.is_empty());

        // 2. apply_certified_sleep_pruning rejects bogus partition (kept=[], dropped=[] on non-empty residual)
        let slab = FormulaSlab::fit_lossless(1, &mat, n, n, 8, 0).unwrap();
        assert!(slab.defect_mask > 0);
        assert!(matches!(
            apply_certified_sleep_pruning(&slab, &[], &[], 8, 64),
            Err(FormulaError::CorruptResidual(_))
        ));

        // 3. verify_integrity rejects defect_mask != residual.count even with recomputed checksum
        let mut fake_bypass = slab.clone();
        fake_bypass.defect_mask = 0;
        fake_bypass.slab_checksum = fake_bypass.compute_checksum();
        assert!(matches!(
            fake_bypass.verify_integrity(),
            Err(FormulaError::CorruptResidual(_))
        ));

        // 4. Wire deserializers reject huge untrusted varints without OOM panic & reject trailing bytes
        let mut crafted = Vec::new();
        crafted.extend_from_slice(&FORMULA_SLAB_MAGIC);
        crafted.extend_from_slice(&FORMULA_SLAB_VERSION.to_le_bytes());
        push_varint_u32(&mut crafted, 0); // block_id
        push_varint_u32(&mut crafted, 64); // rows
        push_varint_u32(&mut crafted, 64); // cols
        push_varint_u64(&mut crafted, 0); // defect_mask
        push_varint_u32(&mut crafted, u32::MAX); // malicious huge wht_len
        assert!(matches!(
            FormulaSlab::from_wire_bytes(&crafted),
            Err(FormulaError::TruncatedPayload(_))
        ));

        let mut with_trailing = slab.to_wire_bytes();
        with_trailing.push(0x42);
        assert!(matches!(
            FormulaSlab::from_wire_bytes(&with_trailing),
            Err(FormulaError::CorruptResidual(_))
        ));

        // 5. unpack_lobe_wire rejects huge untrusted base_len without OOM panic
        let mut bad_lobe = Vec::new();
        push_varint_u32(&mut bad_lobe, 64);
        push_varint_u32(&mut bad_lobe, 64);
        push_varint_u32(&mut bad_lobe, u32::MAX);
        assert!(matches!(
            unpack_lobe_wire(&bad_lobe),
            Err(FormulaError::TruncatedPayload(_))
        ));

        // 6. Round 3 hardening: crafted count=u32::MAX with valid checksums is rejected BEFORE any allocation!
        let mut oom_res = CompressedResidual {
            rows: 16,
            cols: 16,
            indices: EliasFanoIndices {
                count: u32::MAX,
                universe: 256,
                low_bits: 0,
                low_data: Vec::new(),
                high_bits: Vec::new(),
            },
            values: InterleavedTans32 {
                count: u32::MAX,
                alphabet: vec![1],
                freqs: vec![256],
                lane_states: [TANS_STATE_LOWER; TANS_LANES],
                lane_offsets: vec![0u32; TANS_LANES + 1],
                lane_bytes: Vec::new(),
                escape_values: Vec::new(),
            },
            digest: 0,
        };
        oom_res.digest = oom_res.compute_digest();
        assert!(matches!(
            oom_res.decode(),
            Err(FormulaError::CorruptResidual(_))
        ));
        let oom_wire = oom_res.to_wire_bytes();
        let mut rpos = 0usize;
        assert!(matches!(
            CompressedResidual::from_wire_bytes(&oom_wire, &mut rpos),
            Err(FormulaError::CorruptResidual(_))
        ));

        // 7. Elias-Fano u32 left-shift wraparound attack (highs[0]=256, low_bits=24 -> 256u32 << 24 == 0)
        //    AND duplicate-index monotonicity attack MUST both be rejected!
        let mut wrap_high = vec![0u8; 33];
        wrap_high[32] = 0x01; // bit at pos 256 => highs[0] = 256
        let wrap_ef = EliasFanoIndices {
            count: 1,
            universe: 256,
            low_bits: 24,
            low_data: vec![0u8; 3],
            high_bits: wrap_high,
        };
        assert!(matches!(
            elias_fano_decode(&wrap_ef),
            Err(FormulaError::CorruptResidual(_))
        ));
        let dup_ef = EliasFanoIndices {
            count: 2,
            universe: 256,
            low_bits: 0,
            low_data: Vec::new(),
            high_bits: vec![0b0000_0011], // two adjacent 1-bits => highs=[0, 0] => duplicate idx 0
        };
        assert!(matches!(
            elias_fano_decode(&dup_ef),
            Err(FormulaError::CorruptResidual(_))
        ));

        // 8. Non-canonical overflowing varint final byte and OOB WHT term rejected
        let mut vpos = 0usize;
        assert!(matches!(
            read_varint_u32(&[0x80, 0x80, 0x80, 0x80, 0x10], &mut vpos),
            Err(FormulaError::CorruptResidual(_))
        ));
        let mut oob_wht_slab = slab.clone();
        oob_wht_slab.wht.terms.push(WhtTerm { u: 999, v: 0, coeff: 1 });
        oob_wht_slab.slab_checksum = oob_wht_slab.compute_checksum();
        assert!(matches!(
            oob_wht_slab.verify_integrity(),
            Err(FormulaError::CorruptResidual(_))
        ));
    }
}
