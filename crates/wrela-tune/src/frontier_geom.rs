//! Phase 10 Untrusted Offline Solvers for Proof-Carrying Geometry:
//!
//! 1. **Exact Rational Farkas Lemma LP Synthesizer** (two-phase exact rational simplex)
//!    for tropical `min`-plus / `max`-plus redundancy pruning in SDF CSG trees and
//!    piecewise-linear ReLU layers, emitting exact integer `(weights, denom)` certificates
//!    validated by Lean `WrelaSpec.checkFarkasMinCert` / `checkFarkasMaxCert`.
//! 2. **Exact Rational `L D L^T` Positivstellensatz SOS Synthesizer** clearing denominators
//!    to integer `(scale, sos_diag, sos_cols)` certificates for curved SDF empty-space
//!    skipping, validated by Lean `WrelaSpec.checkSosCellCert`.
//! 3. **Affine Arithmetic & Directional Lipschitz Analyzer** mirroring Lean `AffineForm`
//!    and `lipschitz_segment_no_tunneling` / `morton_block_skip_sound`.
//! 4. **Ultrametric 3D Morton BVH Builder & SIMD128 `i8x16.swizzle` Spread-LUT Packer**
//!    emitting sorted Morton keys + 128-byte `bake_lut4` ROMs for Wasmtime SIMD128.
//!
//! 100% syntax-blind and semantics-blind on `.Wrela` source: operates strictly on
//! integer/rational linear-algebra and 3D coordinate data structures.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// Exact reduced rational number over `i128` (`den > 0`, `gcd(|num|, den) = 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rat {
    pub num: i128,
    pub den: i128,
}

impl Ord for Rat {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.num * other.den).cmp(&(other.num * self.den))
    }
}

impl PartialOrd for Rat {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm_u128(a: u128, b: u128) -> u128 {
    if a == 0 || b == 0 {
        0
    } else {
        (a / gcd_u128(a, b)) * b
    }
}

impl Rat {
    pub fn zero() -> Self {
        Self { num: 0, den: 1 }
    }

    pub fn one() -> Self {
        Self { num: 1, den: 1 }
    }

    pub fn from_int(n: i128) -> Self {
        Self { num: n, den: 1 }
    }

    pub fn new(mut num: i128, mut den: i128) -> Self {
        assert!(den != 0, "Rat denominator must be non-zero");
        if den < 0 {
            num = -num;
            den = -den;
        }
        if num == 0 {
            return Self::zero();
        }
        let g = gcd_u128(num.unsigned_abs(), den.unsigned_abs()) as i128;
        Self {
            num: num / g,
            den: den / g,
        }
    }

    pub fn is_zero(self) -> bool {
        self.num == 0
    }

    pub fn is_pos(self) -> bool {
        self.num > 0
    }

    pub fn is_neg(self) -> bool {
        self.num < 0
    }
}

impl Add for Rat {
    type Output = Rat;
    fn add(self, rhs: Rat) -> Rat {
        Rat::new(self.num * rhs.den + rhs.num * self.den, self.den * rhs.den)
    }
}

impl Sub for Rat {
    type Output = Rat;
    fn sub(self, rhs: Rat) -> Rat {
        Rat::new(self.num * rhs.den - rhs.num * self.den, self.den * rhs.den)
    }
}

impl Mul for Rat {
    type Output = Rat;
    fn mul(self, rhs: Rat) -> Rat {
        Rat::new(self.num * rhs.num, self.den * rhs.den)
    }
}

impl Div for Rat {
    type Output = Rat;
    fn div(self, rhs: Rat) -> Rat {
        assert!(!rhs.is_zero(), "Rat division by zero");
        Rat::new(self.num * rhs.den, self.den * rhs.num)
    }
}

impl Neg for Rat {
    type Output = Rat;
    fn neg(self) -> Rat {
        Rat {
            num: -self.num,
            den: self.den,
        }
    }
}

// ============================================================================
// 1. Tropical Geometry & Exact Integer Farkas Lemma Dual Synthesizer
// ============================================================================

/// Affine form `a · x + c` in dimension `a.len()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffTerm {
    pub coeffs: Vec<i64>,
    pub bias: i64,
}

impl AffTerm {
    pub fn new(coeffs: Vec<i64>, bias: i64) -> Self {
        Self { coeffs, bias }
    }

    pub fn eval(&self, x: &[i64]) -> i64 {
        assert_eq!(self.coeffs.len(), x.len());
        self.coeffs
            .iter()
            .zip(x.iter())
            .map(|(&a, &xi)| a * xi)
            .sum::<i64>()
            + self.bias
    }
}

/// Exact integer Farkas dual certificate matching `WrelaSpec.FarkasCert`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FarkasCert {
    pub weights: Vec<i64>,
    pub denom: i64,
    pub kept: Vec<AffTerm>,
    pub pruned: AffTerm,
}

impl FarkasCert {
    /// Mirror of `WrelaSpec.checkFarkasMinCert`.
    pub fn check_min(&self, dim: usize) -> bool {
        if self.denom <= 0 || self.kept.is_empty() || self.weights.len() != self.kept.len() {
            return false;
        }
        if self.weights.iter().any(|&w| w < 0) {
            return false;
        }
        let wsum: i128 = self.weights.iter().map(|&w| w as i128).sum();
        if wsum != self.denom as i128 {
            return false;
        }
        if self.pruned.coeffs.len() != dim || self.kept.iter().any(|t| t.coeffs.len() != dim) {
            return false;
        }
        for j in 0..dim {
            let lhs: i128 = self
                .weights
                .iter()
                .zip(self.kept.iter())
                .map(|(&w, t)| (w as i128) * (t.coeffs[j] as i128))
                .sum();
            let rhs = (self.denom as i128) * (self.pruned.coeffs[j] as i128);
            if lhs != rhs {
                return false;
            }
        }
        let bias_lhs: i128 = self
            .weights
            .iter()
            .zip(self.kept.iter())
            .map(|(&w, t)| (w as i128) * (t.bias as i128))
            .sum();
        let bias_rhs = (self.denom as i128) * (self.pruned.bias as i128);
        bias_lhs <= bias_rhs
    }

    /// Mirror of `WrelaSpec.checkFarkasMaxCert`.
    pub fn check_max(&self, dim: usize) -> bool {
        if self.denom <= 0 || self.kept.is_empty() || self.weights.len() != self.kept.len() {
            return false;
        }
        if self.weights.iter().any(|&w| w < 0) {
            return false;
        }
        let wsum: i128 = self.weights.iter().map(|&w| w as i128).sum();
        if wsum != self.denom as i128 {
            return false;
        }
        if self.pruned.coeffs.len() != dim || self.kept.iter().any(|t| t.coeffs.len() != dim) {
            return false;
        }
        for j in 0..dim {
            let lhs: i128 = self
                .weights
                .iter()
                .zip(self.kept.iter())
                .map(|(&w, t)| (w as i128) * (t.coeffs[j] as i128))
                .sum();
            let rhs = (self.denom as i128) * (self.pruned.coeffs[j] as i128);
            if lhs != rhs {
                return false;
            }
        }
        let bias_lhs: i128 = self
            .weights
            .iter()
            .zip(self.kept.iter())
            .map(|(&w, t)| (w as i128) * (t.bias as i128))
            .sum();
        let bias_rhs = (self.denom as i128) * (self.pruned.bias as i128);
        bias_lhs >= bias_rhs
    }
}

/// Exact rational two-phase simplex solver for:
/// `min c^T λ` subject to `A λ = b`, `λ ≥ 0` (using Bland's anti-cycling rule).
fn solve_lp_min_exact(a: &[Vec<Rat>], b: &[Rat], c: &[Rat]) -> Option<Vec<Rat>> {
    let m = a.len();
    let n = c.len();
    if m == 0 || n == 0 || b.len() != m {
        return None;
    }
    // Flip any row with negative RHS so artificial variables start feasible.
    let mut rows: Vec<Vec<Rat>> = Vec::with_capacity(m);
    let mut rhs: Vec<Rat> = Vec::with_capacity(m);
    for i in 0..m {
        if b[i].is_neg() {
            rows.push(a[i].iter().map(|&v| -v).collect());
            rhs.push(-b[i]);
        } else {
            rows.push(a[i].clone());
            rhs.push(b[i]);
        }
    }

    // Phase I: minimize sum of artificial variables `art[0..m]`.
    let total_vars = n + m;
    let mut tab = vec![vec![Rat::zero(); total_vars + 1]; m + 1];
    let mut basis = vec![0usize; m];
    for i in 0..m {
        for j in 0..n {
            tab[i][j] = rows[i][j];
        }
        tab[i][n + i] = Rat::one();
        tab[i][total_vars] = rhs[i];
        basis[i] = n + i;
    }
    // Objective row: minimize ∑ art_i -> reduced costs = 0 for art_i, -∑ row_i for original vars.
    for i in 0..m {
        for j in 0..=total_vars {
            tab[m][j] = tab[m][j] - tab[i][j];
        }
    }
    for j in 0..m {
        tab[m][n + j] = Rat::zero();
    }

    let pivot = |tab: &mut [Vec<Rat>], basis: &mut [usize], r: usize, col: usize| {
        let piv = tab[r][col];
        let cols = tab[r].len();
        for j in 0..cols {
            tab[r][j] = tab[r][j] / piv;
        }
        for i in 0..tab.len() {
            if i == r || tab[i][col].is_zero() {
                continue;
            }
            let f = tab[i][col];
            for j in 0..cols {
                tab[i][j] = tab[i][j] - f * tab[r][j];
            }
        }
        basis[r] = col;
    };

    let run_simplex = |tab: &mut [Vec<Rat>], basis: &mut [usize], num_vars: usize| -> bool {
        let m_rows = basis.len();
        let rhs_col = tab[0].len() - 1;
        for _ in 0..512 {
            // Bland's rule: first column with strictly negative reduced cost.
            let enter = (0..num_vars).find(|&j| tab[m_rows][j].is_neg());
            let Some(col) = enter else {
                return true;
            };
            let mut leave: Option<(usize, Rat)> = None;
            for i in 0..m_rows {
                if tab[i][col].is_pos() {
                    let ratio = tab[i][rhs_col] / tab[i][col];
                    match leave {
                        None => leave = Some((i, ratio)),
                        Some((best_i, best_r)) => {
                            if ratio < best_r || (ratio == best_r && basis[i] < basis[best_i]) {
                                leave = Some((i, ratio));
                            }
                        }
                    }
                }
            }
            let Some((r, _)) = leave else {
                return false; // unbounded
            };
            pivot(tab, basis, r, col);
        }
        false
    };

    if !run_simplex(&mut tab, &mut basis, total_vars) {
        return None;
    }
    // Check Phase I feasibility: optimal sum of artificial variables must be 0.
    if tab[m][total_vars].is_neg() || tab[m][total_vars].is_pos() {
        // Notice objective stored `-cost`, so non-zero means infeasible.
        return None;
    }

    // Drive any remaining zero-valued artificial variables out of the basis if possible.
    let mut keep_rows: Vec<usize> = Vec::new();
    for i in 0..m {
        if basis[i] >= n {
            if let Some(col) = (0..n).find(|&j| !tab[i][j].is_zero()) {
                pivot(&mut tab, &mut basis, i, col);
                keep_rows.push(i);
            }
            // Otherwise row is redundant (0 = 0), drop it cleanly.
        } else {
            keep_rows.push(i);
        }
    }

    // Phase II: optimize `min c^T λ` on the `keep_rows` tableau with `n` variables.
    let m2 = keep_rows.len();
    let mut tab2 = vec![vec![Rat::zero(); n + 1]; m2 + 1];
    let mut basis2 = vec![0usize; m2];
    for (idx, &orig_i) in keep_rows.iter().enumerate() {
        for j in 0..n {
            tab2[idx][j] = tab[orig_i][j];
        }
        tab2[idx][n] = tab[orig_i][total_vars];
        basis2[idx] = basis[orig_i];
    }
    for j in 0..n {
        tab2[m2][j] = c[j];
    }
    // Eliminate basic variables from Phase II objective row.
    for i in 0..m2 {
        let cb = c[basis2[i]];
        if !cb.is_zero() {
            for j in 0..=n {
                tab2[m2][j] = tab2[m2][j] - cb * tab2[i][j];
            }
        }
    }
    if !run_simplex(&mut tab2, &mut basis2, n) {
        return None;
    }
    let mut sol = vec![Rat::zero(); n];
    for i in 0..m2 {
        sol[basis2[i]] = tab2[i][n];
    }
    Some(sol)
}

fn rats_to_integer_weights(sol: &[Rat]) -> Option<(Vec<i64>, i64)> {
    let mut denom: u128 = 1;
    for r in sol {
        if r.is_neg() {
            return None;
        }
        denom = lcm_u128(denom, r.den as u128);
    }
    let mut weights = Vec::with_capacity(sol.len());
    for r in sol {
        let scaled = r.num * (denom as i128 / r.den);
        weights.push(i64::try_from(scaled).ok()?);
    }
    let d_i64 = i64::try_from(denom).ok()?;
    Some((weights, d_i64))
}

/// Synthesize an exact integer Farkas `min`-plus redundancy certificate proving
/// `pruned` is dominated from below by `kept` (`pruned(x) ≥ min_i kept_i(x)`).
pub fn synthesize_farkas_min_cert(kept: &[AffTerm], pruned: &AffTerm) -> Option<FarkasCert> {
    let dim = pruned.coeffs.len();
    if kept.is_empty() || kept.iter().any(|t| t.coeffs.len() != dim) {
        return None;
    }
    let k = kept.len();
    let mut a = vec![vec![Rat::zero(); k]; dim + 1];
    let mut b = vec![Rat::zero(); dim + 1];
    for j in 0..dim {
        for i in 0..k {
            a[j][i] = Rat::from_int(kept[i].coeffs[j] as i128);
        }
        b[j] = Rat::from_int(pruned.coeffs[j] as i128);
    }
    for i in 0..k {
        a[dim][i] = Rat::one();
    }
    b[dim] = Rat::one();
    // For min-plus pruning we want `min ∑ λ_i c_i ≤ d`.
    let c: Vec<Rat> = kept.iter().map(|t| Rat::from_int(t.bias as i128)).collect();
    let sol = solve_lp_min_exact(&a, &b, &c)?;
    let (weights, denom) = rats_to_integer_weights(&sol)?;
    let cert = FarkasCert {
        weights,
        denom,
        kept: kept.to_vec(),
        pruned: pruned.clone(),
    };
    if cert.check_min(dim) {
        Some(cert)
    } else {
        None
    }
}

/// Synthesize an exact integer Farkas `max`-plus redundancy certificate proving
/// `pruned` is dominated from above by `kept` (`pruned(x) ≤ max_i kept_i(x)`).
pub fn synthesize_farkas_max_cert(kept: &[AffTerm], pruned: &AffTerm) -> Option<FarkasCert> {
    let dim = pruned.coeffs.len();
    if kept.is_empty() || kept.iter().any(|t| t.coeffs.len() != dim) {
        return None;
    }
    let k = kept.len();
    let mut a = vec![vec![Rat::zero(); k]; dim + 1];
    let mut b = vec![Rat::zero(); dim + 1];
    for j in 0..dim {
        for i in 0..k {
            a[j][i] = Rat::from_int(kept[i].coeffs[j] as i128);
        }
        b[j] = Rat::from_int(pruned.coeffs[j] as i128);
    }
    for i in 0..k {
        a[dim][i] = Rat::one();
    }
    b[dim] = Rat::one();
    // For max-plus pruning we want `max ∑ λ_i c_i ≥ d`, i.e., `min ∑ λ_i (-c_i)`.
    let c: Vec<Rat> = kept.iter().map(|t| Rat::from_int(-(t.bias as i128))).collect();
    let sol = solve_lp_min_exact(&a, &b, &c)?;
    let (weights, denom) = rats_to_integer_weights(&sol)?;
    let cert = FarkasCert {
        weights,
        denom,
        kept: kept.to_vec(),
        pruned: pruned.clone(),
    };
    if cert.check_max(dim) {
        Some(cert)
    } else {
        None
    }
}

/// Greedily prune all Farkas-redundant planes from a tropical `max`-plus CSG expression,
/// returning `(kept_planes, certificates)`.
pub fn prune_tropical_max_terms(terms: &[AffTerm]) -> (Vec<AffTerm>, Vec<FarkasCert>) {
    let mut kept = terms.to_vec();
    let mut certs = Vec::new();
    let mut idx = 0usize;
    while idx < kept.len() {
        if kept.len() <= 1 {
            break;
        }
        let cand = kept[idx].clone();
        let others: Vec<AffTerm> = kept
            .iter()
            .enumerate()
            .filter_map(|(i, t)| if i == idx { None } else { Some(t.clone()) })
            .collect();
        if let Some(cert) = synthesize_farkas_max_cert(&others, &cand) {
            kept.remove(idx);
            certs.push(cert);
        } else {
            idx += 1;
        }
    }
    (kept, certs)
}

// ============================================================================
// 2. Exact Rational `L D L^T` Positivstellensatz SOS Certificate Synthesizer
// ============================================================================

/// Exact integer Positivstellensatz curved-SDF SOS certificate matching `WrelaSpec.SosCellCert`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SosCellCert {
    pub dim: usize,
    pub scale: i64,
    pub lower_bound: i64,
    pub sdf_q: Vec<Vec<i64>>,
    pub sos_diag: Vec<i64>,
    pub sos_cols: Vec<Vec<i64>>,
    pub cell_mults: Vec<i64>,
    pub cell_gs: Vec<Vec<Vec<i64>>>,
}

impl SosCellCert {
    /// Mirror of `WrelaSpec.checkSosCellCert`.
    pub fn check(&self) -> bool {
        let n = self.dim;
        if n == 0 || self.scale <= 0 {
            return false;
        }
        if self.sdf_q.len() != n || self.sdf_q.iter().any(|r| r.len() != n) {
            return false;
        }
        if self.sos_diag.len() != self.sos_cols.len()
            || self.sos_diag.iter().any(|&d| d < 0)
            || self.sos_cols.iter().any(|c| c.len() != n)
        {
            return false;
        }
        if self.cell_mults.len() != self.cell_gs.len()
            || self.cell_mults.iter().any(|&m| m < 0)
            || self
                .cell_gs
                .iter()
                .any(|g| g.len() != n || g.iter().any(|r| r.len() != n))
        {
            return false;
        }
        for i in 0..n {
            for j in 0..n {
                let lhs = (self.scale as i128) * (self.sdf_q[i][j] as i128);
                let mut rhs: i128 = if i == 0 && j == 0 {
                    self.lower_bound as i128
                } else {
                    0
                };
                for (&dk, col) in self.sos_diag.iter().zip(self.sos_cols.iter()) {
                    rhs += (dk as i128) * (col[i] as i128) * (col[j] as i128);
                }
                for (&mk, g) in self.cell_mults.iter().zip(self.cell_gs.iter()) {
                    rhs += (mk as i128) * (g[i][j] as i128);
                }
                if lhs != rhs {
                    return false;
                }
            }
        }
        true
    }
}

/// Exact rational `L D L^T` decomposition of a symmetric matrix `M` (`n × n`) using
/// diagonal pivoting to handle positive semi-definite rank-deficient matrices.
/// Returns `Some((diag_rats, cols_rats))` with `M = ∑_r diag[r] · col_r col_r^T` and `diag[r] > 0`,
/// or `None` if `M` is NOT positive semi-definite!
pub fn factor_psd_ldlt_rational(mat: &[Vec<Rat>]) -> Option<(Vec<Rat>, Vec<Vec<Rat>>)> {
    let n = mat.len();
    if n == 0 || mat.iter().any(|r| r.len() != n) {
        return None;
    }
    for i in 0..n {
        for j in 0..n {
            if mat[i][j] != mat[j][i] {
                return None;
            }
        }
    }
    let mut rem = mat.to_vec();
    let mut diags = Vec::new();
    let mut cols = Vec::new();

    for _ in 0..n {
        // Find a strictly positive diagonal pivot.
        let mut piv: Option<usize> = None;
        for i in 0..n {
            if rem[i][i].is_neg() {
                return None; // Not PSD!
            }
            if rem[i][i].is_pos() {
                piv = Some(i);
                break;
            }
        }
        let Some(p) = piv else {
            // All diagonal entries are 0: PSD requires all off-diagonal entries to also be 0.
            for row in &rem {
                if row.iter().any(|v| !v.is_zero()) {
                    return None;
                }
            }
            break;
        };
        let d_p = rem[p][p];
        let mut v = vec![Rat::zero(); n];
        for i in 0..n {
            v[i] = rem[i][p] / d_p;
        }
        // Rank-1 Schur complement update: rem := rem - d_p * v v^T.
        for i in 0..n {
            for j in 0..n {
                rem[i][j] = rem[i][j] - d_p * v[i] * v[j];
            }
        }
        diags.push(d_p);
        cols.push(v);
    }
    Some((diags, cols))
}

/// Synthesize an exact integer Positivstellensatz `SosCellCert` proving
/// `scale * z^T sdf_q z ≥ lower_bound` for all `z` with `z[0] = 1` and `z^T G_r z ≥ 0`,
/// given non-negative rational/integer multipliers `cell_mults`.
pub fn synthesize_sos_cell_cert(
    sdf_q: &[Vec<i64>],
    lower_bound_num: i64,
    cell_mults: &[i64],
    cell_gs: &[Vec<Vec<i64>>],
) -> Option<SosCellCert> {
    let n = sdf_q.len();
    if n == 0 || cell_mults.len() != cell_gs.len() || cell_mults.iter().any(|&m| m < 0) {
        return None;
    }
    let mut residual = vec![vec![Rat::zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut val = Rat::from_int(sdf_q[i][j] as i128);
            if i == 0 && j == 0 {
                val = val - Rat::from_int(lower_bound_num as i128);
            }
            for (&mk, g) in cell_mults.iter().zip(cell_gs.iter()) {
                val = val - Rat::from_int((mk as i128) * (g[i][j] as i128));
            }
            residual[i][j] = val;
        }
    }
    let (diags_r, cols_r) = factor_psd_ldlt_rational(&residual)?;
    // Clear denominators on each column: `col_int = c_den * col_r`, so `d_eff = d_r / c_den^2`.
    let mut int_cols: Vec<Vec<i64>> = Vec::with_capacity(cols_r.len());
    let mut eff_diags: Vec<Rat> = Vec::with_capacity(diags_r.len());
    for (dr, col) in diags_r.iter().zip(cols_r.iter()) {
        let mut c_den: u128 = 1;
        for entry in col {
            c_den = lcm_u128(c_den, entry.den as u128);
        }
        let mut ic = Vec::with_capacity(n);
        for entry in col {
            let v = entry.num * (c_den as i128 / entry.den);
            ic.push(i64::try_from(v).ok()?);
        }
        int_cols.push(ic);
        eff_diags.push(*dr / Rat::from_int((c_den as i128) * (c_den as i128)));
    }
    // Global integer scale = LCM of effective diagonal denominators.
    let mut scale_u: u128 = 1;
    for ed in &eff_diags {
        scale_u = lcm_u128(scale_u, ed.den as u128);
    }
    let scale = i64::try_from(scale_u).ok()?;
    let sos_diag: Option<Vec<i64>> = eff_diags
        .iter()
        .map(|ed| i64::try_from(ed.num * (scale_u as i128 / ed.den)).ok())
        .collect();
    let sos_diag = sos_diag?;
    let scaled_mults: Option<Vec<i64>> = cell_mults
        .iter()
        .map(|&m| m.checked_mul(scale))
        .collect();
    let cert = SosCellCert {
        dim: n,
        scale,
        lower_bound: lower_bound_num.checked_mul(scale)?,
        sdf_q: sdf_q.to_vec(),
        sos_diag,
        sos_cols: int_cols,
        cell_mults: scaled_mults?,
        cell_gs: cell_gs.to_vec(),
    };
    if cert.check() {
        Some(cert)
    } else {
        None
    }
}

// ============================================================================
// 3. Affine Arithmetic & Directional Lipschitz Helpers
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineForm {
    pub center: i64,
    pub coeffs: Vec<i64>,
    pub err: i64,
}

impl AffineForm {
    pub fn radius(&self) -> i64 {
        self.coeffs.iter().map(|c| c.abs()).sum::<i64>() + self.err
    }

    pub fn add(&self, other: &Self) -> Self {
        assert_eq!(self.coeffs.len(), other.coeffs.len());
        Self {
            center: self.center + other.center,
            coeffs: self
                .coeffs
                .iter()
                .zip(other.coeffs.iter())
                .map(|(a, b)| a + b)
                .collect(),
            err: self.err + other.err,
        }
    }

    pub fn sub(&self, other: &Self) -> Self {
        assert_eq!(self.coeffs.len(), other.coeffs.len());
        Self {
            center: self.center - other.center,
            coeffs: self
                .coeffs
                .iter()
                .zip(other.coeffs.iter())
                .map(|(a, b)| a - b)
                .collect(),
            err: self.err + other.err,
        }
    }

    pub fn interval(&self) -> (i64, i64) {
        let r = self.radius();
        (self.center - r, self.center + r)
    }
}

// ============================================================================
// 4. Ultrametric 3D Morton Code, Sorted Pointerless BVH & SIMD128 LUT Packer
// ============================================================================

/// Exact 3D Morton (Z-order) interleaving of `bits` bits per axis matching `WrelaSpec.morton3D`.
pub fn morton3d_encode(x: u32, y: u32, z: u32, bits: u32) -> u32 {
    let mut m = 0u32;
    for k in 0..bits {
        let bx = (x >> k) & 1;
        let by = (y >> k) & 1;
        let bz = (z >> k) & 1;
        m |= (bx | (by << 1) | (bz << 2)) << (3 * k);
    }
    m
}

pub fn morton3d_decode(m: u32, bits: u32) -> (u32, u32, u32) {
    let (mut x, mut y, mut z) = (0u32, 0u32, 0u32);
    for k in 0..bits {
        x |= ((m >> (3 * k)) & 1) << k;
        y |= ((m >> (3 * k + 1)) & 1) << k;
        z |= ((m >> (3 * k + 2)) & 1) << k;
    }
    (x, y, z)
}

/// Exact non-Archimedean ultrametric distance `msbPos(m1 ^ m2) = 32 - clz(m1 ^ m2)`.
pub fn morton_dist(m1: u32, m2: u32) -> u32 {
    let x = m1 ^ m2;
    if x == 0 {
        0
    } else {
        32 - x.leading_zeros()
    }
}

/// Exact octree LCA level `ceil(morton_dist(m1, m2) / 3)` (0 = identical leaf).
pub fn morton_lca_level(m1: u32, m2: u32) -> u32 {
    let d = morton_dist(m1, m2);
    (d + 2) / 3
}

/// 4-bit axis coordinate spread to 12-bit Morton positions `0, 3, 6, 9`.
pub fn morton_spread4(v: u8) -> u16 {
    morton3d_encode((v & 15) as u32, 0, 0, 4) as u16
}

/// Canonical 16-point 3D scene sorted by 12-bit Morton code for `phase10_geometry_bench.Wrela`.
/// Layout of the 128-byte baked ROM (`table[0..128]`):
/// - `table[0..64]`: 16 sorted `u32` entries `(morton12 | (cell_lo_bound << 16))`
/// - `table[64..80]`: 16-byte `v128` LUT of `morton_spread4(i) & 0xff` (X low byte)
/// - `table[80..96]`: 16-byte `v128` LUT of `(morton_spread4(i) >> 8) & 0xff` (X high byte)
/// - `table[96..112]`: 16-byte `v128` LUT of `(morton_spread4(i) << 1) & 0xff` (Y low byte)
/// - `table[112..128]`: 16-byte `v128` LUT of `((morton_spread4(i) << 1) >> 8) & 0xff` (Y high byte)
pub fn build_phase10_rom_bytes() -> [u8; 128] {
    let pts: [(u32, u32, u32); 16] = [
        (0, 0, 0),
        (1, 0, 1),
        (2, 1, 0),
        (3, 2, 1),
        (4, 5, 6),
        (5, 4, 7),
        (6, 5, 6),
        (7, 7, 7),
        (8, 2, 3),
        (9, 6, 2),
        (10, 3, 9),
        (11, 8, 4),
        (12, 11, 5),
        (13, 9, 12),
        (14, 13, 10),
        (15, 14, 15),
    ];
    let mut keys: Vec<(u32, u32)> = pts
        .iter()
        .map(|&(x, y, z)| {
            let m = morton3d_encode(x, y, z, 4);
            // Distance lower bound to origin sphere R=4 (clamped >= 0):
            let r2 = x * x + y * y + z * z;
            let lb = r2.saturating_sub(16);
            (m, lb)
        })
        .collect();
    keys.sort_by_key(|&(m, _)| m);

    let mut rom = [0u8; 128];
    for (idx, &(m, lb)) in keys.iter().enumerate() {
        let word: u32 = (m & 0xffff) | ((lb & 0xffff) << 16);
        rom[idx * 4..idx * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    for i in 0..16u8 {
        let sx = morton_spread4(i);
        let sy = sx << 1;
        rom[64 + i as usize] = (sx & 0xff) as u8;
        rom[80 + i as usize] = ((sx >> 8) & 0xff) as u8;
        rom[96 + i as usize] = (sy & 0xff) as u8;
        rom[112 + i as usize] = ((sy >> 8) & 0xff) as u8;
    }
    rom
}

/// Convert the 128-byte Phase 10 ROM into 256 4-bit nibbles for `@init @bake_lut4`.
pub fn pack_phase10_rom_nibbles() -> Vec<u8> {
    let rom = build_phase10_rom_bytes();
    let mut nibs = Vec::with_capacity(256);
    for &b in &rom {
        nibs.push(b & 0x0f);
        nibs.push((b >> 4) & 0x0f);
    }
    nibs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn farkas_lp_synthesizer_prunes_redundant_3d_csg_planes_and_rejects_mutants() {
        let kept = vec![
            AffTerm::new(vec![2, 0, 0], -16),
            AffTerm::new(vec![-2, 0, 0], -16),
            AffTerm::new(vec![0, 2, 0], -16),
            AffTerm::new(vec![0, -2, 0], -16),
            AffTerm::new(vec![0, 0, 2], -16),
            AffTerm::new(vec![0, 0, -2], -16),
        ];
        let redundant = vec![
            AffTerm::new(vec![1, 1, 0], -18),
            AffTerm::new(vec![0, -1, 1], -20),
            AffTerm::new(vec![-1, 0, -1], -17),
        ];
        let mut all = kept.clone();
        all.extend(redundant.clone());

        let (pruned_kept, certs) = prune_tropical_max_terms(&all);
        assert_eq!(
            pruned_kept.len(),
            6,
            "all 3 chamfer planes must be pruned; kept={pruned_kept:?}"
        );
        assert_eq!(certs.len(), 3);
        for cert in &certs {
            assert!(cert.check_max(3));
        }

        // Verify exact equivalence over a 3D grid `[-12..12]^3`.
        for x in (-12..=12).step_by(3) {
            for y in (-12..=12).step_by(3) {
                for z in (-12..=12).step_by(3) {
                    let pt = [x, y, z];
                    let full_max = all.iter().map(|t| t.eval(&pt)).max().unwrap();
                    let pruned_max = pruned_kept.iter().map(|t| t.eval(&pt)).max().unwrap();
                    assert_eq!(full_max, pruned_max);
                }
            }
        }

        // Min-plus certificate + negative mutant rejection.
        let min_kept = vec![AffTerm::new(vec![2, 0], 2), AffTerm::new(vec![0, 2], 4)];
        let min_cert = synthesize_farkas_min_cert(&min_kept, &AffTerm::new(vec![1, 1], 4))
            .expect("valid min-plus cert");
        assert!(min_cert.check_min(2));
        assert!(
            synthesize_farkas_min_cert(&min_kept, &AffTerm::new(vec![1, 1], 2)).is_none(),
            "non-dominated plane must NOT produce a min-plus cert"
        );
        let mut bad = min_cert.clone();
        bad.weights[0] = -1;
        assert!(!bad.check_min(2), "negative Farkas weight must fail check");
    }

    #[test]
    fn sos_ldlt_synthesizer_certifies_3d_curved_sphere_and_rejects_non_psd() {
        let sdf_q = vec![
            vec![-16, 0, 0, 0],
            vec![0, 1, 0, 0],
            vec![0, 0, 1, 0],
            vec![0, 0, 0, 1],
        ];
        // Cell constraint `2x - 10 ≥ 0` (i.e. `x ≥ 5`).
        let g_x = vec![
            vec![-10, 1, 0, 0],
            vec![1, 0, 0, 0],
            vec![0, 0, 0, 0],
            vec![0, 0, 0, 0],
        ];
        let cert = synthesize_sos_cell_cert(&sdf_q, 9, &[5], &[g_x.clone()])
            .expect("exact 3D sphere SOS cert");
        assert!(cert.check());
        assert_eq!(cert.scale, 1);
        assert_eq!(cert.lower_bound, 9);

        // Claiming an impossible lower bound of 10 on `x ≥ 5` must fail PSD factorization!
        assert!(
            synthesize_sos_cell_cert(&sdf_q, 10, &[5], &[g_x]).is_none(),
            "overclaimed lower bound 10 must fail PSD check"
        );
        let mut bad = cert.clone();
        bad.sos_diag[0] = -1;
        assert!(!bad.check(), "negative SOS diagonal must be rejected");
    }

    #[test]
    fn affine_cancellation_and_morton_ultrametric_isometry_and_rom_packing() {
        let a = AffineForm {
            center: 100,
            coeffs: vec![12, -7],
            err: 1,
        };
        let diff = a.sub(&a);
        assert_eq!(diff.coeffs, vec![0, 0]);
        assert_eq!(diff.interval(), (-2, 2));

        // Exhaustive 3D Morton roundtrip & ultrametric strong triangle inequality over [0..8)^3.
        let mut codes = Vec::new();
        for x in 0..8u32 {
            for y in 0..8u32 {
                for z in 0..8u32 {
                    let m = morton3d_encode(x, y, z, 4);
                    assert_eq!(morton3d_decode(m, 4), (x, y, z));
                    codes.push((x, y, z, m));
                }
            }
        }
        for i in (0..codes.len()).step_by(17) {
            for j in (0..codes.len()).step_by(19) {
                let (x1, y1, z1, m1) = codes[i];
                let (x2, y2, z2, m2) = codes[j];
                let lca = morton_lca_level(m1, m2);
                for s in 0..=4u32 {
                    let same_anc = (x1 >> s) == (x2 >> s)
                        && (y1 >> s) == (y2 >> s)
                        && (z1 >> s) == (z2 >> s);
                    assert_eq!(lca <= s, same_anc);
                }
                let m3 = codes[(i + j) % codes.len()].3;
                assert!(morton_dist(m1, m3) <= morton_dist(m1, m2).max(morton_dist(m2, m3)));
            }
        }

        // Verify ROM LUT matches `morton3d_encode(x, y, 0, 4)` for all `(x, y) ∈ [0..16)^2`.
        let rom = build_phase10_rom_bytes();
        for x in 0..16usize {
            for y in 0..16usize {
                let lo = (rom[64 + x] ^ rom[96 + y]) as u32;
                let hi = (rom[80 + x] ^ rom[112 + y]) as u32;
                let got = lo | (hi << 8);
                assert_eq!(got, morton3d_encode(x as u32, y as u32, 0, 4));
            }
        }
        // Verify sorted Morton keys in `rom[0..64]`.
        let mut prev = 0u32;
        for idx in 0..16 {
            let w = u32::from_le_bytes(rom[idx * 4..idx * 4 + 4].try_into().unwrap());
            let m = w & 0xffff;
            if idx > 0 {
                assert!(m > prev, "baked Morton BVH keys must be strictly sorted");
            }
            prev = m;
        }
    }
}
