//! Phase 31 Untrusted Offline Invariant Solver (`Farkas`, `SOS L D L^T`, &
//! `FluxConservation`) + `wrela-oracle` Proof-Certificate Verification Client.
//!
//! Architecture boundary (100% syntax-blind on `.Wrela` source):
//! - This module performs ZERO `.Wrela` lexing, parsing, desugaring, or typechecking.
//! - Untrusted Rust numerical/algebraic search finds compact integer certificates
//!   (`FarkasCertJson`, `SosCertJson`, `FluxConservationCertJson`).
//! - Every certificate is independently verified by the Lean 4 kernel checker
//!   `WrelaSpec.DeclVerify.checkInductiveLawCert` via `wrela-oracle check-law-cert`
//!   / `wrela-oracle prove-laws`.

use serde::{Deserialize, Serialize};
use std::path::Path;
use std::process::Command;

/// Affine inequality `coeffs · x + bias >= 0`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AffTermJson {
    pub coeffs: Vec<i64>,
    pub bias: i64,
}

/// One per-invariant Farkas multiplier certificate `(weights, denom)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepCertJson {
    pub weights: Vec<i64>,
    pub denom: i64,
}

/// JSON wire format for `WrelaSpec.FarkasInductiveCert`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FarkasCertJson {
    pub family: String,
    pub dim: usize,
    pub invs: Vec<AffTermJson>,
    pub step_mat: Vec<Vec<i64>>,
    pub step_bias: Vec<i64>,
    pub law: AffTermJson,
    pub init_state: Vec<i64>,
    pub step_certs: Vec<StepCertJson>,
    pub law_weights: Vec<i64>,
    pub law_denom: i64,
}

/// JSON wire format for `WrelaSpec.SosLyapunovCert`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SosCertJson {
    pub family: String,
    pub dim: usize,
    #[serde(rename = "P")]
    pub p: Vec<Vec<i64>>,
    pub bound_v: i64,
    #[serde(rename = "T")]
    pub t: Vec<Vec<i64>>,
    #[serde(rename = "Q")]
    pub q: Vec<Vec<i64>>,
    pub bound_l: i64,
    pub z0: Vec<i64>,
    pub step_denom: i64,
    pub step_diag: Vec<i64>,
    pub step_cols: Vec<Vec<i64>>,
    pub law_denom: i64,
    pub law_scale: i64,
    pub law_diag: Vec<i64>,
    pub law_cols: Vec<Vec<i64>>,
}

/// JSON wire format for `WrelaSpec.FluxConservationCert`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FluxConservationCertJson {
    pub family: String,
    pub field_name: String,
    pub expected_sum: u64,
}

/// Response from `wrela-oracle check-law-cert`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CheckLawCertReport {
    pub ok: bool,
    #[serde(default)]
    pub accepted: bool,
    #[serde(default)]
    pub world: String,
    #[serde(default)]
    pub law: String,
    #[serde(default)]
    pub family: String,
    #[serde(default)]
    pub orig_items: usize,
    #[serde(default)]
    pub elided_items: usize,
}

/// Single law proof status returned by `wrela-oracle prove-laws`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LawProofEntry {
    pub law: String,
    pub proved: bool,
    pub status: String,
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default)]
    pub field_name: Option<String>,
    #[serde(default)]
    pub expected_sum: Option<u64>,
}

/// Response from `wrela-oracle prove-laws`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProveLawsReport {
    pub ok: bool,
    #[serde(default)]
    pub world: String,
    #[serde(default)]
    pub total_laws: usize,
    #[serde(default)]
    pub proved_laws: usize,
    #[serde(default)]
    pub laws: Vec<LawProofEntry>,
}

/// Response from `wrela-oracle lower-adjoint`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LowerAdjointReport {
    pub ok: bool,
    #[serde(default)]
    pub accepted: bool,
    #[serde(default)]
    pub world: String,
    #[serde(default)]
    pub n_state: usize,
    #[serde(default)]
    pub n_param: usize,
    #[serde(default)]
    pub ops_count: usize,
    #[serde(default)]
    pub init_state: Vec<i64>,
    #[serde(default)]
    pub init_params: Vec<i64>,
    #[serde(default)]
    pub loss_weights: Vec<i64>,
    #[serde(default)]
    pub state_bytes: usize,
    #[serde(default)]
    pub input_bytes: usize,
    #[serde(default)]
    pub table_bytes: usize,
    #[serde(default)]
    pub output_bytes: usize,
    #[serde(default)]
    pub eval_bytes: usize,
    #[serde(default)]
    pub scratch_bytes: usize,
    #[serde(default)]
    pub wasm_bytes: usize,
    #[serde(default)]
    pub wgsl_bytes: usize,
    #[serde(default)]
    pub passes_binary_audit: bool,
    #[serde(default)]
    pub wgsl_zero_float_audit: bool,
}

fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    if a == 0 {
        1
    } else {
        a
    }
}

fn lcm_i128(a: i128, b: i128) -> i128 {
    if a == 0 || b == 0 {
        return 1;
    }
    (a.abs() / gcd_i128(a, b)) * b.abs()
}

fn dot_i128(a: &[i64], b: &[i64]) -> i128 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x as i128 * y as i128)
        .sum()
}

/// Pullback `target(M x + d) = (M^T target.coeffs) · x + (target.coeffs · d + target.bias)`.
fn pullback_aff(step_mat: &[Vec<i64>], step_bias: &[i64], target: &AffTermJson) -> AffTermJson {
    let dim = step_bias.len();
    let mut coeffs = vec![0i64; dim];
    for col in 0..dim {
        let mut s: i128 = 0;
        for row in 0..dim {
            s += target.coeffs[row] as i128 * step_mat[row][col] as i128;
        }
        coeffs[col] = s as i64;
    }
    let bias = (dot_i128(&target.coeffs, step_bias) + target.bias as i128) as i64;
    AffTermJson { coeffs, bias }
}

/// Solve `sum_i w_i * invs[i].coeffs = denom * target.coeffs` with `w_i >= 0`, `denom > 0`,
/// and `sum_i w_i * invs[i].bias <= denom * target.bias`.
///
/// Uses exact rational Gaussian elimination (when square/full-rank) with fallback to
/// bounded exact integer multiplier search (`denom in 1..=16`). Zero floats!
fn solve_farkas_implication(
    dim: usize,
    invs: &[AffTermJson],
    target: &AffTermJson,
) -> Option<(Vec<i64>, i64)> {
    let m = invs.len();
    // 1. Exact rational elimination when `m == dim` (common non-degenerate basis case).
    if m == dim && dim > 0 {
        // Solve A * w = target.coeffs where column j of A is invs[j].coeffs
        let mut num = vec![vec![0i128; dim + 1]; dim];
        let mut den = vec![vec![1i128; dim + 1]; dim];
        for r in 0..dim {
            for c in 0..dim {
                num[r][c] = invs[c].coeffs[r] as i128;
            }
            num[r][dim] = target.coeffs[r] as i128;
        }
        let mut singular = false;
        for col in 0..dim {
            let Some(piv) = (col..dim).find(|&r| num[r][col] != 0) else {
                singular = true;
                break;
            };
            num.swap(col, piv);
            den.swap(col, piv);
            let pn = num[col][col];
            let pd = den[col][col];
            for r in 0..dim {
                if r == col || num[r][col] == 0 {
                    continue;
                }
                let fn_ = num[r][col];
                let fd_ = den[r][col];
                // factor = (fn_/fd_) / (pn/pd) = (fn_*pd) / (fd_*pn)
                let mut fac_n = fn_ * pd;
                let mut fac_d = fd_ * pn;
                if fac_d < 0 {
                    fac_n = -fac_n;
                    fac_d = -fac_d;
                }
                let g = gcd_i128(fac_n, fac_d);
                fac_n /= g;
                fac_d /= g;
                for c in col..=dim {
                    // row[r][c] -= (fac_n/fac_d) * (num[col][c]/den[col][c])
                    let sub_n = fac_n * num[col][c];
                    let sub_d = fac_d * den[col][c];
                    let mut rn = num[r][c] * sub_d - sub_n * den[r][c];
                    let mut rd = den[r][c] * sub_d;
                    if rd < 0 {
                        rn = -rn;
                        rd = -rd;
                    }
                    let gr = gcd_i128(rn, rd);
                    num[r][c] = rn / gr;
                    den[r][c] = rd / gr;
                }
            }
        }
        if !singular {
            let mut w_num = vec![0i128; dim];
            let mut w_den = vec![1i128; dim];
            let mut common_den = 1i128;
            let mut all_nonneg = true;
            for r in 0..dim {
                let mut rn = num[r][dim] * den[r][r];
                let mut rd = den[r][dim] * num[r][r];
                if rd < 0 {
                    rn = -rn;
                    rd = -rd;
                }
                let g = gcd_i128(rn, rd);
                rn /= g;
                rd /= g;
                if rn < 0 {
                    all_nonneg = false;
                    break;
                }
                w_num[r] = rn;
                w_den[r] = rd;
                common_den = lcm_i128(common_den, rd);
            }
            if all_nonneg && common_den > 0 {
                let weights: Vec<i64> = (0..dim)
                    .map(|r| (w_num[r] * (common_den / w_den[r])) as i64)
                    .collect();
                let w_const: i128 = weights
                    .iter()
                    .zip(invs.iter())
                    .map(|(&w, t)| w as i128 * t.bias as i128)
                    .sum();
                if w_const <= common_den * target.bias as i128 {
                    return Some((weights, common_den as i64));
                }
            }
        }
    }

    // 2. Fallback: exact non-negative integer search for small invariant sets (`m <= 4`).
    if m <= 4 {
        let mut weights = vec![0i64; m];
        fn dfs(
            idx: usize,
            dim: usize,
            invs: &[AffTermJson],
            target: &AffTermJson,
            denom: i64,
            weights: &mut [i64],
        ) -> bool {
            if idx == invs.len() {
                for d in 0..dim {
                    let lhs: i128 = weights
                        .iter()
                        .zip(invs.iter())
                        .map(|(&w, t)| w as i128 * t.coeffs[d] as i128)
                        .sum();
                    if lhs != denom as i128 * target.coeffs[d] as i128 {
                        return false;
                    }
                }
                let w_const: i128 = weights
                    .iter()
                    .zip(invs.iter())
                    .map(|(&w, t)| w as i128 * t.bias as i128)
                    .sum();
                return w_const <= denom as i128 * target.bias as i128;
            }
            for w in 0..=8 {
                weights[idx] = w;
                if dfs(idx + 1, dim, invs, target, denom, weights) {
                    return true;
                }
            }
            false
        }
        for denom in 1..=8 {
            if dfs(0, dim, invs, target, denom, &mut weights) {
                return Some((weights, denom));
            }
        }
    }
    None
}

/// Offline exact Farkas inductive certificate solver.
///
/// Searches for non-negative integer Farkas multipliers certifying:
/// 1. `Init`: `inv_j(init_state) >= 0`,
/// 2. `Step`: `I(x) => inv_j(step_mat * x + step_bias) >= 0`,
/// 3. `Law`:  `I(x) => law(x) >= 0`.
pub fn solve_farkas_inductive(
    dim: usize,
    invs: &[AffTermJson],
    step_mat: &[Vec<i64>],
    step_bias: &[i64],
    law: &AffTermJson,
    init_state: &[i64],
) -> Option<FarkasCertJson> {
    if dim == 0
        || init_state.len() != dim
        || step_mat.len() != dim
        || step_bias.len() != dim
        || law.coeffs.len() != dim
    {
        return None;
    }
    for inv in invs {
        if inv.coeffs.len() != dim {
            return None;
        }
        if dot_i128(&inv.coeffs, init_state) + (inv.bias as i128) < 0 {
            return None;
        }
    }
    let mut step_certs = Vec::with_capacity(invs.len());
    for inv in invs {
        let pulled = pullback_aff(step_mat, step_bias, inv);
        let (weights, denom) = solve_farkas_implication(dim, invs, &pulled)?;
        step_certs.push(StepCertJson { weights, denom });
    }
    let (law_weights, law_denom) = solve_farkas_implication(dim, invs, law)?;
    Some(FarkasCertJson {
        family: "farkas".to_string(),
        dim,
        invs: invs.to_vec(),
        step_mat: step_mat.to_vec(),
        step_bias: step_bias.to_vec(),
        law: law.clone(),
        init_state: init_state.to_vec(),
        step_certs,
        law_weights,
        law_denom,
    })
}

fn mat_mul_i128(a: &[Vec<i128>], b: &[Vec<i128>]) -> Vec<Vec<i128>> {
    let n = a.len();
    let mut out = vec![vec![0i128; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0i128;
            for k in 0..n {
                s += a[i][k] * b[k][j];
            }
            out[i][j] = s;
        }
    }
    out
}

fn mat_transpose_i128(a: &[Vec<i128>]) -> Vec<Vec<i128>> {
    let n = a.len();
    let mut out = vec![vec![0i128; n]; n];
    for i in 0..n {
        for j in 0..n {
            out[j][i] = a[i][j];
        }
    }
    out
}

/// Exact integer PSD factorization `denom * M = sum_k diag[k] * cols[k] * cols[k]^T`
/// (matching Lean `FrontierGeometry.ldltGramCols`), with `denom > 0`, `diag[k] >= 0`.
/// Uses exact rational symmetric Gaussian elimination (zero floats!).
pub fn factor_psd_ldlt(mat: &[Vec<i128>]) -> Option<(i64, Vec<i64>, Vec<Vec<i64>>)> {
    let n = mat.len();
    if n == 0 {
        return None;
    }
    // Check symmetry
    for i in 0..n {
        if mat[i].len() != n {
            return None;
        }
        for j in 0..n {
            if mat[i][j] != mat[j][i] {
                return None;
            }
        }
    }
    // Rational working copy r_num / r_den
    let mut r_num = mat.to_vec();
    let mut r_den = vec![vec![1i128; n]; n];
    let mut d_num = vec![0i128; n];
    let mut d_den = vec![1i128; n];
    let mut cols_num = vec![vec![0i128; n]; n];
    let mut cols_den = vec![vec![1i128; n]; n];

    for k in 0..n {
        let piv_n = r_num[k][k];
        let piv_d = r_den[k][k];
        if piv_n < 0 {
            return None; // Not PSD!
        }
        if piv_n == 0 {
            // PSD zero pivot requires entire remaining row/col k to be 0
            for i in k..n {
                if r_num[i][k] != 0 || r_num[k][i] != 0 {
                    return None;
                }
            }
            d_num[k] = 0;
            d_den[k] = 1;
            cols_num[k][k] = 1;
            cols_den[k][k] = 1;
            continue;
        }
        d_num[k] = piv_n;
        d_den[k] = piv_d;
        for i in k..n {
            // col[k][i] = r[i][k] / r[k][k]
            let mut cn = r_num[i][k] * piv_d;
            let mut cd = r_den[i][k] * piv_n;
            if cd < 0 {
                cn = -cn;
                cd = -cd;
            }
            let g = gcd_i128(cn, cd);
            cols_num[k][i] = cn / g;
            cols_den[k][i] = cd / g;
        }
        // Schur complement update: r[i][j] -= d[k] * col[k][i] * col[k][j]
        for i in (k + 1)..n {
            for j in (k + 1)..n {
                let sub_n = d_num[k] * cols_num[k][i] * cols_num[k][j];
                let sub_d = d_den[k] * cols_den[k][i] * cols_den[k][j];
                let mut nn = r_num[i][j] * sub_d - sub_n * r_den[i][j];
                let mut nd = r_den[i][j] * sub_d;
                if nd < 0 {
                    nn = -nn;
                    nd = -nd;
                }
                let g = gcd_i128(nn, nd);
                r_num[i][j] = nn / g;
                r_den[i][j] = nd / g;
            }
        }
    }

    // Clear column denominators: let s_k = lcm_i(cols_den[k][i]),
    // col_int[k][i] = cols_num[k][i] * (s_k / cols_den[k][i]),
    // so term k contributes (d_num[k] / (d_den[k] * s_k^2)) * col_int[k] col_int[k]^T.
    let mut cols_int = vec![vec![0i64; n]; n];
    let mut eff_d_num = vec![0i128; n];
    let mut eff_d_den = vec![1i128; n];
    let mut common_den = 1i128;
    for k in 0..n {
        let mut sk = 1i128;
        for i in 0..n {
            sk = lcm_i128(sk, cols_den[k][i]);
        }
        for i in 0..n {
            cols_int[k][i] = (cols_num[k][i] * (sk / cols_den[k][i])) as i64;
        }
        let mut dn = d_num[k];
        let mut dd = d_den[k] * sk * sk;
        let g = gcd_i128(dn, dd);
        dn /= g;
        dd /= g;
        eff_d_num[k] = dn;
        eff_d_den[k] = dd;
        common_den = lcm_i128(common_den, dd);
    }
    let diag_int: Vec<i64> = (0..n)
        .map(|k| (eff_d_num[k] * (common_den / eff_d_den[k])) as i64)
        .collect();
    Some((common_den as i64, diag_int, cols_int))
}

/// Offline exact SOS `L D L^T` Lyapunov certificate solver over a lifted homogeneous
/// polynomial basis `z = (1, x_1, ..., x_k)` (`z0[0] = 1`, `T[0] = [1, 0, ..., 0]`).
///
/// Certifies:
/// 1. `z0^T P z0 <= bound_v`,
/// 2. `step_denom * (P - T^T P T) = L_s D_s L_s^T` (`D_s >= 0`, so `V(T z) <= V(z)`),
/// 3. `law_denom * (bound_l * e0 e0^T - Q) - law_scale * (bound_v * e0 e0^T - P) = L_l D_l L_l^T`
///    (`D_l >= 0`, `law_denom > 0`, `law_scale >= 0`, so `V(z) <= bound_v => L(z) <= bound_l`).
pub fn solve_sos_lyapunov(
    dim: usize,
    p: &[Vec<i64>],
    bound_v: i64,
    t: &[Vec<i64>],
    q: &[Vec<i64>],
    bound_l: i64,
    z0: &[i64],
) -> Option<SosCertJson> {
    if dim == 0 || z0.len() != dim || p.len() != dim || t.len() != dim || q.len() != dim {
        return None;
    }
    if z0[0] != 1 {
        return None;
    }
    if t[0].len() != dim || t[0][0] != 1 || t[0][1..].iter().any(|&v| v != 0) {
        return None;
    }
    let to_i128 = |m: &[Vec<i64>]| -> Vec<Vec<i128>> {
        m.iter()
            .map(|r| r.iter().map(|&v| v as i128).collect())
            .collect()
    };
    let p128 = to_i128(p);
    let t128 = to_i128(t);
    let q128 = to_i128(q);

    // Check init: z0^T P z0 <= bound_v
    let mut v0 = 0i128;
    for i in 0..dim {
        for j in 0..dim {
            v0 += z0[i] as i128 * p128[i][j] * z0[j] as i128;
        }
    }
    if v0 > bound_v as i128 {
        return None;
    }

    // M_step = P - T^T P T
    let tt = mat_transpose_i128(&t128);
    let tpt = mat_mul_i128(&mat_mul_i128(&tt, &p128), &t128);
    let mut m_step = vec![vec![0i128; dim]; dim];
    for i in 0..dim {
        for j in 0..dim {
            m_step[i][j] = p128[i][j] - tpt[i][j];
        }
    }
    let (step_denom, step_diag, step_cols) = factor_psd_ldlt(&m_step)?;

    // Build A = bound_l * e0 e0^T - Q and B = bound_v * e0 e0^T - P.
    // Search exact rational S-procedure multiplier s = p_s / q_s >= 0 such that
    // q_s * A - p_s * B is PSD -> d * (q_s * A - p_s * B) = L D L^T with
    // law_denom = d * q_s, law_scale = d * p_s!
    let mut a_mat = vec![vec![0i128; dim]; dim];
    let mut b_mat = vec![vec![0i128; dim]; dim];
    for i in 0..dim {
        for j in 0..dim {
            a_mat[i][j] = -q128[i][j];
            b_mat[i][j] = -p128[i][j];
        }
    }
    a_mat[0][0] += bound_l as i128;
    b_mat[0][0] += bound_v as i128;

    for q_s in 1..=4i128 {
        for p_s in 0..=16i128 {
            let mut m_law = vec![vec![0i128; dim]; dim];
            for i in 0..dim {
                for j in 0..dim {
                    m_law[i][j] = q_s * a_mat[i][j] - p_s * b_mat[i][j];
                }
            }
            if let Some((d_fac, law_diag, law_cols)) = factor_psd_ldlt(&m_law) {
                let law_denom = (d_fac as i128 * q_s) as i64;
                let law_scale = (d_fac as i128 * p_s) as i64;
                return Some(SosCertJson {
                    family: "sos".to_string(),
                    dim,
                    p: p.to_vec(),
                    bound_v,
                    t: t.to_vec(),
                    q: q.to_vec(),
                    bound_l,
                    z0: z0.to_vec(),
                    step_denom,
                    step_diag,
                    step_cols,
                    law_denom,
                    law_scale,
                    law_diag,
                    law_cols,
                });
            }
        }
    }
    None
}

/// Build a `FluxConservationCertJson`.
pub fn make_flux_conservation_cert(field_name: &str, expected_sum: u64) -> FluxConservationCertJson {
    FluxConservationCertJson {
        family: "flux_conservation".to_string(),
        field_name: field_name.to_string(),
        expected_sum,
    }
}

/// Tamper helper for negative tests: flip first Farkas law multiplier negative.
pub fn tamper_farkas_neg_mult(cert: &FarkasCertJson) -> FarkasCertJson {
    let mut bad = cert.clone();
    if let Some(w0) = bad.law_weights.first_mut() {
        *w0 = -(*w0).abs().max(1);
    }
    bad
}

/// Tamper helper for negative tests: make first SOS `L D L^T` diagonal negative.
pub fn tamper_sos_neg_diag(cert: &SosCertJson) -> SosCertJson {
    let mut bad = cert.clone();
    if let Some(d0) = bad.step_diag.first_mut() {
        *d0 = -1;
    }
    bad
}

/// Tamper helper for negative tests: perturb expected conservation sum.
pub fn tamper_flux_wrong_sum(cert: &FluxConservationCertJson) -> FluxConservationCertJson {
    let mut bad = cert.clone();
    bad.expected_sum = bad.expected_sum.wrapping_add(1);
    bad
}

/// Invoke `wrela-oracle check-law-cert` to Lean-kernel-verify any JSON certificate.
pub fn verify_law_cert_via_oracle(
    oracle_bin: &Path,
    source_path: &Path,
    law_name: &str,
    cert_json: &str,
) -> Result<CheckLawCertReport, String> {
    let out = Command::new(oracle_bin)
        .args([
            "check-law-cert",
            "--source",
            &source_path.to_string_lossy(),
            "--law",
            law_name,
            "--cert-json",
            cert_json,
        ])
        .output()
        .map_err(|e| format!("failed to run wrela-oracle check-law-cert: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let report: CheckLawCertReport = serde_json::from_str(stdout.trim()).map_err(|e| {
        format!(
            "failed to parse check-law-cert JSON (exit {:?}): {e}; stdout={stdout:?}; stderr={:?}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        )
    })?;
    Ok(report)
}

/// Invoke `wrela-oracle prove-laws` to statically discharge conserving laws in a `.Wrela 2.0` world.
pub fn prove_world_laws_via_oracle(
    oracle_bin: &Path,
    source_path: &Path,
) -> Result<ProveLawsReport, String> {
    let out = Command::new(oracle_bin)
        .args(["prove-laws", "--source", &source_path.to_string_lossy()])
        .output()
        .map_err(|e| format!("failed to run wrela-oracle prove-laws: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let report: ProveLawsReport = serde_json::from_str(stdout.trim()).map_err(|e| {
        format!(
            "failed to parse prove-laws JSON (exit {:?}): {e}; stdout={stdout:?}; stderr={:?}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        )
    })?;
    Ok(report)
}

/// Invoke `wrela-oracle lower-adjoint` to compile a reversible `.Wrela 2.0` world into
/// an $O(1)$-memory adjoint `AuditWasm` + `AuditWGSL` pair.
pub fn lower_adjoint_via_oracle(
    oracle_bin: &Path,
    source_path: &Path,
    wasm_out: Option<&Path>,
    wgsl_out: Option<&Path>,
) -> Result<LowerAdjointReport, String> {
    let mut cmd = Command::new(oracle_bin);
    cmd.args(["lower-adjoint", "--source", &source_path.to_string_lossy()]);
    if let Some(w) = wasm_out {
        cmd.args(["--out", &w.to_string_lossy()]);
    }
    if let Some(g) = wgsl_out {
        cmd.args(["--wgsl-out", &g.to_string_lossy()]);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("failed to run wrela-oracle lower-adjoint: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let report: LowerAdjointReport = serde_json::from_str(stdout.trim()).map_err(|e| {
        format!(
            "failed to parse lower-adjoint JSON (exit {:?}): {e}; stdout={stdout:?}; stderr={:?}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        )
    })?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn farkas_solver_finds_exact_3d_certificate() {
        let invs = vec![
            AffTermJson {
                coeffs: vec![1, 0, 0],
                bias: 0,
            },
            AffTermJson {
                coeffs: vec![0, 1, 0],
                bias: 0,
            },
            AffTermJson {
                coeffs: vec![0, 0, 1],
                bias: 0,
            },
        ];
        // x' = [[1, 1, 0], [0, 1, 1], [0, 0, 1]] x + [1, 2, 0]
        let step_mat = vec![vec![1, 1, 0], vec![0, 1, 1], vec![0, 0, 1]];
        let step_bias = vec![1, 2, 0];
        let law = AffTermJson {
            coeffs: vec![2, 3, 1],
            bias: 0,
        };
        let init_state = vec![5, 3, 2];
        let cert = solve_farkas_inductive(3, &invs, &step_mat, &step_bias, &law, &init_state)
            .expect("must synthesize 3D Farkas inductive certificate");
        assert_eq!(cert.law_weights, vec![2, 3, 1]);
        assert_eq!(cert.law_denom, 1);
        assert_eq!(cert.step_certs.len(), 3);
    }

    #[test]
    fn sos_solver_factors_non_diagonal_lyapunov() {
        // Homogeneous lifted basis z = [1, x, y] with T[0] = [1, 0, 0]:
        // P = diag(0, 5, 5), T = diag(1, 1, -1), Q = [[0,0,0],[0,3,1],[0,1,3]],
        // bound_v = 50, bound_l = 50, z0 = [1, 2, -1].
        // (bound_l e0e0^T - Q) - (bound_v e0e0^T - P) = [[0,0,0],[0,2,-1],[0,-1,2]] (non-diagonal PSD!).
        let p = vec![vec![0, 0, 0], vec![0, 5, 0], vec![0, 0, 5]];
        let t = vec![vec![1, 0, 0], vec![0, 1, 0], vec![0, 0, -1]];
        let q = vec![vec![0, 0, 0], vec![0, 3, 1], vec![0, 1, 3]];
        let cert = solve_sos_lyapunov(3, &p, 50, &t, &q, 50, &[1, 2, -1])
            .expect("must synthesize non-diagonal homogeneous SOS LDL^T certificate");
        assert!(cert.step_denom > 0);
        assert!(cert.step_diag.iter().all(|&d| d >= 0));
        assert!(cert.law_denom > 0);
        assert!(cert.law_diag.iter().all(|&d| d >= 0));
    }

    #[test]
    fn factor_psd_ldlt_rejects_indefinite_matrix() {
        let indef = vec![vec![1i128, 2], vec![2, 1]]; // det = -3 < 0
        assert!(factor_psd_ldlt(&indef).is_none());
    }
}
