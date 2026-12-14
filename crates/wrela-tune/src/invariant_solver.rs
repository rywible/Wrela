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

/// Pure numeric Farkas / SOS synthesis problem extracted by Lean (`wrela-oracle prove-laws`)
/// so Rust stays 100% syntax-blind on `.Wrela 2.0` source.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LawProblemJson {
    Farkas {
        law: String,
        dim: usize,
        #[serde(rename = "stepMat")]
        step_mat: Vec<Vec<i64>>,
        #[serde(rename = "stepBias")]
        step_bias: Vec<i64>,
        #[serde(rename = "initState")]
        init_state: Vec<i64>,
        #[serde(rename = "lawCoeffs")]
        law_coeffs: Vec<i64>,
        #[serde(rename = "lawBias")]
        law_bias: i64,
    },
    Sos {
        law: String,
        dim: usize,
        #[serde(rename = "T")]
        t: Vec<Vec<i64>>,
        z0: Vec<i64>,
        #[serde(rename = "Q")]
        q: Vec<Vec<i64>>,
        #[serde(rename = "boundL")]
        bound_l: i64,
    },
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
    #[serde(default)]
    pub law_problems: Vec<LawProblemJson>,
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

fn gcd_i128(mut a: i128, mut b: i128) -> Option<i128> {
    a = a.checked_abs()?;
    b = b.checked_abs()?;
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    Some(if a == 0 { 1 } else { a })
}

fn lcm_i128(a: i128, b: i128) -> Option<i128> {
    if a == 0 || b == 0 {
        return Some(1);
    }
    let aa = a.checked_abs()?;
    let bb = b.checked_abs()?;
    let g = gcd_i128(aa, bb)?;
    (aa / g).checked_mul(bb)
}

fn dot_i128(a: &[i64], b: &[i64]) -> Option<i128> {
    if a.len() != b.len() {
        return None;
    }
    let mut s = 0i128;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let prod = (x as i128).checked_mul(y as i128)?;
        s = s.checked_add(prod)?;
    }
    Some(s)
}

fn is_rect_i64(rows: usize, cols: usize, m: &[Vec<i64>]) -> bool {
    m.len() == rows && m.iter().all(|r| r.len() == cols)
}

/// Pullback `target(M x + d) = (M^T target.coeffs) · x + (target.coeffs · d + target.bias)`.
fn pullback_aff(step_mat: &[Vec<i64>], step_bias: &[i64], target: &AffTermJson) -> Option<AffTermJson> {
    let dim = step_bias.len();
    if !is_rect_i64(dim, dim, step_mat) || target.coeffs.len() != dim {
        return None;
    }
    let mut coeffs = vec![0i64; dim];
    for col in 0..dim {
        let mut s: i128 = 0;
        for row in 0..dim {
            let prod = (target.coeffs[row] as i128).checked_mul(step_mat[row][col] as i128)?;
            s = s.checked_add(prod)?;
        }
        coeffs[col] = i64::try_from(s).ok()?;
    }
    let dot = dot_i128(&target.coeffs, step_bias)?;
    let bias = i64::try_from(dot.checked_add(target.bias as i128)?).ok()?;
    Some(AffTermJson { coeffs, bias })
}

/// Exact closed-form Farkas solver when `invs` contains signed coordinate-axis bounds
/// `e_k · x + u_k >= 0` and `-e_k · x + v_k >= 0` for each coordinate `k` where `target.coeffs[k] != 0`.
fn solve_farkas_axis_bounds(
    dim: usize,
    invs: &[AffTermJson],
    target: &AffTermJson,
) -> Option<(Vec<i64>, i64)> {
    let m = invs.len();
    let mut weights = vec![0i64; m];
    let mut w_const = 0i128;
    for d in 0..dim {
        let c = target.coeffs[d];
        if c == 0 {
            continue;
        }
        let want_sign: i64 = if c > 0 { 1 } else { -1 };
        let mag: i64 = c.checked_abs()?;
        // Find the sharpest unit-axis invariant with `coeffs == want_sign * e_d` (smallest bias).
        let mut best: Option<(usize, i64)> = None;
        for (idx, inv) in invs.iter().enumerate() {
            if inv.coeffs.len() != dim {
                return None;
            }
            let is_unit = inv.coeffs[d] == want_sign
                && inv
                    .coeffs
                    .iter()
                    .enumerate()
                    .all(|(k, &v)| k == d || v == 0);
            if is_unit {
                match best {
                    None => best = Some((idx, inv.bias)),
                    Some((_, b_cur)) if inv.bias < b_cur => best = Some((idx, inv.bias)),
                    _ => {}
                }
            }
        }
        let (idx, b) = best?;
        weights[idx] = weights[idx].checked_add(mag)?;
        let term = (mag as i128).checked_mul(b as i128)?;
        w_const = w_const.checked_add(term)?;
    }
    if w_const <= target.bias as i128 {
        Some((weights, 1))
    } else {
        None
    }
}

/// Solve `sum_i w_i * invs[i].coeffs = denom * target.coeffs` with `w_i >= 0`, `denom > 0`,
/// and `sum_i w_i * invs[i].bias <= denom * target.bias`.
///
/// Uses:
/// 1. Exact closed-form coordinate-axis bound decomposition (arbitrary dimension `dim`, O(n)),
/// 2. Exact rational Gaussian elimination when `m == dim` (checked `i128`),
/// 3. Bounded exact integer multiplier search (`m <= 4`, `denom in 1..=8`). Zero floats!
fn solve_farkas_implication(
    dim: usize,
    invs: &[AffTermJson],
    target: &AffTermJson,
) -> Option<(Vec<i64>, i64)> {
    if let Some(res) = solve_farkas_axis_bounds(dim, invs, target) {
        return Some(res);
    }

    let m = invs.len();
    // 2. Exact rational elimination when `m == dim` (common non-degenerate basis case).
    if m == dim && dim > 0 {
        let mut num = vec![vec![0i128; dim + 1]; dim];
        let mut den = vec![vec![1i128; dim + 1]; dim];
        for r in 0..dim {
            for c in 0..dim {
                num[r][c] = invs[c].coeffs[r] as i128;
            }
            num[r][dim] = target.coeffs[r] as i128;
        }
        let mut singular = false;
        let mut overflow = false;
        'elim: for col in 0..dim {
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
                let (Some(mut fac_n), Some(mut fac_d)) = (fn_.checked_mul(pd), fd_.checked_mul(pn))
                else {
                    overflow = true;
                    break 'elim;
                };
                if fac_d < 0 {
                    let (Some(n2), Some(d2)) = (fac_n.checked_neg(), fac_d.checked_neg()) else {
                        overflow = true;
                        break 'elim;
                    };
                    fac_n = n2;
                    fac_d = d2;
                }
                let Some(g) = gcd_i128(fac_n, fac_d) else {
                    overflow = true;
                    break 'elim;
                };
                fac_n /= g;
                fac_d /= g;
                for c in col..=dim {
                    let (Some(sub_n), Some(sub_d)) =
                        (fac_n.checked_mul(num[col][c]), fac_d.checked_mul(den[col][c]))
                    else {
                        overflow = true;
                        break 'elim;
                    };
                    let (Some(lhs), Some(rhs), Some(mut rd)) = (
                        num[r][c].checked_mul(sub_d),
                        sub_n.checked_mul(den[r][c]),
                        den[r][c].checked_mul(sub_d),
                    ) else {
                        overflow = true;
                        break 'elim;
                    };
                    let Some(mut rn) = lhs.checked_sub(rhs) else {
                        overflow = true;
                        break 'elim;
                    };
                    if rd < 0 {
                        let (Some(n2), Some(d2)) = (rn.checked_neg(), rd.checked_neg()) else {
                            overflow = true;
                            break 'elim;
                        };
                        rn = n2;
                        rd = d2;
                    }
                    let Some(gr) = gcd_i128(rn, rd) else {
                        overflow = true;
                        break 'elim;
                    };
                    num[r][c] = rn / gr;
                    den[r][c] = rd / gr;
                }
            }
        }
        if !singular && !overflow {
            let mut w_num = vec![0i128; dim];
            let mut w_den = vec![1i128; dim];
            let mut common_den = 1i128;
            let mut ok = true;
            for r in 0..dim {
                let (Some(mut rn), Some(mut rd)) =
                    (num[r][dim].checked_mul(den[r][r]), den[r][dim].checked_mul(num[r][r]))
                else {
                    ok = false;
                    break;
                };
                if rd == 0 {
                    ok = false;
                    break;
                }
                if rd < 0 {
                    let (Some(n2), Some(d2)) = (rn.checked_neg(), rd.checked_neg()) else {
                        ok = false;
                        break;
                    };
                    rn = n2;
                    rd = d2;
                }
                let Some(g) = gcd_i128(rn, rd) else {
                    ok = false;
                    break;
                };
                rn /= g;
                rd /= g;
                if rn < 0 {
                    ok = false;
                    break;
                }
                w_num[r] = rn;
                w_den[r] = rd;
                let Some(cd2) = lcm_i128(common_den, rd) else {
                    ok = false;
                    break;
                };
                common_den = cd2;
            }
            if ok && common_den > 0 {
                if let Ok(cd_i64) = i64::try_from(common_den) {
                    let mut weights = Vec::with_capacity(dim);
                    let mut conv_ok = true;
                    for r in 0..dim {
                        let Some(val) = w_num[r].checked_mul(common_den / w_den[r]) else {
                            conv_ok = false;
                            break;
                        };
                        let Ok(w_i64) = i64::try_from(val) else {
                            conv_ok = false;
                            break;
                        };
                        weights.push(w_i64);
                    }
                    if conv_ok {
                        let mut w_const = 0i128;
                        let mut sum_ok = true;
                        for (&w, t) in weights.iter().zip(invs.iter()) {
                            if let Some(p) = (w as i128).checked_mul(t.bias as i128) {
                                if let Some(s2) = w_const.checked_add(p) {
                                    w_const = s2;
                                    continue;
                                }
                            }
                            sum_ok = false;
                            break;
                        }
                        if sum_ok {
                            if let Some(rhs) = common_den.checked_mul(target.bias as i128) {
                                if w_const <= rhs {
                                    return Some((weights, cd_i64));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Fallback: exact non-negative integer search for small invariant sets (`m <= 4`).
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
                    let mut lhs = 0i128;
                    for (&w, t) in weights.iter().zip(invs.iter()) {
                        let Some(p) = (w as i128).checked_mul(t.coeffs[d] as i128) else {
                            return false;
                        };
                        let Some(s) = lhs.checked_add(p) else {
                            return false;
                        };
                        lhs = s;
                    }
                    let Some(rhs) = (denom as i128).checked_mul(target.coeffs[d] as i128) else {
                        return false;
                    };
                    if lhs != rhs {
                        return false;
                    }
                }
                let mut w_const = 0i128;
                for (&w, t) in weights.iter().zip(invs.iter()) {
                    let Some(p) = (w as i128).checked_mul(t.bias as i128) else {
                        return false;
                    };
                    let Some(s) = w_const.checked_add(p) else {
                        return false;
                    };
                    w_const = s;
                }
                let Some(rhs) = (denom as i128).checked_mul(target.bias as i128) else {
                    return false;
                };
                return w_const <= rhs;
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
        || !is_rect_i64(dim, dim, step_mat)
        || step_bias.len() != dim
        || law.coeffs.len() != dim
    {
        return None;
    }
    for inv in invs {
        if inv.coeffs.len() != dim {
            return None;
        }
        let v = dot_i128(&inv.coeffs, init_state)?.checked_add(inv.bias as i128)?;
        if v < 0 {
            return None;
        }
    }
    let mut step_certs = Vec::with_capacity(invs.len());
    for inv in invs {
        let pulled = pullback_aff(step_mat, step_bias, inv)?;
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

fn mat_mul_i128(a: &[Vec<i128>], b: &[Vec<i128>]) -> Option<Vec<Vec<i128>>> {
    let n = a.len();
    if b.len() != n || a.iter().any(|r| r.len() != n) || b.iter().any(|r| r.len() != n) {
        return None;
    }
    let mut out = vec![vec![0i128; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0i128;
            for k in 0..n {
                let p = a[i][k].checked_mul(b[k][j])?;
                s = s.checked_add(p)?;
            }
            out[i][j] = s;
        }
    }
    Some(out)
}

fn mat_transpose_i128(a: &[Vec<i128>]) -> Option<Vec<Vec<i128>>> {
    let n = a.len();
    if a.iter().any(|r| r.len() != n) {
        return None;
    }
    let mut out = vec![vec![0i128; n]; n];
    for i in 0..n {
        for j in 0..n {
            out[j][i] = a[i][j];
        }
    }
    Some(out)
}

/// Exact integer PSD factorization `denom * M = sum_k diag[k] * cols[k] * cols[k]^T`
/// (matching Lean `FrontierGeometry.ldltGramCols`), with `denom > 0`, `diag[k] >= 0`.
/// Uses exact checked rational symmetric Gaussian elimination (zero floats, zero silent overflow!).
pub fn factor_psd_ldlt(mat: &[Vec<i128>]) -> Option<(i64, Vec<i64>, Vec<Vec<i64>>)> {
    let n = mat.len();
    if n == 0 {
        return None;
    }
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
            let mut cn = r_num[i][k].checked_mul(piv_d)?;
            let mut cd = r_den[i][k].checked_mul(piv_n)?;
            if cd == 0 {
                return None;
            }
            if cd < 0 {
                cn = cn.checked_neg()?;
                cd = cd.checked_neg()?;
            }
            let g = gcd_i128(cn, cd)?;
            cols_num[k][i] = cn / g;
            cols_den[k][i] = cd / g;
        }
        for i in (k + 1)..n {
            for j in (k + 1)..n {
                let sub_n = d_num[k]
                    .checked_mul(cols_num[k][i])?
                    .checked_mul(cols_num[k][j])?;
                let sub_d = d_den[k]
                    .checked_mul(cols_den[k][i])?
                    .checked_mul(cols_den[k][j])?;
                let lhs = r_num[i][j].checked_mul(sub_d)?;
                let rhs = sub_n.checked_mul(r_den[i][j])?;
                let mut nn = lhs.checked_sub(rhs)?;
                let mut nd = r_den[i][j].checked_mul(sub_d)?;
                if nd == 0 {
                    return None;
                }
                if nd < 0 {
                    nn = nn.checked_neg()?;
                    nd = nd.checked_neg()?;
                }
                let g = gcd_i128(nn, nd)?;
                r_num[i][j] = nn / g;
                r_den[i][j] = nd / g;
            }
        }
    }

    let mut cols_int = vec![vec![0i64; n]; n];
    let mut eff_d_num = vec![0i128; n];
    let mut eff_d_den = vec![1i128; n];
    let mut common_den = 1i128;
    for k in 0..n {
        let mut sk = 1i128;
        for i in 0..n {
            sk = lcm_i128(sk, cols_den[k][i])?;
        }
        for i in 0..n {
            let val = cols_num[k][i].checked_mul(sk / cols_den[k][i])?;
            cols_int[k][i] = i64::try_from(val).ok()?;
        }
        let mut dn = d_num[k];
        let mut dd = d_den[k].checked_mul(sk)?.checked_mul(sk)?;
        let g = gcd_i128(dn, dd)?;
        dn /= g;
        dd /= g;
        eff_d_num[k] = dn;
        eff_d_den[k] = dd;
        common_den = lcm_i128(common_den, dd)?;
    }
    let cd_i64 = i64::try_from(common_den).ok()?;
    let mut diag_int = Vec::with_capacity(n);
    for k in 0..n {
        let val = eff_d_num[k].checked_mul(common_den / eff_d_den[k])?;
        diag_int.push(i64::try_from(val).ok()?);
    }
    Some((cd_i64, diag_int, cols_int))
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
    if dim == 0
        || z0.len() != dim
        || !is_rect_i64(dim, dim, p)
        || !is_rect_i64(dim, dim, t)
        || !is_rect_i64(dim, dim, q)
    {
        return None;
    }
    if z0[0] != 1 {
        return None;
    }
    if t[0][0] != 1 || t[0][1..].iter().any(|&v| v != 0) {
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
            let term = (z0[i] as i128)
                .checked_mul(p128[i][j])?
                .checked_mul(z0[j] as i128)?;
            v0 = v0.checked_add(term)?;
        }
    }
    if v0 > bound_v as i128 {
        return None;
    }

    // M_step = P - T^T P T
    let tt = mat_transpose_i128(&t128)?;
    let tpt = mat_mul_i128(&mat_mul_i128(&tt, &p128)?, &t128)?;
    let mut m_step = vec![vec![0i128; dim]; dim];
    for i in 0..dim {
        for j in 0..dim {
            m_step[i][j] = p128[i][j].checked_sub(tpt[i][j])?;
        }
    }
    let (step_denom, step_diag, step_cols) = factor_psd_ldlt(&m_step)?;

    // Build A = bound_l * e0 e0^T - Q and B = bound_v * e0 e0^T - P.
    let mut a_mat = vec![vec![0i128; dim]; dim];
    let mut b_mat = vec![vec![0i128; dim]; dim];
    for i in 0..dim {
        for j in 0..dim {
            a_mat[i][j] = q128[i][j].checked_neg()?;
            b_mat[i][j] = p128[i][j].checked_neg()?;
        }
    }
    a_mat[0][0] = a_mat[0][0].checked_add(bound_l as i128)?;
    b_mat[0][0] = b_mat[0][0].checked_add(bound_v as i128)?;

    for q_s in 1..=4i128 {
        for p_s in 0..=16i128 {
            let mut m_law = vec![vec![0i128; dim]; dim];
            let mut ok_mat = true;
            'fill: for i in 0..dim {
                for j in 0..dim {
                    let (Some(qa), Some(pb)) =
                        (q_s.checked_mul(a_mat[i][j]), p_s.checked_mul(b_mat[i][j]))
                    else {
                        ok_mat = false;
                        break 'fill;
                    };
                    let Some(diff) = qa.checked_sub(pb) else {
                        ok_mat = false;
                        break 'fill;
                    };
                    m_law[i][j] = diff;
                }
            }
            if !ok_mat {
                continue;
            }
            if let Some((d_fac, law_diag, law_cols)) = factor_psd_ldlt(&m_law) {
                let (Some(ld), Some(ls)) = (
                    (d_fac as i128).checked_mul(q_s),
                    (d_fac as i128).checked_mul(p_s),
                ) else {
                    continue;
                };
                let (Ok(law_denom), Ok(law_scale)) = (i64::try_from(ld), i64::try_from(ls)) else {
                    continue;
                };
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

/// Automatically synthesize a world-bound `FarkasCertJson` from a pure numeric `LawProblemJson::Farkas`
/// emitted by Lean (`wrela-oracle prove-laws`). Uses bounded rollout to discover an invariant box
/// `[-B, B]^n` (ensuring `checkFarkasBoxBound` passes) and solves exact Farkas multipliers.
pub fn auto_solve_farkas_problem(
    dim: usize,
    step_mat: &[Vec<i64>],
    step_bias: &[i64],
    init_state: &[i64],
    law_coeffs: &[i64],
    law_bias: i64,
) -> Option<FarkasCertJson> {
    if dim == 0
        || !is_rect_i64(dim, dim, step_mat)
        || step_bias.len() != dim
        || init_state.len() != dim
        || law_coeffs.len() != dim
    {
        return None;
    }
    let law = AffTermJson {
        coeffs: law_coeffs.to_vec(),
        bias: law_bias,
    };
    // Roll out up to 64 steps to infer candidate invariant box radius `max_abs`.
    let mut x: Vec<i128> = init_state.iter().map(|&v| v as i128).collect();
    let mut max_abs: i128 = x.iter().map(|v| v.abs()).max().unwrap_or(0);
    let mut all_nonneg = x.iter().all(|&v| v >= 0);
    for _ in 0..64 {
        let mut nxt = vec![0i128; dim];
        for r in 0..dim {
            let mut s = step_bias[r] as i128;
            for c in 0..dim {
                let p = (step_mat[r][c] as i128).checked_mul(x[c])?;
                s = s.checked_add(p)?;
            }
            if s.abs() > 2_147_483_647 {
                return None;
            }
            nxt[r] = s;
            if s.abs() > max_abs {
                max_abs = s.abs();
            }
            if s < 0 {
                all_nonneg = false;
            }
        }
        x = nxt;
    }
    let b_base = i64::try_from(max_abs.max(1)).ok()?;
    let candidates: Vec<i64> = [b_base, b_base.saturating_add(1), b_base.saturating_mul(2)]
        .into_iter()
        .filter(|&b| b > 0 && b <= 2_147_483_647)
        .collect();

    for b in candidates {
        // Symmetric box `[-b, b]^dim` (`x_k + b >= 0` and `-x_k + b >= 0`).
        let mut sym_invs = Vec::with_capacity(2 * dim);
        for k in 0..dim {
            let mut pos = vec![0i64; dim];
            pos[k] = 1;
            let mut neg = vec![0i64; dim];
            neg[k] = -1;
            sym_invs.push(AffTermJson { coeffs: pos, bias: b });
            sym_invs.push(AffTermJson { coeffs: neg, bias: b });
        }
        if let Some(cert) =
            solve_farkas_inductive(dim, &sym_invs, step_mat, step_bias, &law, init_state)
        {
            return Some(cert);
        }
        // Non-negative box `[0, b]^dim` if orbit stayed >= 0 (`x_k >= 0` and `-x_k + b >= 0`).
        if all_nonneg {
            let mut nn_invs = Vec::with_capacity(2 * dim);
            for k in 0..dim {
                let mut pos = vec![0i64; dim];
                pos[k] = 1;
                let mut neg = vec![0i64; dim];
                neg[k] = -1;
                nn_invs.push(AffTermJson { coeffs: pos, bias: 0 });
                nn_invs.push(AffTermJson { coeffs: neg, bias: b });
            }
            if let Some(cert) =
                solve_farkas_inductive(dim, &nn_invs, step_mat, step_bias, &law, init_state)
            {
                return Some(cert);
            }
        }
    }
    None
}

fn check_sos_diag_dom_rust(dim: usize, p: &[Vec<i64>]) -> bool {
    if dim < 2 || !is_rect_i64(dim, dim, p) || p[0][0] < 0 {
        return false;
    }
    for i in 0..dim {
        for j in 0..dim {
            if p[i][j] != p[j][i] {
                return false;
            }
        }
    }
    for idx in 1..dim {
        if p[0][idx] != 0 || p[idx][0] != 0 {
            return false;
        }
        let diag = p[idx][idx] as i128;
        let off: i128 = (1..dim)
            .filter(|&j| j != idx)
            .map(|j| (p[idx][j] as i128).abs())
            .sum();
        if diag - off < 1 {
            return false;
        }
    }
    true
}

fn eval_quad_i64(dim: usize, p: &[Vec<i64>], z: &[i64]) -> Option<i64> {
    let mut s = 0i128;
    for i in 0..dim {
        for j in 0..dim {
            let term = (z[i] as i128)
                .checked_mul(p[i][j] as i128)?
                .checked_mul(z[j] as i128)?;
            s = s.checked_add(term)?;
        }
    }
    i64::try_from(s).ok()
}

/// Automatically synthesize a world-bound `SosCertJson` from a pure numeric `LawProblemJson::Sos`
/// emitted by Lean (`wrela-oracle prove-laws`). Searches symmetric diagonally dominant Lyapunov
/// forms `P` (`checkSosDiagDom`) so Lean's `checkDeclMatchesSos` certifies exact non-overflow.
pub fn auto_solve_sos_problem(
    dim: usize,
    t: &[Vec<i64>],
    z0: &[i64],
    q: &[Vec<i64>],
    bound_l: i64,
) -> Option<SosCertJson> {
    if dim < 2
        || z0.len() != dim
        || !is_rect_i64(dim, dim, t)
        || !is_rect_i64(dim, dim, q)
    {
        return None;
    }
    let mut candidates: Vec<Vec<Vec<i64>>> = Vec::new();
    // 1. Standard Euclidean Lyapunov energy P = diag(0, 1, ..., 1).
    let mut p_id = vec![vec![0i64; dim]; dim];
    for i in 1..dim {
        p_id[i][i] = 1;
    }
    candidates.push(p_id);
    // 2. Directly use Q if it is already symmetric diagonally dominant on 1..dim.
    if check_sos_diag_dom_rust(dim, q) {
        candidates.push(q.to_vec());
    }
    // 3. Scaled identity multiples P = diag(0, c, ..., c) for c in 2..=6.
    for c in 2..=6i64 {
        let mut pc = vec![vec![0i64; dim]; dim];
        for i in 1..dim {
            pc[i][i] = c;
        }
        candidates.push(pc);
    }
    // 4. Diagonal weight search for small dimensions (dim <= 4).
    if dim == 3 {
        for w1 in 1..=4i64 {
            for w2 in 1..=4i64 {
                if w1 == w2 {
                    continue;
                }
                candidates.push(vec![vec![0, 0, 0], vec![0, w1, 0], vec![0, 0, w2]]);
            }
        }
    }

    for p in candidates {
        if !check_sos_diag_dom_rust(dim, &p) {
            continue;
        }
        let Some(v0) = eval_quad_i64(dim, &p, z0) else {
            continue;
        };
        if v0 < 0 {
            continue;
        }
        if let Some(cert) = solve_sos_lyapunov(dim, &p, v0, t, q, bound_l, z0) {
            return Some(cert);
        }
        if bound_l >= v0 {
            if let Some(cert) = solve_sos_lyapunov(dim, &p, bound_l, t, q, bound_l, z0) {
                return Some(cert);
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
    loss_probe: Option<&str>,
    wasm_out: Option<&Path>,
    wgsl_out: Option<&Path>,
) -> Result<LowerAdjointReport, String> {
    let mut cmd = Command::new(oracle_bin);
    cmd.args(["lower-adjoint", "--source", &source_path.to_string_lossy()]);
    if let Some(lp) = loss_probe {
        cmd.args(["--loss", lp]);
    }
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

    #[test]
    fn solvers_reject_ragged_and_overflowing_inputs() {
        let invs = vec![AffTermJson {
            coeffs: vec![1, 0],
            bias: 0,
        }];
        // Ragged step_mat row (row 1 has length 1 instead of 2) -> None (no panic!)
        let ragged = vec![vec![1, 0], vec![1]];
        let law = AffTermJson {
            coeffs: vec![1, 0],
            bias: 0,
        };
        assert!(solve_farkas_inductive(2, &invs, &ragged, &[0, 0], &law, &[1, 1]).is_none());

        // Ragged P/T/Q rows -> None (no panic!)
        let p_ragged = vec![vec![0, 0], vec![1]];
        let t_ok = vec![vec![1, 0], vec![0, 1]];
        assert!(solve_sos_lyapunov(2, &p_ragged, 10, &t_ok, &t_ok, 10, &[1, 1]).is_none());

        // Overflowing i64 multiplication in pullback -> None (no silent truncation!)
        let big_mat = vec![vec![i64::MAX, 0], vec![0, 1]];
        let big_invs = vec![
            AffTermJson {
                coeffs: vec![2, 0],
                bias: 0,
            },
            AffTermJson {
                coeffs: vec![0, 1],
                bias: 0,
            },
        ];
        assert!(solve_farkas_inductive(2, &big_invs, &big_mat, &[0, 0], &law, &[1, 1]).is_none());
    }
}
