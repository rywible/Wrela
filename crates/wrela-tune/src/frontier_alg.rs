//! Phase 8 untrusted offline algebraic solvers & certificate synthesizers.
//!
//! Strictly follows the **NP-hard to find (untrusted Rust) → tiny mathematical
//! certificate → O(1)/O(n) Lean kernel checker (`WrelaSpec.FrontierAlgebra`)**
//! architecture:
//! - Granlund–Montgomery / Barrett magic division & 2-adic odd inverse synthesis
//! - Quadratic Hensel lifting & Rivest permutation polynomial inverse synthesis
//! - Boyar–Peralta / Paar F₂ linear Straight-Line Program (SLP) minimization
//! - FWHT butterfly factoring & Method of Four Russians Gray-code differential tables
//! - Coprime 3-modulus RNS Garner CRT basis synthesis

use serde::{Deserialize, Serialize};

/// Certificate matching `WrelaSpec.MagicDivCert`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MagicDivCert {
    pub d: u64,
    pub m: u64,
    pub s: u32,
    pub bound: u64,
}

impl MagicDivCert {
    /// Mirror of `WrelaSpec.checkMagicDivCert`.
    pub fn check(&self) -> bool {
        if self.d == 0 || self.bound == 0 || self.s >= 64 {
            return false;
        }
        let pow2s = 1u128 << self.s;
        let md = (self.m as u128) * (self.d as u128);
        md >= pow2s && (md - pow2s) * ((self.bound - 1) as u128) < pow2s
    }

    pub fn to_lean_literal(&self) -> String {
        format!(
            "{{ d := {}, m := {}, s := {}, bound := {} }}",
            self.d, self.m, self.s, self.bound
        )
    }
}

/// Mirror of `WrelaSpec.synthMagicDivI32` used by Tier 1 `magic_div_const` in `egraph.rs`.
pub fn synth_magic_div_i32(mask: u64, d: u64) -> Option<(u64, u32)> {
    const LIMIT_I32: u64 = 1u64 << 31;
    if d <= 1 || d >= LIMIT_I32 || mask >= LIMIT_I32 {
        return None;
    }
    for s in 16u32..=24u32 {
        let pow2s = 1u128 << s;
        let m_u128 = (pow2s + (d as u128) - 1) / (d as u128);
        if m_u128 >= LIMIT_I32 as u128 {
            continue;
        }
        let m = m_u128 as u64;
        if (mask as u128) * (m as u128) >= LIMIT_I32 as u128 {
            continue;
        }
        let cert = MagicDivCert {
            d,
            m,
            s,
            bound: mask + 1,
        };
        if cert.check() {
            return Some((m, s));
        }
    }
    None
}

/// General Granlund–Montgomery magic division synthesizer for arbitrary divisor `d > 0`
/// and unsigned range `[0, bound)`.
pub fn synth_magic_div_general(d: u64, bound: u64) -> Option<MagicDivCert> {
    if d == 0 || bound == 0 {
        return None;
    }
    for s in 0u32..63u32 {
        let pow2s = 1u128 << s;
        let m_u128 = (pow2s + (d as u128) - 1) / (d as u128);
        if m_u128 > u64::MAX as u128 {
            continue;
        }
        let cert = MagicDivCert {
            d,
            m: m_u128 as u64,
            s,
            bound,
        };
        if cert.check() {
            return Some(cert);
        }
    }
    None
}

/// Certificate matching `WrelaSpec.OddInv2AdicCert`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OddInv2AdicCert {
    pub width: u32,
    pub a: u64,
    pub inv: u64,
}

impl OddInv2AdicCert {
    pub fn check(&self) -> bool {
        if self.width == 0 || self.width > 64 {
            return false;
        }
        let mask = if self.width == 64 {
            u128::from(u64::MAX)
        } else {
            (1u128 << self.width) - 1
        };
        ((u128::from(self.a) * u128::from(self.inv)) & mask) == (1u128 & mask)
    }
}

/// Quadratic Hensel lifting for the 2-adic inverse of an odd integer `a` mod `2^width`.
/// Precision doubles each iteration (`1 -> 2 -> 4 -> 8 -> 16 -> 32 -> 64` bits in 6 steps).
pub fn hensel_lift_odd_inv(a: u64, width: u32) -> Option<OddInv2AdicCert> {
    if a % 2 == 0 || width == 0 || width > 64 {
        return None;
    }
    let mut inv: u64 = 1;
    let mut prec = 1u32;
    while prec < width {
        // inv' = inv * (2 - a * inv) mod 2^64
        inv = inv.wrapping_mul(2u64.wrapping_sub(a.wrapping_mul(inv)));
        prec = prec.saturating_mul(2);
    }
    let mask = if width == 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let cert = OddInv2AdicCert {
        width,
        a: a & mask,
        inv: inv & mask,
    };
    if cert.check() {
        Some(cert)
    } else {
        None
    }
}

/// Check Rivest's exact mod-2 permutation polynomial criterion.
pub fn check_rivest_poly(coeffs: &[u64]) -> bool {
    if coeffs.len() < 2 || coeffs[1] % 2 != 1 {
        return false;
    }
    let mut sum_even = 0u64;
    let mut sum_odd = 0u64;
    for (idx, &c) in coeffs.iter().enumerate().skip(2) {
        if idx % 2 == 0 {
            sum_even = sum_even.wrapping_add(c);
        } else {
            sum_odd = sum_odd.wrapping_add(c);
        }
    }
    sum_even % 2 == 0 && sum_odd % 2 == 0
}

/// Evaluate polynomial `P(x) mod 2^width` via Horner's method.
pub fn eval_poly_mod2w(coeffs: &[u64], width: u32, x: u64) -> u64 {
    let mask = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let mut acc = 0u64;
    for &c in coeffs.iter().rev() {
        acc = acc.wrapping_mul(x).wrapping_add(c) & mask;
    }
    acc
}

/// Constructive Hensel bit-by-bit inverse of any Rivest permutation polynomial mod `2^width`.
pub fn rivest_inv_mod2w(coeffs: &[u64], width: u32, y: u64) -> Option<u64> {
    if !check_rivest_poly(coeffs) || width == 0 || width > 64 {
        return None;
    }
    let mut x: u64 = ((y.wrapping_add(coeffs[0])) & 1) as u64;
    for k in 1..width {
        let mask = if k + 1 >= 64 {
            u64::MAX
        } else {
            (1u64 << (k + 1)) - 1
        };
        if eval_poly_mod2w(coeffs, k + 1, x) != (y & mask) {
            x |= 1u64 << k;
        }
    }
    Some(x)
}

/// Single 2-input XOR gate matching `WrelaSpec.F2Gate`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct F2Gate {
    pub i: usize,
    pub j: usize,
}

/// F₂ linear Straight-Line Program matching `WrelaSpec.F2Slp`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct F2Slp {
    pub n_in: usize,
    pub gates: Vec<F2Gate>,
    pub outs: Vec<usize>,
}

impl F2Slp {
    /// Evaluate the SLP on an `n_in`-bit input bitmask, returning an `outs.len()`-bit mask.
    pub fn eval_mask(&self, x: u64) -> u64 {
        let mut wires = Vec::with_capacity(self.n_in + self.gates.len());
        for i in 0..self.n_in {
            wires.push(((x >> i) & 1) != 0);
        }
        for g in &self.gates {
            let a = wires.get(g.i).copied().unwrap_or(false);
            let b = wires.get(g.j).copied().unwrap_or(false);
            wires.push(a ^ b);
        }
        let mut out = 0u64;
        for (idx, &w) in self.outs.iter().enumerate() {
            if wires.get(w).copied().unwrap_or(false) {
                out |= 1u64 << idx;
            }
        }
        out
    }

    /// O(n)-basis equivalence check mirroring `WrelaSpec.checkF2SlpBasis`.
    pub fn check_basis_against_rows(&self, rows: &[u64]) -> bool {
        if self.outs.len() != rows.len() {
            return false;
        }
        for k in 0..self.n_in {
            let ek = 1u64 << k;
            let got = self.eval_mask(ek);
            let mut expected = 0u64;
            for (r_idx, &row) in rows.iter().enumerate() {
                if ((row >> k) & 1) != 0 {
                    expected |= 1u64 << r_idx;
                }
            }
            if got != expected {
                return false;
            }
        }
        true
    }

    pub fn to_lean_literal(&self) -> String {
        let gs: Vec<String> = self
            .gates
            .iter()
            .map(|g| format!("⟨{}, {}⟩", g.i, g.j))
            .collect();
        let os: Vec<String> = self.outs.iter().map(|o| o.to_string()).collect();
        format!(
            "{{ nIn := {}, gates := [{}], outs := [{}] }}",
            self.n_in,
            gs.join(", "),
            os.join(", ")
        )
    }
}

/// Paar's greedy highest-frequency pair F₂-linear SLP minimizer (with cancellation
/// & subexpression sharing). Given `rows` where each `u64` is an `n_in`-bit row of
/// a binary matrix `M`, returns a compact `F2Slp` certified by `check_basis_against_rows`.
pub fn minimize_f2_slp_paar(n_in: usize, rows: &[u64]) -> F2Slp {
    assert!(n_in <= 64);
    // Maintain each target row as a bitmask over current wire set (inputs + synthesized gates).
    // Represent wires as `Vec<u128>` (supports up to 128 total wires).
    let mut cur_rows: Vec<u128> = rows.iter().map(|&r| u128::from(r)).collect();
    let mut gates: Vec<F2Gate> = Vec::new();
    let mut num_wires = n_in;

    loop {
        // Count occurrences of every unordered pair `(i, j)` of active wires across all rows
        let mut best_pair: Option<(usize, usize)> = None;
        let mut best_count = 1usize;
        for i in 0..num_wires {
            let bi = 1u128 << i;
            for j in (i + 1)..num_wires {
                let mask = bi | (1u128 << j);
                let count = cur_rows.iter().filter(|&&r| (r & mask) == mask).count();
                if count > best_count {
                    best_count = count;
                    best_pair = Some((i, j));
                }
            }
        }
        let Some((i, j)) = best_pair else {
            break;
        };
        if num_wires >= 127 {
            break;
        }
        let new_wire = num_wires;
        num_wires += 1;
        gates.push(F2Gate { i, j });
        let pair_mask = (1u128 << i) | (1u128 << j);
        let new_bit = 1u128 << new_wire;
        for r in &mut cur_rows {
            if (*r & pair_mask) == pair_mask {
                *r = (*r & !pair_mask) | new_bit;
            }
        }
    }

    // Finish each row with remaining XORs
    let mut outs = Vec::with_capacity(cur_rows.len());
    for mut r in cur_rows {
        let mut active: Vec<usize> = Vec::new();
        let mut w = 0usize;
        while r != 0 {
            if (r & 1) != 0 {
                active.push(w);
            }
            r >>= 1;
            w += 1;
        }
        if active.is_empty() {
            // Synthesize a zero wire via `x0 ^ x0` if needed
            let z = num_wires;
            num_wires += 1;
            gates.push(F2Gate { i: 0, j: 0 });
            outs.push(z);
        } else {
            let mut acc = active[0];
            for &nxt in &active[1..] {
                let nw = num_wires;
                num_wires += 1;
                gates.push(F2Gate { i: acc, j: nxt });
                acc = nw;
            }
            outs.push(acc);
        }
    }

    F2Slp {
        n_in,
        gates,
        outs,
    }
}

/// Boyar–Peralta minimum-distance heuristic F₂-linear SLP minimizer.
/// Picks at each step the new gate `w_i ^ w_j` that minimizes total Hamming
/// distance (number of remaining XORs needed across all target rows), breaking
/// ties by maximizing the sum of squared distance reductions (Euclidean norm).
pub fn minimize_f2_slp_boyar_peralta(n_in: usize, rows: &[u64]) -> F2Slp {
    assert!(n_in <= 64);
    let mut basis: Vec<u64> = (0..n_in).map(|i| 1u64 << i).collect();
    let mut gates: Vec<F2Gate> = Vec::new();

    // Distance `dist(target, basis)`: exact minimum XORs to reach `target` from `basis`
    // (capped at popcount for speed on small/medium matrices, checking 0/1/2-gate hits exactly).
    let approx_dist = |target: u64, basis: &[u64]| -> usize {
        if target == 0 {
            return 0;
        }
        if basis.contains(&target) {
            return 0;
        }
        for i in 0..basis.len() {
            for j in (i + 1)..basis.len() {
                if (basis[i] ^ basis[j]) == target {
                    return 1;
                }
            }
        }
        // Fallback: upper bound via naive bit count
        (target.count_ones() as usize).saturating_sub(1)
    };

    let mut outs: Vec<Option<usize>> = rows
        .iter()
        .map(|&t| basis.iter().position(|&b| b == t))
        .collect();

    // Bound iterations tightly so synthesis is always fast & deterministic
    let max_gates = n_in * rows.len().max(1);
    while outs.iter().any(|o| o.is_none()) && gates.len() < max_gates {
        // First check if any unsolved target is directly reachable in 1 XOR from current basis
        let mut direct: Option<(usize, usize, usize)> = None;
        'outer: for (t_idx, &t) in rows.iter().enumerate() {
            if outs[t_idx].is_some() {
                continue;
            }
            for i in 0..basis.len() {
                for j in (i + 1)..basis.len() {
                    if (basis[i] ^ basis[j]) == t {
                        direct = Some((t_idx, i, j));
                        break 'outer;
                    }
                }
            }
        }
        if let Some((t_idx, i, j)) = direct {
            let new_idx = basis.len();
            let val = basis[i] ^ basis[j];
            basis.push(val);
            gates.push(F2Gate { i, j });
            for (k, &t) in rows.iter().enumerate() {
                if outs[k].is_none() && t == val {
                    outs[k] = Some(new_idx);
                }
            }
            let _ = t_idx;
            continue;
        }

        // Otherwise choose pair `(i, j)` maximizing total distance reduction across unsolved targets
        let mut best: Option<(usize, usize, usize, usize)> = None;
        let cur_total: usize = rows
            .iter()
            .enumerate()
            .filter(|(k, _)| outs[*k].is_none())
            .map(|(_, &t)| approx_dist(t, &basis))
            .sum();
        for i in 0..basis.len() {
            for j in (i + 1)..basis.len() {
                let cand = basis[i] ^ basis[j];
                if cand == 0 || basis.contains(&cand) {
                    continue;
                }
                basis.push(cand);
                let mut new_total = 0usize;
                let mut norm_sq = 0usize;
                for (k, &t) in rows.iter().enumerate() {
                    if outs[k].is_none() {
                        let d = approx_dist(t, &basis);
                        new_total += d;
                        norm_sq += d * d;
                    }
                }
                basis.pop();
                if new_total < cur_total {
                    let take = match best {
                        None => true,
                        Some((_, _, bt, bn)) => {
                            new_total < bt || (new_total == bt && norm_sq > bn)
                        }
                    };
                    if take {
                        best = Some((i, j, new_total, norm_sq));
                    }
                }
            }
        }

        if let Some((i, j, _, _)) = best {
            let val = basis[i] ^ basis[j];
            let new_idx = basis.len();
            basis.push(val);
            gates.push(F2Gate { i, j });
            for (k, &t) in rows.iter().enumerate() {
                if outs[k].is_none() && t == val {
                    outs[k] = Some(new_idx);
                }
            }
        } else {
            // Fallback to Paar for any remaining unsolved rows
            let paar = minimize_f2_slp_paar(n_in, rows);
            return paar;
        }
    }

    let final_outs: Vec<usize> = outs.into_iter().map(|o| o.unwrap_or(0)).collect();
    let slp = F2Slp {
        n_in,
        gates,
        outs: final_outs,
    };
    let paar = minimize_f2_slp_paar(n_in, rows);
    if slp.check_basis_against_rows(rows) && slp.gates.len() <= paar.gates.len() {
        slp
    } else {
        paar
    }
}

/// Fast Walsh–Hadamard Transform (FWHT) O(n log n) butterfly factorization.
pub fn fwht_butterfly_i64(v: &[i64]) -> Vec<i64> {
    assert!(v.len().is_power_of_two());
    let mut a = v.to_vec();
    let mut half = 1usize;
    while half < a.len() {
        let step = half * 2;
        for base in (0..a.len()).step_by(step) {
            for i in 0..half {
                let u = a[base + i];
                let w = a[base + i + half];
                a[base + i] = u.wrapping_add(w);
                a[base + i + half] = u.wrapping_sub(w);
            }
        }
        half = step;
    }
    a
}

/// Build a Method of Four Russians `2^k`-entry Gray-code differential lookup table
/// using strictly 1 XOR per table entry (`t[gray(i)] = t[gray(i-1)] ^ cols[ctz(i)]`).
pub fn build_m4r_gray_table(cols: &[u64]) -> Vec<u64> {
    let k = cols.len();
    assert!(k <= 12);
    let n = 1usize << k;
    let mut table = vec![0u64; n];
    let mut cur = 0u64;
    for i in 1..n {
        let bit = i.trailing_zeros() as usize;
        cur ^= cols[bit];
        let g = i ^ (i >> 1);
        table[g] = cur;
    }
    table
}

/// Certificate matching `WrelaSpec.RnsBasisCert`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RnsBasisCert {
    pub m1: u64,
    pub m2: u64,
    pub m3: u64,
    pub inv12: u64,
    pub inv12_3: u64,
}

impl RnsBasisCert {
    pub fn modulus(&self) -> u128 {
        u128::from(self.m1) * u128::from(self.m2) * u128::from(self.m3)
    }

    pub fn check(&self) -> bool {
        self.m1 > 1
            && self.m2 > 1
            && self.m3 > 1
            && ((u128::from(self.m1) * u128::from(self.inv12)) % u128::from(self.m2) == 1)
            && ((u128::from(self.m1) * u128::from(self.m2) * u128::from(self.inv12_3))
                % u128::from(self.m3)
                == 1)
    }

    pub fn encode(&self, x: u64) -> (u64, u64, u64) {
        (x % self.m1, x % self.m2, x % self.m3)
    }

    pub fn decode_garner(&self, r: (u64, u64, u64)) -> u64 {
        let r1 = r.0 % self.m1;
        let r2 = r.1 % self.m2;
        let r3 = r.2 % self.m3;
        let u2 = (((r2 + self.m2 - r1 % self.m2) as u128 * self.inv12 as u128) % self.m2 as u128)
            as u64;
        let x12 = r1 + self.m1 * u2;
        let u3 = (((r3 + self.m3 - x12 % self.m3) as u128 * self.inv12_3 as u128)
            % self.m3 as u128) as u64;
        (u128::from(x12) + u128::from(self.m1) * u128::from(self.m2) * u128::from(u3)) as u64
    }
}

fn mod_inv_euclid(a: u64, m: u64) -> Option<u64> {
    if m <= 1 {
        return None;
    }
    let (mut t, mut new_t) = (0i128, 1i128);
    let (mut r, mut new_r) = (m as i128, (a % m) as i128);
    while new_r != 0 {
        let q = r / new_r;
        (t, new_t) = (new_t, t - q * new_t);
        (r, new_r) = (new_r, r - q * new_r);
    }
    if r != 1 {
        return None;
    }
    if t < 0 {
        t += m as i128;
    }
    Some(t as u64)
}

/// Synthesize a certified 3-modulus coprime RNS Garner CRT basis certificate.
pub fn synth_rns_basis_3(m1: u64, m2: u64, m3: u64) -> Option<RnsBasisCert> {
    let inv12 = mod_inv_euclid(m1, m2)?;
    let m12 = ((u128::from(m1) * u128::from(m2)) % u128::from(m3)) as u64;
    let inv12_3 = mod_inv_euclid(m12, m3)?;
    let cert = RnsBasisCert {
        m1,
        m2,
        m3,
        inv12,
        inv12_3,
    };
    if cert.check() {
        Some(cert)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magic_div_and_odd_inv_synthesizers_are_exact() {
        for d in [3u64, 5, 7, 10, 13, 251, 253, 255] {
            let (m, s) = synth_magic_div_i32(16383, d).expect("magic div");
            for x in 0..=16383u64 {
                assert_eq!((x * m) >> s, x / d, "d={d} x={x}");
            }
        }
        let cert = synth_magic_div_general(10, 65536).unwrap();
        assert!(cert.check());
        assert_eq!((cert.m, cert.s), (52429, 19));

        for &a in &[3u64, 5, 7, 17, 251, 0x9e37_79b9] {
            let inv = hensel_lift_odd_inv(a, 32).unwrap();
            assert!(inv.check());
            assert_eq!((a.wrapping_mul(inv.inv)) & 0xffff_ffff, 1);
        }
        assert!(hensel_lift_odd_inv(4, 32).is_none());
    }

    #[test]
    fn rivest_poly_bijection_and_inverse_exact_over_all_u16() {
        let poly = [1u64, 3, 2, 4];
        assert!(check_rivest_poly(&poly));
        assert!(!check_rivest_poly(&[1, 3, 3]));
        for x in 0..65536u64 {
            let y = eval_poly_mod2w(&poly, 16, x);
            let x2 = rivest_inv_mod2w(&poly, 16, y).unwrap();
            assert_eq!(x2, x);
        }
    }

    #[test]
    fn boyar_peralta_and_paar_minimize_hamming_and_e8_matrices() {
        // Hamming [8,4,4] parity matrix: naive takes 4 * 2 = 8 XORs; minimized takes <= 6 XORs
        let hamming = [0b1011u64, 0b1101, 0b1110, 0b0111];
        let slp = minimize_f2_slp_boyar_peralta(4, &hamming);
        assert!(slp.check_basis_against_rows(&hamming));
        assert!(slp.gates.len() <= 6, "expected <= 6 gates, got {}", slp.gates.len());
        for x in 0..16u64 {
            let got = slp.eval_mask(x);
            let mut exp = 0u64;
            for (r, &row) in hamming.iter().enumerate() {
                if (row & x).count_ones() % 2 == 1 {
                    exp |= 1 << r;
                }
            }
            assert_eq!(got, exp);
        }

        // E8 binary generator / parity check style 8x8 linear mixing matrix
        let mix8 = [
            0b1110_0101u64,
            0b1110_1010,
            0b1101_0101,
            0b1101_1010,
            0b1011_0101,
            0b0111_1010,
            0b1111_0101,
            0b1111_1010,
        ];
        let naive_xors: usize = mix8.iter().map(|r| (r.count_ones() as usize) - 1).sum();
        let slp8 = minimize_f2_slp_paar(8, &mix8);
        assert!(slp8.check_basis_against_rows(&mix8));
        assert!(
            slp8.gates.len() < naive_xors,
            "expected Paar SLP ({}) to strictly beat naive ({naive_xors})",
            slp8.gates.len()
        );
    }

    #[test]
    fn fwht_m4r_and_rns_garner_crt_exact() {
        let v = [3i64, -1, 4, 1, -5, 9, 2, -6];
        let h = fwht_butterfly_i64(&v);
        let hh = fwht_butterfly_i64(&h);
        for (a, b) in v.iter().zip(hh.iter()) {
            assert_eq!(*b, *a * 8);
        }

        let cols = [0x13u64, 0x25, 0x49, 0x8b, 0xc3, 0xf1];
        let tbl = build_m4r_gray_table(&cols);
        for mask in 0..(1usize << cols.len()) {
            let mut expected = 0u64;
            for (j, &c) in cols.iter().enumerate() {
                if ((mask >> j) & 1) != 0 {
                    expected ^= c;
                }
            }
            assert_eq!(tbl[mask], expected);
        }

        let rns = synth_rns_basis_3(251, 253, 255).unwrap();
        assert_eq!((rns.inv12, rns.inv12_3), (126, 32));
        for &x in &[0u64, 1, 250, 251, 63503, 123_456, 16_193_264] {
            assert_eq!(rns.decode_garner(rns.encode(x)), x);
        }
    }
}
