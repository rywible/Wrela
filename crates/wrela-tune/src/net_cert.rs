//! Phase 16 Untrusted Certificate Builder: Certified Octonion–Ramanujan Networks,
//! O(1) Reversible Credit Assignment, and Certified E8 Robustness (`RobustnessCert`).
//!
//! Synthesizes:
//! 1. Unit-norm integral octonion layer weights (`norm_sq == 1`, all 16 signed basis units
//!    `±1, ±e_1..±e_7`),
//! 2. Exact rational Cholesky `LDL^T` Ramanujan spectral-gap certificates over `C_8(1, 2)`
//!    (reusing `superopt::synthesize_ramanujan_ldlt_cert`),
//! 3. Per-region `RobustnessCert` records (E8 dual-coset cliff margin `m = d1_lb - d0_ub`,
//!    Lipschitz upper bound `k_lip`, certified `DefectM` ball radius `eps_radius`),
//!    mirroring Lean `WrelaSpec.VerifiedNet.checkRobustnessCert`.
//!
//! 100% syntax-blind and semantics-blind on `.Wrela` source.

use crate::frontier_octonion::Octonion;
use crate::superopt::{build_circulant_adj, synthesize_ramanujan_ldlt_cert, RamanujanSpecCert};

/// 8D integer vector mirroring Lean `WrelaSpec.Vec8`.
pub type Vec8 = [i64; 8];

/// Exact integer squared Euclidean distance in `Z^8`.
pub fn dist2_vec8(a: &Vec8, b: &Vec8) -> i128 {
    let mut s = 0i128;
    for i in 0..8 {
        let d = (a[i] as i128) - (b[i] as i128);
        s += d * d;
    }
    s
}

/// Exact squared Euclidean norm in `Z^8`.
pub fn norm_sq_vec8(a: &Vec8) -> i128 {
    let mut s = 0i128;
    for i in 0..8 {
        let v = a[i] as i128;
        s += v * v;
    }
    s
}

/// Integer floor square root of a non-negative `i128`.
pub fn isqrt_floor(n: i128) -> u64 {
    if n <= 0 {
        return 0;
    }
    let mut x = (n as f64).sqrt() as u64;
    while ((x as i128) + 1) * ((x as i128) + 1) <= n {
        x += 1;
    }
    while (x as i128) * (x as i128) > n {
        x -= 1;
    }
    x
}

/// Integer ceiling square root of a non-negative `i128`.
pub fn isqrt_ceil(n: i128) -> u64 {
    if n <= 0 {
        return 0;
    }
    let f = isqrt_floor(n);
    if (f as i128) * (f as i128) == n {
        f
    } else {
        f + 1
    }
}

/// Check `2 * E8` lattice membership (`all even` or `all odd`, sum divisible by 4).
pub fn is_in_2e8(v: &Vec8) -> bool {
    let p0 = v[0].rem_euclid(2);
    let mut sum = 0i64;
    for &c in v {
        if c.rem_euclid(2) != p0 {
            return false;
        }
        sum += c;
    }
    sum.rem_euclid(4) == 0
}

/// Deterministic nearest-neighbor snap over a non-empty E8 codebook,
/// mirroring Lean `WrelaSpec.snapE8Codebook`.
pub fn snap_e8_codebook(codebook: &[Vec8], y: &Vec8) -> Vec8 {
    if codebook.is_empty() {
        return [0; 8];
    }
    let mut best = codebook[0];
    let mut best_d = dist2_vec8(y, &best);
    for c in &codebook[1..] {
        let d = dist2_vec8(y, c);
        if d < best_d {
            best = *c;
            best_d = d;
        }
    }
    best
}

/// Synthesize `num_layers` unit-norm integral octonion weights (`norm_sq == 1`),
/// cycling deterministically over the 16 signed octonion basis units `±1, ±e_1..±e_7`.
pub fn synthesize_unit_octonion_weights(num_layers: usize, seed: u64) -> Vec<Octonion> {
    let mut out = Vec::with_capacity(num_layers);
    let mut rng = seed ^ 0x9e37_79b9_7f4a_7c15;
    for l in 0..num_layers {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let idx = (((rng >> 32) as usize) + l) % 8;
        let sign = if ((rng >> 40) & 1) == 0 { 1i64 } else { -1i64 };
        let mut c = [0i64; 8];
        c[idx] = sign;
        let oct = Octonion { c };
        debug_assert_eq!(oct.norm_sq(), 1);
        out.push(oct);
    }
    out
}

/// One reversible Octonion–Ramanujan layer mirroring Lean `WrelaSpec.OctRamanujanLayer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OctRamanujanLayer {
    pub oct_weight: Octonion,
    pub adj: Vec<Vec<i64>>,
    pub bias_p: Octonion,
    pub bias_q: Octonion,
}

fn apply_stencil(adj: &[Vec<i64>], o: Octonion) -> Octonion {
    let mut c = [0i64; 8];
    for (i, row) in adj.iter().take(8).enumerate() {
        let mut s = 0i64;
        for (j, &a) in row.iter().take(8).enumerate() {
            s += a * o.c[j];
        }
        c[i] = s;
    }
    Octonion { c }
}

fn oct_add(a: Octonion, b: Octonion) -> Octonion {
    Octonion {
        c: core::array::from_fn(|i| a.c[i] + b.c[i]),
    }
}

fn oct_sub(a: Octonion, b: Octonion) -> Octonion {
    Octonion {
        c: core::array::from_fn(|i| a.c[i] - b.c[i]),
    }
}

fn oct_conj(a: Octonion) -> Octonion {
    Octonion {
        c: [
            a.c[0], -a.c[1], -a.c[2], -a.c[3], -a.c[4], -a.c[5], -a.c[6], -a.c[7],
        ],
    }
}

impl OctRamanujanLayer {
    pub fn fwd(&self, state: (Octonion, Octonion)) -> (Octonion, Octonion) {
        let q1 = self.oct_weight.mul(state.0);
        let p1 = oct_add(state.1, oct_add(apply_stencil(&self.adj, q1), self.bias_p));
        let q2 = oct_add(q1, oct_add(apply_stencil(&self.adj, p1), self.bias_q));
        (q2, p1)
    }

    pub fn inv(&self, state: (Octonion, Octonion)) -> (Octonion, Octonion) {
        let q1 = oct_sub(state.0, oct_add(apply_stencil(&self.adj, state.1), self.bias_q));
        let p0 = oct_sub(state.1, oct_add(apply_stencil(&self.adj, q1), self.bias_p));
        let q0 = oct_conj(self.oct_weight).mul(q1);
        (q0, p0)
    }
}

/// Certified E8 dual-coset robustness record mirroring Lean `WrelaSpec.RobustnessCert`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RobustnessCert {
    pub codebook: Vec<Vec8>,
    pub center_input: Vec8,
    pub center_out: Vec8,
    pub center_codeword: Vec8,
    pub d0_ub: u64,
    pub d1_lb: u64,
    pub k_lip: u64,
    pub eps_radius: u64,
}

impl RobustnessCert {
    /// Mirror of Lean `WrelaSpec.checkRobustnessCert`.
    pub fn check(&self) -> bool {
        if !self.codebook.contains(&self.center_codeword) {
            return false;
        }
        let d0_sq = (self.d0_ub as i128) * (self.d0_ub as i128);
        if dist2_vec8(&self.center_out, &self.center_codeword) > d0_sq {
            return false;
        }
        let d1_sq = (self.d1_lb as i128) * (self.d1_lb as i128);
        for c in &self.codebook {
            if *c != self.center_codeword && dist2_vec8(&self.center_out, c) < d1_sq {
                return false;
            }
        }
        if self.d0_ub >= self.d1_lb {
            return false;
        }
        let margin = self.d1_lb - self.d0_ub;
        (2u128 * (self.k_lip as u128) * (self.eps_radius as u128)) < (margin as u128)
    }
}

/// Synthesize a certified `RobustnessCert` for a center `(center_input, center_out)` over
/// an E8 `codebook` with Lipschitz upper bound `k_lip`.
pub fn synthesize_robustness_cert(
    codebook: Vec<Vec8>,
    center_input: Vec8,
    center_out: Vec8,
    k_lip: u64,
) -> Option<RobustnessCert> {
    if codebook.len() < 2 || k_lip == 0 {
        return None;
    }
    let center_codeword = snap_e8_codebook(&codebook, &center_out);
    let d0_sq = dist2_vec8(&center_out, &center_codeword);
    let d0_ub = isqrt_ceil(d0_sq);

    let mut min_other_sq = i128::MAX;
    for c in &codebook {
        if *c != center_codeword {
            min_other_sq = min_other_sq.min(dist2_vec8(&center_out, c));
        }
    }
    let d1_lb = isqrt_floor(min_other_sq);
    if d1_lb <= d0_ub {
        return None;
    }
    let margin = d1_lb - d0_ub;
    let denom = 2 * k_lip;
    let eps_radius = if margin > 1 { (margin - 1) / denom } else { 0 };
    let cert = RobustnessCert {
        codebook,
        center_input,
        center_out,
        center_codeword,
        d0_ub,
        d1_lb,
        k_lip,
        eps_radius,
    };
    if cert.check() {
        Some(cert)
    } else {
        None
    }
}

/// Build a certified 16-layer Octonion–Ramanujan stack backed by a verified `C_8(1, 2)`
/// Ramanujan `LDL^T` spectral-gap certificate!
pub fn build_certified_16layer_stack(seed: u64) -> Option<(Vec<OctRamanujanLayer>, RamanujanSpecCert)> {
    let adj = build_circulant_adj(8, &[1, 2]);
    let ram_cert = synthesize_ramanujan_ldlt_cert(&adj, 4, 4)?;
    if !ram_cert.check() {
        return None;
    }
    let weights = synthesize_unit_octonion_weights(16, seed);
    let mut layers = Vec::with_capacity(16);
    for (l, w) in weights.into_iter().enumerate() {
        let k = (l as i64 % 3) - 1;
        layers.push(OctRamanujanLayer {
            oct_weight: w,
            adj: adj.clone(),
            bias_p: Octonion {
                c: [k, -k, 1, 0, k, 0, -1, k],
            },
            bias_q: Octonion {
                c: [0, k, -1, k, 0, -k, 1, 0],
            },
        });
    }
    Some((layers, ram_cert))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certified_16layer_oct_ramanujan_reconstructs_all_activations_o1() {
        let (layers, ram_cert) =
            build_certified_16layer_stack(0x1616_cafe_babe).expect("16-layer stack builds");
        assert_eq!(layers.len(), 16);
        assert!(ram_cert.check());

        let init = (
            Octonion {
                c: [3, -2, 5, 1, -4, 2, 0, 6],
            },
            Octonion {
                c: [-1, 4, -3, 2, 5, -2, 1, -3],
            },
        );
        // Forward pass recording ground-truth activations
        let mut fwd_acts = Vec::with_capacity(17);
        let mut cur = init;
        fwd_acts.push(cur);
        for l in &layers {
            cur = l.fwd(cur);
            fwd_acts.push(cur);
        }

        // O(1)-memory backward recovery holding ONLY `cur` (zero tape!)
        let mut rec_rev = Vec::with_capacity(17);
        rec_rev.push(cur);
        for l in layers.iter().rev() {
            cur = l.inv(cur);
            rec_rev.push(cur);
        }
        rec_rev.reverse();
        assert_eq!(rec_rev, fwd_acts);
    }

    #[test]
    fn robustness_cert_verifies_100pct_ball_invariance_over_10k_perturbations_and_rejects_overclaim() {
        let codebook: Vec<Vec8> = vec![
            [0, 0, 0, 0, 0, 0, 0, 0],
            [20, 20, 0, 0, 0, 0, 0, 0],
            [0, 0, 20, 20, 0, 0, 0, 0],
            [0, 0, 0, 0, 20, 20, 0, 0],
            [0, 0, 0, 0, 0, 0, 20, 20],
        ];
        assert!(codebook.iter().all(is_in_2e8));

        let center_in: Vec8 = [1, 0, 0, 0, 0, 0, 0, 0];
        let map_2lip = |v: &Vec8| -> Vec8 { core::array::from_fn(|i| 2 * v[i]) };
        let center_out = map_2lip(&center_in);

        let cert = synthesize_robustness_cert(codebook.clone(), center_in, center_out, 2)
            .expect("valid robustness cert");
        assert!(cert.check());
        assert_eq!(cert.eps_radius, 5);

        // Negative mutant: overclaimed radius rejected
        let mut bad = cert.clone();
        bad.eps_radius += 1;
        assert!(!bad.check());

        // Verify 10,000 pseudorandom perturbations inside the certified ball achieve 100% (>= 99%) invariance!
        let mut rng: u64 = 0xdead_beef_1616_0001;
        let r2 = (cert.eps_radius as i128) * (cert.eps_radius as i128);
        let mut invariant_hits = 0usize;
        for _ in 0..10_000 {
            let mut d = [0i64; 8];
            let mut rem = r2;
            for i in 0..8 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let max_c = isqrt_floor(rem) as i64;
                if max_c > 0 {
                    let span = (2 * max_c + 1) as u64;
                    let val = -max_c + (rng % span) as i64;
                    d[i] = val;
                    rem -= (val as i128) * (val as i128);
                }
            }
            assert!(norm_sq_vec8(&d) <= r2);
            let pert_in: Vec8 = core::array::from_fn(|i| center_in[i] + d[i]);
            let snapped = snap_e8_codebook(&codebook, &map_2lip(&pert_in));
            if snapped == cert.center_codeword {
                invariant_hits += 1;
            }
        }
        assert_eq!(invariant_hits, 10_000);
    }
}
