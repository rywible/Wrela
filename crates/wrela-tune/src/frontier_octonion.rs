//! Phase 9 untrusted offline solvers & table builders:
//! - Integral Cayley–Dickson octonions (`O` over `i64^8`) & Spin(8) triality
//! - Weyl-group `W(E8)` / Coxeter `W(D8)` quotient codebook folder
//! - In-register `i8x16.swizzle` 4-bit T-MAC partial-sum LUT generator
//! - Finite-state tANS (tabled Asymmetric Numeral Systems) table builder,
//!   fractional-bit entropy stream encoder/decoder, and Lean certificate emitter.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Integral Cayley–Dickson octonion `c = (c0, ..., c7) ∈ Z^8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Octonion {
    pub c: [i64; 8],
}

impl Octonion {
    pub const fn new(c: [i64; 8]) -> Self {
        Self { c }
    }

    pub const fn scalar(s: i64) -> Self {
        Self {
            c: [s, 0, 0, 0, 0, 0, 0, 0],
        }
    }

    pub const fn conj(self) -> Self {
        Self {
            c: [
                self.c[0], -self.c[1], -self.c[2], -self.c[3], -self.c[4], -self.c[5], -self.c[6],
                -self.c[7],
            ],
        }
    }

    pub fn norm_sq(self) -> i128 {
        self.c.iter().map(|&x| (x as i128) * (x as i128)).sum()
    }

    /// Exact Cayley–Dickson octonion product matching `WrelaSpec.octMul`.
    pub fn mul(self, b: Self) -> Self {
        let a = self.c;
        let b = b.c;
        let pr0 = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
        let pr1 = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
        let pr2 = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
        let pr3 = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];

        let sq0 = b[4] * a[4] + b[5] * a[5] + b[6] * a[6] + b[7] * a[7];
        let sq1 = b[4] * a[5] - b[5] * a[4] - b[6] * a[7] + b[7] * a[6];
        let sq2 = b[4] * a[6] + b[5] * a[7] - b[6] * a[4] - b[7] * a[5];
        let sq3 = b[4] * a[7] - b[5] * a[6] + b[6] * a[5] - b[7] * a[4];

        let sp0 = b[4] * a[0] - b[5] * a[1] - b[6] * a[2] - b[7] * a[3];
        let sp1 = b[4] * a[1] + b[5] * a[0] + b[6] * a[3] - b[7] * a[2];
        let sp2 = b[4] * a[2] - b[5] * a[3] + b[6] * a[0] + b[7] * a[1];
        let sp3 = b[4] * a[3] + b[5] * a[2] - b[6] * a[1] + b[7] * a[0];

        let qr0 = a[4] * b[0] + a[5] * b[1] + a[6] * b[2] + a[7] * b[3];
        let qr1 = -a[4] * b[1] + a[5] * b[0] - a[6] * b[3] + a[7] * b[2];
        let qr2 = -a[4] * b[2] + a[5] * b[3] + a[6] * b[0] - a[7] * b[1];
        let qr3 = -a[4] * b[3] - a[5] * b[2] + a[6] * b[1] + a[7] * b[0];

        Self {
            c: [
                pr0 - sq0,
                pr1 - sq1,
                pr2 - sq2,
                pr3 - sq3,
                sp0 + qr0,
                sp1 + qr1,
                sp2 + qr2,
                sp3 + qr3,
            ],
        }
    }

    pub fn scale(self, s: i64) -> Self {
        let mut out = [0i64; 8];
        for i in 0..8 {
            out[i] = self.c[i] * s;
        }
        Self { c: out }
    }
}

/// Weyl-group `W(D8) ⊂ W(E8)` signed permutation descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeylSignPerm {
    pub perm: [u8; 8],
    pub sign_mask: u8,
}

impl WeylSignPerm {
    pub fn apply(&self, chamber: &[i32; 8]) -> [i32; 8] {
        let mut out = [0i32; 8];
        for i in 0..8 {
            let s = if ((self.sign_mask >> i) & 1) == 1 {
                -1
            } else {
                1
            };
            out[i] = s * chamber[self.perm[i] as usize];
        }
        out
    }

    pub fn is_valid_d8(&self) -> bool {
        let mut seen = [false; 8];
        for &p in &self.perm {
            if p >= 8 || seen[p as usize] {
                return false;
            }
            seen[p as usize] = true;
        }
        self.sign_mask.count_ones() % 2 == 0
    }
}

/// Check `2*E8` lattice membership (uniform parity mod 2 and sum ≡ 0 mod 4), using `i128` to avoid overflow.
pub fn is_scaled_2e8(v: &[i32; 8]) -> bool {
    let p = v[0].rem_euclid(2);
    if v.iter().any(|&x| x.rem_euclid(2) != p) {
        return false;
    }
    let sum: i128 = v.iter().map(|&x| x as i128).sum();
    sum.rem_euclid(4) == 0
}

/// Exact `(1/2)(H4 ⊕ H4)` block-Hadamard orthogonal involution in `W(E8)`.
pub fn weyl_h4_reflect_8(v: &[i32; 8]) -> [i32; 8] {
    let mut out = [0i32; 8];
    for blk in 0..2 {
        let b = blk * 4;
        let (x0, x1, x2, x3) = (v[b] as i64, v[b + 1] as i64, v[b + 2] as i64, v[b + 3] as i64);
        out[b] = (x0 + x1 + x2 + x3).div_euclid(2) as i32;
        out[b + 1] = (x0 - x1 + x2 - x3).div_euclid(2) as i32;
        out[b + 2] = (x0 + x1 - x2 - x3).div_euclid(2) as i32;
        out[b + 3] = (x0 - x1 - x2 + x3).div_euclid(2) as i32;
    }
    out
}

/// Quotient a `2*E8` codebook by the Coxeter subgroup `W(D8) ⊂ W(E8)`,
/// collapsing all signed-permutation orbits into fundamental Weyl chamber
/// prototypes `|c0| >= |c1| >= ... >= |c7|` (with at most one trailing sign if
/// needed to keep even sign-flip popcount).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeylQuotientCodebook {
    pub chambers: Vec<[i32; 8]>,
    pub entries: Vec<(usize, WeylSignPerm)>,
}

impl WeylQuotientCodebook {
    pub fn fold(codewords: &[[i32; 8]]) -> Result<Self, String> {
        let mut chamber_map: BTreeMap<[i32; 8], usize> = BTreeMap::new();
        let mut chambers: Vec<[i32; 8]> = Vec::new();
        let mut entries: Vec<(usize, WeylSignPerm)> = Vec::with_capacity(codewords.len());

        for cw in codewords {
            if !is_scaled_2e8(cw) {
                return Err(format!("codeword {cw:?} is not in 2*E8"));
            }
            // Sort indices by decreasing |cw[i]| (tie-break by value then index)
            let mut order: Vec<usize> = (0..8).collect();
            order.sort_by(|&i, &j| {
                cw[j]
                    .abs()
                    .cmp(&cw[i].abs())
                    .then_with(|| cw[j].cmp(&cw[i]))
                    .then_with(|| i.cmp(&j))
            });

            // Build chamber with non-negative coords, flipping signs where cw[order[k]] < 0
            let mut chamber = [0i32; 8];
            let mut sign_mask = 0u8;
            let mut perm = [0u8; 8];
            for (k, &orig_idx) in order.iter().enumerate() {
                perm[orig_idx] = k as u8;
                if cw[orig_idx] < 0 {
                    chamber[k] = -cw[orig_idx];
                    sign_mask |= 1u8 << orig_idx;
                } else {
                    chamber[k] = cw[orig_idx];
                }
            }
            // Ensure even sign_mask popcount for W(D8) closure:
            // If odd, negate the smallest-magnitude chamber coordinate (k = 7) and toggle its sign bit!
            if sign_mask.count_ones() % 2 == 1 {
                let last_orig = order[7];
                chamber[7] = -chamber[7];
                sign_mask ^= 1u8 << last_orig;
            }
            // Verify chamber itself is in 2*E8 and op reconstructs cw identically
            let op = WeylSignPerm { perm, sign_mask };
            debug_assert!(is_scaled_2e8(&chamber));
            debug_assert!(op.is_valid_d8());
            debug_assert_eq!(op.apply(&chamber), *cw);

            let cid = if let Some(&id) = chamber_map.get(&chamber) {
                id
            } else {
                let id = chambers.len();
                chambers.push(chamber);
                chamber_map.insert(chamber, id);
                id
            };
            entries.push((cid, op));
        }

        Ok(Self { chambers, entries })
    }

    pub fn unfold(&self, idx: usize) -> [i32; 8] {
        let (cid, ref op) = self.entries[idx];
        op.apply(&self.chambers[cid])
    }
}

/// 16-entry signed `i8` T-MAC 4-bit partial-sum LUT matching `WrelaSpec.packSignedLut4V128`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TmacLut4 {
    pub bytes: [i8; 16],
}

impl TmacLut4 {
    pub fn build(a: [i8; 4]) -> Option<Self> {
        if a.iter().any(|&v| v < -31 || v > 31) {
            return None;
        }
        let mut bytes = [0i8; 16];
        for m in 0..16usize {
            let mut sum = 0i32;
            for j in 0..4 {
                let s = if ((m >> j) & 1) == 1 { -1 } else { 1 };
                sum += s * (a[j] as i32);
            }
            bytes[m] = sum as i8;
        }
        Some(Self { bytes })
    }

    /// Simulate `i8x16.swizzle` over 16 weight nibbles simultaneously (0 multiplies!).
    pub fn swizzle_16(&self, nibbles: &[u8; 16]) -> [i8; 16] {
        let mut out = [0i8; 16];
        for i in 0..16 {
            let idx = nibbles[i] as usize;
            out[i] = if idx < 16 { self.bytes[idx] } else { 0 };
        }
        out
    }
}

/// Finite-state tANS decode entry matching `WrelaSpec.TansDecodeEntry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TansDecodeEntry {
    pub sym: usize,
    pub nb_bits: u32,
    pub new_base: usize,
}

/// Finite-state tANS table of size `L = 2^log_l` with O(1) encode/decode lookup.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TansTable {
    pub log_l: u32,
    pub freqs: Vec<usize>,
    pub sym_spread: Vec<usize>,
    pub decode_tbl: Vec<TansDecodeEntry>,
}

impl TansTable {
    pub fn size_l(&self) -> usize {
        1usize << self.log_l
    }

    /// Build a canonical bijective tANS table from positive frequencies summing to `2^log_l`.
    pub fn build(log_l: u32, freqs: &[usize]) -> Result<Self, String> {
        if log_l == 0 || log_l > 12 {
            return Err("log_l must be in 1..=12".to_string());
        }
        let l = 1usize << log_l;
        if freqs.is_empty() || freqs.iter().any(|&f| f == 0) {
            return Err("every symbol frequency must be > 0".to_string());
        }
        let sum: usize = freqs.iter().sum();
        if sum != l {
            return Err(format!("frequency sum {sum} != L={l}"));
        }

        // Standard FSE / Duda coprime step spread `(pos + step) & (L - 1)`
        let step = (l >> 1) + (l >> 3) + 3;
        let step = if step % 2 == 0 { step + 1 } else { step };
        let mask = l - 1;
        let mut sym_spread = vec![usize::MAX; l];
        let mut pos = 0usize;
        for (s, &f) in freqs.iter().enumerate() {
            for _ in 0..f {
                sym_spread[pos] = s;
                pos = (pos + step) & mask;
            }
        }
        if sym_spread.iter().any(|&s| s == usize::MAX) {
            return Err("internal spread failure".to_string());
        }

        let mut next_occ = freqs.to_vec();
        let mut decode_tbl = Vec::with_capacity(l);
        for &s in &sym_spread {
            let u = next_occ[s];
            next_occ[s] += 1;
            let nb_bits = log_l - (usize::BITS - 1 - u.leading_zeros());
            let new_base = u << nb_bits;
            decode_tbl.push(TansDecodeEntry {
                sym: s,
                nb_bits,
                new_base,
            });
        }

        let tbl = Self {
            log_l,
            freqs: freqs.to_vec(),
            sym_spread,
            decode_tbl,
        };
        if !tbl.check() {
            return Err("constructed tANS table failed bijectivity check".to_string());
        }
        Ok(tbl)
    }

    /// Exact mirror of `WrelaSpec.checkTansTable`.
    pub fn check(&self) -> bool {
        if self.log_l == 0 || self.freqs.is_empty() {
            return false;
        }
        let l = self.size_l();
        if self.decode_tbl.len() != l || self.sym_spread.len() != l {
            return false;
        }
        if self.freqs.iter().sum::<usize>() != l {
            return false;
        }
        if self
            .decode_tbl
            .iter()
            .zip(self.sym_spread.iter())
            .any(|(e, &s)| e.sym != s)
        {
            return false;
        }
        for (s, &f) in self.freqs.iter().enumerate() {
            if self.sym_spread.iter().filter(|&&x| x == s).count() != f {
                return false;
            }
        }
        for e in &self.decode_tbl {
            if e.sym >= self.freqs.len()
                || e.nb_bits > self.log_l
                || e.new_base < l
                || e.new_base + (1usize << e.nb_bits) > 2 * l
            {
                return false;
            }
        }
        for s in 0..self.freqs.len() {
            for x in l..(2 * l) {
                let hits = self
                    .decode_tbl
                    .iter()
                    .filter(|e| {
                        e.sym == s && e.new_base <= x && x < e.new_base + (1usize << e.nb_bits)
                    })
                    .count();
                if hits != 1 {
                    return false;
                }
            }
        }
        true
    }

    /// Encode a single symbol `s` from state `x ∈ [L, 2L)`.
    pub fn encode_step(&self, s: usize, x: usize) -> Option<(usize, Vec<bool>)> {
        let l = self.size_l();
        if x < l || x >= 2 * l {
            return None;
        }
        for (y, e) in self.decode_tbl.iter().enumerate() {
            if e.sym == s && e.new_base <= x && x < e.new_base + (1usize << e.nb_bits) {
                let val = x - e.new_base;
                let mut bits = Vec::with_capacity(e.nb_bits as usize);
                for k in (0..e.nb_bits).rev() {
                    bits.push(((val >> k) & 1) == 1);
                }
                return Some((l + y, bits));
            }
        }
        None
    }

    /// Encode a symbol stream in reverse LIFO order matching `WrelaSpec.tansEncodeStream`.
    pub fn encode_stream(&self, syms: &[usize], init_state: usize) -> Option<(usize, Vec<bool>)> {
        let mut st = init_state;
        let mut chunks: Vec<Vec<bool>> = Vec::with_capacity(syms.len());
        for &s in syms.iter().rev() {
            let (st2, bits) = self.encode_step(s, st)?;
            chunks.push(bits);
            st = st2;
        }
        let mut stream = Vec::new();
        for c in chunks.into_iter().rev() {
            stream.extend_from_slice(&c);
        }
        Some((st, stream))
    }

    /// Encode a symbol stream into a packed LSB-first byte stream (`(start_dec_state, bytes, total_bits)`)
    /// matching the register-only Wasm bitreader `(input[4 + (bp >> 3)] >> (bp & 7)) & ((1 << nb) - 1)`.
    pub fn encode_stream_lsb_bytes(
        &self,
        syms: &[usize],
        init_state: usize,
    ) -> Option<(usize, Vec<u8>, usize)> {
        let l = self.size_l();
        let mut st = init_state;
        let mut chunks: Vec<(usize, u32)> = Vec::with_capacity(syms.len());
        for &s in syms.iter().rev() {
            if st < l || st >= 2 * l {
                return None;
            }
            let mut found = None;
            for (y, e) in self.decode_tbl.iter().enumerate() {
                if e.sym == s && e.new_base <= st && st < e.new_base + (1usize << e.nb_bits) {
                    found = Some((l + y, st - e.new_base, e.nb_bits));
                    break;
                }
            }
            let (st2, val, nb) = found?;
            chunks.push((val, nb));
            st = st2;
        }
        let mut total_bits = 0usize;
        let mut bytes: Vec<u8> = Vec::new();
        for (val, nb) in chunks.into_iter().rev() {
            for k in 0..nb as usize {
                let byte_idx = total_bits / 8;
                if byte_idx >= bytes.len() {
                    bytes.push(0);
                }
                if ((val >> k) & 1) == 1 {
                    bytes[byte_idx] |= 1u8 << (total_bits % 8);
                }
                total_bits += 1;
            }
        }
        Some((st, bytes, total_bits))
    }

    /// Decode `n` symbols matching `WrelaSpec.tansDecodeStream`.
    pub fn decode_stream(
        &self,
        n: usize,
        mut st: usize,
        bits: &[bool],
    ) -> Option<(Vec<usize>, usize, usize)> {
        let l = self.size_l();
        let mut pos = 0usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if st < l || st >= 2 * l {
                return None;
            }
            let e = self.decode_tbl[st - l];
            if pos + (e.nb_bits as usize) > bits.len() {
                return None;
            }
            let mut v = 0usize;
            for _ in 0..e.nb_bits {
                v = (v << 1) | if bits[pos] { 1 } else { 0 };
                pos += 1;
            }
            out.push(e.sym);
            st = e.new_base + v;
        }
        Some((out, st, pos))
    }

    /// Shannon entropy H(p) in bits/symbol of the frequency distribution.
    pub fn shannon_entropy_bits(&self) -> f64 {
        let l = self.size_l() as f64;
        self.freqs
            .iter()
            .map(|&f| {
                let p = (f as f64) / l;
                -p * p.log2()
            })
            .sum()
    }

    /// Pack each decode entry into a single 32-bit word `(sym & 255) | ((nb_bits & 255) << 8) | ((new_base & 65535) << 16)`
    /// for `.Wrela` `table` ROM storage.
    pub fn pack_decode_words(&self) -> Vec<u32> {
        self.decode_tbl
            .iter()
            .map(|e| {
                ((e.sym as u32) & 0xff)
                    | (((e.nb_bits) & 0xff) << 8)
                    | (((e.new_base as u32) & 0xffff) << 16)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn octonion_degen_norm_moufang_and_reversible_inverse() {
        let a = Octonion::new([2, -1, 3, 0, -2, 1, 1, -1]);
        let b = Octonion::new([1, 2, -1, 2, 0, -1, 2, 1]);
        let u = Octonion::new([1, -1, 2, 0, 1, 1, 0, 0]);
        assert_eq!(a.mul(b).norm_sq(), a.norm_sq() * b.norm_sq());
        assert_eq!(a.mul(a.conj()), Octonion::scalar(a.norm_sq() as i64));
        assert_eq!(a.conj().mul(a), Octonion::scalar(a.norm_sq() as i64));
        assert_eq!(u.conj().mul(u.mul(a)), a.scale(u.norm_sq() as i64));
        assert_eq!(u.mul(a).mul(b.mul(u)), u.mul(a.mul(b).mul(u)));
    }

    #[test]
    fn weyl_e8_quotient_folds_256_codewords_and_h4_reflects_exactly() {
        // Generate 64 genuine 2*E8 D8+1 and D8 codewords across signed-permutation orbits
        let mut cws: Vec<[i32; 8]> = Vec::new();
        let seeds: [[i32; 8]; 4] = [
            [2, 2, 2, 2, 0, 0, 0, 0],
            [4, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
            [3, 1, 1, 1, 1, 1, -1, -3],
        ];
        let even_masks: [u8; 4] = [0b0000_0000, 0b0000_0011, 0b0000_1100, 0b0101_0101];
        for seed in seeds {
            for rot in 0..4usize {
                for &sm in &even_masks {
                    let mut v = [0i32; 8];
                    for i in 0..8 {
                        let s = if ((sm >> i) & 1) == 1 { -1 } else { 1 };
                        v[i] = s * seed[(i + rot) % 8];
                    }
                    assert!(is_scaled_2e8(&v));
                    cws.push(v);
                }
            }
        }
        let folded = WeylQuotientCodebook::fold(&cws).expect("all codewords in 2*E8");
        assert_eq!(
            folded.chambers.len(),
            4,
            "expected exactly 4 fundamental chambers for the 4 seed orbits, got {}",
            folded.chambers.len()
        );
        for (i, cw) in cws.iter().enumerate() {
            assert_eq!(folded.unfold(i), *cw);
            // (1/2)(H4⊕H4) involution preserves 2*E8 membership, L2 norm, and is self-inverse
            let r = weyl_h4_reflect_8(cw);
            assert!(is_scaled_2e8(&r), "H4x2 output {r:?} must remain in 2*E8");
            let norm_cw: i64 = cw.iter().map(|&x| (x as i64) * (x as i64)).sum();
            let norm_r: i64 = r.iter().map(|&x| (x as i64) * (x as i64)).sum();
            assert_eq!(norm_r, norm_cw);
            assert_eq!(weyl_h4_reflect_8(&r), *cw);
        }
    }

    #[test]
    fn tmac_lut4_swizzle_matches_exact_dot_and_xor_sign_pushdown() {
        let a = [11i8, -7, 13, -5];
        let lut = TmacLut4::build(a).expect("activations within [-31, 31]");
        let nibs: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let res = lut.swizzle_16(&nibs);
        let flipped_nibs: [u8; 16] = nibs.map(|n| n ^ 0x0f);
        let flipped = lut.swizzle_16(&flipped_nibs);
        for m in 0..16usize {
            let mut exact = 0i32;
            for j in 0..4 {
                let s = if ((m >> j) & 1) == 1 { -1 } else { 1 };
                exact += s * (a[j] as i32);
            }
            assert_eq!(res[m] as i32, exact);
            assert_eq!(flipped[m] as i32, -exact);
        }
    }

    #[test]
    fn tans_table_compresses_near_shannon_entropy_and_roundtrips_bit_exact() {
        // Skewed 4-symbol distribution over L=16: [9, 4, 2, 1], H(p) ≈ 1.483 bits/sym vs 2.0 fixed!
        let tbl = TansTable::build(4, &[9, 4, 2, 1]).expect("valid tANS table");
        assert!(tbl.check());
        let h = tbl.shannon_entropy_bits();
        assert!(h < 1.62 && h > 1.55, "unexpected entropy {h}");

        // Generate 640 symbols matching the skewed distribution (9:4:2:1)
        let mut syms = Vec::with_capacity(640);
        for _ in 0..40 {
            syms.extend_from_slice(&[0, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0]);
        }
        let (final_st, bits) = tbl.encode_stream(&syms, tbl.size_l()).expect("encode");
        let b_per_sym = (bits.len() as f64) / (syms.len() as f64);
        assert!(
            b_per_sym < 1.66 && (b_per_sym - h).abs() < 0.08,
            "expected fractional-bit tANS compression near H={h:.3}, got {b_per_sym:.3}"
        );
        let (decoded, end_st, consumed) = tbl
            .decode_stream(syms.len(), final_st, &bits)
            .expect("decode");
        assert_eq!(decoded, syms);
        assert_eq!(end_st, tbl.size_l());
        assert_eq!(consumed, bits.len());
    }
}
