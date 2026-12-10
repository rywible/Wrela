//! Quantization primitives for `wrela-train`:
//!   - `QuantMode::Fp32`    (32.0 bits/elem — clean standard baseline)
//!   - `QuantMode::Ternary` (1.585 bits/elem — AbsMean `{-1, 0, +1}` with per-row scale)
//!   - `QuantMode::WF4`     (0.6875 bits/elem — legacy 11-bit codebook over 16-element blocks)
//!   - `QuantMode::E8S`     (1.0 bits/elem — 256 byte codes: 240 roots of `2E8` + 16 zero/axis
//!                           vectors in `{-2,-1,0,+1,+2}`, O(8) Hadamard-rotated encoder)
//!   - `QuantMode::E8P`     (2.0 bits/elem — QuIP#-style 16-bit code: 8-bit `abs_grid` index +
//!                           7 sign bits + 1 coset/parity bit, exact O(8) Conway-Sloane decoder)

use std::collections::HashMap;
use std::sync::OnceLock;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantMode {
    Fp32,
    Ternary,
    WF4,
    E8S,
    E8P,
}

impl QuantMode {
    pub fn bits_per_elem(&self) -> f32 {
        match self {
            QuantMode::Fp32 => 32.0,
            QuantMode::Ternary => 1.585,
            QuantMode::WF4 => 11.0 / 16.0, // 0.6875 b/e
            QuantMode::E8S => 1.0,         // 8 bits / 8 elems
            QuantMode::E8P => 2.0,         // 16 bits / 8 elems
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            QuantMode::Fp32 => "FP32 (32.0 b/e)",
            QuantMode::Ternary => "Ternary (1.58 b/e)",
            QuantMode::WF4 => "W(F4) (0.6875 b/e)",
            QuantMode::E8S => "E8S (1.0 b/e)",
            QuantMode::E8P => "E8P (2.0 b/e)",
        }
    }
}

/// Exact normalized 8-point Walsh-Hadamard Transform (`H_8 / sqrt(8)`, orthogonal & self-inverse).
#[inline]
pub fn fwht8_f32(x: [f32; 8]) -> [f32; 8] {
    let a0 = x[0] + x[1]; let a1 = x[0] - x[1];
    let a2 = x[2] + x[3]; let a3 = x[2] - x[3];
    let a4 = x[4] + x[5]; let a5 = x[4] - x[5];
    let a6 = x[6] + x[7]; let a7 = x[6] - x[7];

    let b0 = a0 + a2; let b1 = a1 + a3; let b2 = a0 - a2; let b3 = a1 - a3;
    let b4 = a4 + a6; let b5 = a5 + a7; let b6 = a4 - a6; let b7 = a5 - a7;

    let inv_sqrt8 = 0.353_553_38_f32; // 1 / sqrt(8)
    [
        (b0 + b4) * inv_sqrt8,
        (b1 + b5) * inv_sqrt8,
        (b2 + b6) * inv_sqrt8,
        (b3 + b7) * inv_sqrt8,
        (b0 - b4) * inv_sqrt8,
        (b1 - b5) * inv_sqrt8,
        (b2 - b6) * inv_sqrt8,
        (b3 - b7) * inv_sqrt8,
    ]
}

/// Pure-integer unnormalized 8-point Walsh-Hadamard Transform (`H_8^2 = 8 I_8`).
/// Obeys `(fwht8_i32(w) · fwht8_i32(x)) >> 3 == (w · x)` with zero floats and zero error.
#[inline]
pub fn fwht8_i32(x: [i32; 8]) -> [i32; 8] {
    let a0 = x[0].wrapping_add(x[1]); let a1 = x[0].wrapping_sub(x[1]);
    let a2 = x[2].wrapping_add(x[3]); let a3 = x[2].wrapping_sub(x[3]);
    let a4 = x[4].wrapping_add(x[5]); let a5 = x[4].wrapping_sub(x[5]);
    let a6 = x[6].wrapping_add(x[7]); let a7 = x[6].wrapping_sub(x[7]);

    let b0 = a0.wrapping_add(a2); let b1 = a1.wrapping_add(a3);
    let b2 = a0.wrapping_sub(a2); let b3 = a1.wrapping_sub(a3);
    let b4 = a4.wrapping_add(a6); let b5 = a5.wrapping_add(a7);
    let b6 = a4.wrapping_sub(a6); let b7 = a5.wrapping_sub(a7);

    [
        b0.wrapping_add(b4),
        b1.wrapping_add(b5),
        b2.wrapping_add(b6),
        b3.wrapping_add(b7),
        b0.wrapping_sub(b4),
        b1.wrapping_sub(b5),
        b2.wrapping_sub(b6),
        b3.wrapping_sub(b7),
    ]
}

/// Overflow-guarded `i16` 8-point FWHT8: returns `Err` if any lane exceeds `[-4096, 4095]`
/// (since 3 butterfly stages amplify peak magnitude up to 8x = 3 bits).
pub fn fwht8_i16_checked(x: [i16; 8]) -> Result<[i16; 8], String> {
    for (i, &v) in x.iter().enumerate() {
        if v < -4096 || v > 4095 {
            return Err(format!(
                "fwht8_i16_checked overflow guard: lane {i} value {v} outside safe [-4096, 4095]"
            ));
        }
    }
    let wide = fwht8_i32(x.map(|v| v as i32));
    Ok(wide.map(|v| v as i16))
}

/// Exact O(8) Conway-Sloane (1982) nearest-point decoder for the 8D E8 lattice (`E8 = D8 ∪ (D8 + 1/2)`).
/// Returns exact integer coordinates in the scaled pure-integer lattice `2*E8`:
///   - all 8 entries share the same parity mod 2, and
///   - `sum(out) % 4 == 0`.
/// Non-finite inputs return `[0; 8]`; extreme inputs are clamped to `[-1e8, 1e8]` to prevent `i32` overflow.
pub fn decode_e8_nearest(x: [f32; 8]) -> [i32; 8] {
    if !x.iter().all(|v| v.is_finite()) {
        return [0; 8];
    }
    let xc = x.map(|v| v.clamp(-1.0e8, 1.0e8));

    // Coset 0: nearest point in D8 (integer coords with even sum)
    let mut f0 = [0i32; 8];
    let mut sum0 = 0i64;
    let mut worst0 = 0usize;
    let mut worst_err0 = -1.0f32;
    for i in 0..8 {
        let r = xc[i].round();
        f0[i] = r as i32;
        sum0 += f0[i] as i64;
        let err = (xc[i] - r).abs();
        if err > worst_err0 {
            worst_err0 = err;
            worst0 = i;
        }
    }
    if (sum0 & 1) != 0 {
        if xc[worst0] >= f0[worst0] as f32 {
            f0[worst0] += 1;
        } else {
            f0[worst0] -= 1;
        }
    }
    let mut d0 = 0.0f64;
    for i in 0..8 {
        let diff = xc[i] as f64 - f0[i] as f64;
        d0 += diff * diff;
    }

    // Coset 1: nearest point in D8 + (1/2) * 1
    let mut g = [0i32; 8];
    let mut sum1 = 0i64;
    let mut worst1 = 0usize;
    let mut worst_err1 = -1.0f32;
    for i in 0..8 {
        let yi = xc[i] - 0.5;
        let r = yi.round();
        g[i] = r as i32;
        sum1 += g[i] as i64;
        let err = (yi - r).abs();
        if err > worst_err1 {
            worst_err1 = err;
            worst1 = i;
        }
    }
    if (sum1 & 1) != 0 {
        if (xc[worst1] - 0.5) >= g[worst1] as f32 {
            g[worst1] += 1;
        } else {
            g[worst1] -= 1;
        }
    }
    let mut d1 = 0.0f64;
    for i in 0..8 {
        let diff = xc[i] as f64 - (g[i] as f64 + 0.5);
        d1 += diff * diff;
    }

    if d0 <= d1 {
        f0.map(|v| v * 2)
    } else {
        g.map(|v| v * 2 + 1)
    }
}

/// Checks the exact pure-integer `2*E8` lattice membership invariant (overflow-safe via `i64` sum).
pub fn is_valid_2e8(v: [i32; 8]) -> bool {
    let p = (v[0] as i64).rem_euclid(2);
    let mut sum = 0i64;
    for &x in &v {
        if (x as i64).rem_euclid(2) != p {
            return false;
        }
        sum += x as i64;
    }
    sum.rem_euclid(4) == 0
}

/// `E8S` codebook (1.0 bit/elem, `u8` index):
///   - Codes `0..112`: 112 integer roots of `2*E8`: `(±2, ±2, 0^6)`
///   - Codes `112..240`: 128 half-integer roots of `2*E8`: `(±1)^8` with even count of `-1`
///   - Codes `240..256`: zero vector `[0; 8]` (100% `2*E8`-valid & W(E8) sign-symmetric!).
pub struct E8SCodebook {
    pub atoms: [[i8; 8]; 256],
    pub lookup: HashMap<[i8; 8], u8>,
}

pub fn e8s_codebook() -> &'static E8SCodebook {
    static CB: OnceLock<E8SCodebook> = OnceLock::new();
    CB.get_or_init(|| {
        let mut atoms = [[0i8; 8]; 256];
        let mut idx = 0usize;
        // 112 integer roots: (±2, ±2, 0^6)
        for i in 0..8 {
            for j in (i + 1)..8 {
                for &si in &[-2i8, 2] {
                    for &sj in &[-2i8, 2] {
                        let mut v = [0i8; 8];
                        v[i] = si;
                        v[j] = sj;
                        atoms[idx] = v;
                        idx += 1;
                    }
                }
            }
        }
        debug_assert_eq!(idx, 112);
        // 128 half-integer roots: (±1)^8 with even number of negative signs
        for mask in 0u16..256 {
            if (mask.count_ones() & 1) == 0 {
                let mut v = [0i8; 8];
                for i in 0..8 {
                    v[i] = if ((mask >> i) & 1) != 0 { -1 } else { 1 };
                }
                atoms[idx] = v;
                idx += 1;
            }
        }
        debug_assert_eq!(idx, 240);
        // Slots 240..256: zero vector `[0; 8]` so every single codeword is strictly valid in `2*E8`
        // and preserves exact `W(E8)` sign symmetry (`encode(-x) == -encode(x)`).
        while idx < 256 {
            atoms[idx] = [0i8; 8];
            idx += 1;
        }
        let mut lookup = HashMap::with_capacity(241);
        for (k, &a) in atoms.iter().enumerate() {
            lookup.entry(a).or_insert(k as u8);
        }
        E8SCodebook { atoms, lookup }
    })
}

/// Exact O(8) nearest-codeword encoder for `E8S` (checks optimal integer root, optimal half-integer
/// root, and zero codeword directly in O(8) operations without scanning 256 entries!).
pub fn encode_e8s_block(x: [f32; 8]) -> (u8, [i8; 8]) {
    let cb = e8s_codebook();
    if !x.iter().all(|v| v.is_finite()) {
        return (240, [0; 8]);
    }

    // Candidate 1: best of 112 integer roots (±2 on top-2 magnitude coords)
    let (mut i1, mut i2) = (0usize, 1usize);
    if x[i2].abs() > x[i1].abs() {
        std::mem::swap(&mut i1, &mut i2);
    }
    for i in 2..8 {
        let a = x[i].abs();
        if a > x[i1].abs() {
            i2 = i1;
            i1 = i;
        } else if a > x[i2].abs() {
            i2 = i;
        }
    }
    let mut c_int = [0i8; 8];
    c_int[i1] = if x[i1] >= 0.0 { 2 } else { -2 };
    c_int[i2] = if x[i2] >= 0.0 { 2 } else { -2 };

    // Candidate 2: best of 128 half-integer roots (±1)^8 with even # of -1
    let mut c_half = [1i8; 8];
    let mut negs = 0u32;
    let mut min_i = 0usize;
    let mut min_a = f32::INFINITY;
    for i in 0..8 {
        if x[i] < 0.0 {
            c_half[i] = -1;
            negs += 1;
        }
        let a = x[i].abs();
        if a < min_a {
            min_a = a;
            min_i = i;
        }
    }
    if (negs & 1) != 0 {
        c_half[min_i] = -c_half[min_i];
    }

    // Candidate 3: zero vector
    let c_zero = [0i8; 8];

    let dist2 = |c: &[i8; 8]| -> f32 {
        let mut s = 0.0f32;
        for i in 0..8 {
            let d = x[i] - c[i] as f32;
            s += d * d;
        }
        s
    };

    let mut best = c_int;
    let mut best_d = dist2(&c_int);
    let d_half = dist2(&c_half);
    if d_half < best_d {
        best = c_half;
        best_d = d_half;
    }
    let d_zero = dist2(&c_zero);
    if d_zero < best_d {
        best = c_zero;
    }
    let code = *cb.lookup.get(&best).unwrap_or(&240);
    (code, cb.atoms[code as usize])
}

/// `E8P` codebook (2.0 bits/elem, `u16` code, QuIP# design):
///   - `abs_grid`: 256 non-negative 8D magnitude patterns (128 even-coset in `{0,2,4,6}`, 128 odd-coset in `{1,3,5}`)
///   - Packed `u16`: bits `0..8` = `abs_idx` (0..255), bits `8..15` = 7 sign bits (lanes 0..6),
///     bit `15` = parity/sign flip for lane 7 (derived from `2*E8` sum % 4 == 0 when coset matches).
pub struct E8PCodebook {
    /// 256 positive magnitude vectors in `2*E8` (sorted by L2 norm; indices 0..128 even, 128..256 odd).
    pub abs_grid: [[u8; 8]; 256],
    pub lookup: HashMap<[u8; 8], u8>,
}

pub fn e8p_codebook() -> &'static E8PCodebook {
    static CB: OnceLock<E8PCodebook> = OnceLock::new();
    CB.get_or_init(|| {
        // Generate lowest-norm non-negative 8D magnitude shells for even coset ({0,2,4}) and odd coset ({1,3,5})
        let mut even_cands: Vec<(u32, [u8; 8])> = Vec::new();
        // Zero + 2-coord {2,2} (28) + 4-coord {2,2,2,2} (70) + 1-coord {4} (8) + 2-coord {4,2} subset
        even_cands.push((0, [0; 8]));
        for i in 0..8 {
            let mut v = [0u8; 8];
            v[i] = 4;
            even_cands.push((16, v));
        }
        for i in 0..8 {
            for j in (i + 1)..8 {
                let mut v = [0u8; 8];
                v[i] = 2;
                v[j] = 2;
                even_cands.push((8, v));
            }
        }
        for a in 0..8 {
            for b in (a + 1)..8 {
                for c in (b + 1)..8 {
                    for d in (c + 1)..8 {
                        let mut v = [0u8; 8];
                        v[a] = 2; v[b] = 2; v[c] = 2; v[d] = 2;
                        even_cands.push((16, v));
                    }
                }
            }
        }
        // Fill remaining even slots up to 128 with 6-coord {2^6} (28)
        for i in 0..8 {
            for j in (i + 1)..8 {
                let mut v = [2u8; 8];
                v[i] = 0;
                v[j] = 0;
                even_cands.push((24, v));
            }
        }
        even_cands.sort_by_key(|&(n2, v)| (n2, v));
        even_cands.dedup_by_key(|x| x.1);
        even_cands.truncate(128);

        let mut odd_cands: Vec<(u32, [u8; 8])> = Vec::new();
        // {1^8} (1) + 1-coord 3 (8) + 2-coord 3 (28) + 3-coord 3 (56) + 4-coord 3 subset (35) = 128
        odd_cands.push((8, [1u8; 8]));
        for i in 0..8 {
            let mut v = [1u8; 8];
            v[i] = 3;
            odd_cands.push((16, v));
        }
        for i in 0..8 {
            for j in (i + 1)..8 {
                let mut v = [1u8; 8];
                v[i] = 3; v[j] = 3;
                odd_cands.push((24, v));
            }
        }
        for a in 0..8 {
            for b in (a + 1)..8 {
                for c in (b + 1)..8 {
                    let mut v = [1u8; 8];
                    v[a] = 3; v[b] = 3; v[c] = 3;
                    odd_cands.push((32, v));
                }
            }
        }
        for a in 0..8 {
            for b in (a + 1)..8 {
                for c in (b + 1)..8 {
                    for d in (c + 1)..8 {
                        let mut v = [1u8; 8];
                        v[a] = 3; v[b] = 3; v[c] = 3; v[d] = 3;
                        odd_cands.push((40, v));
                    }
                }
            }
        }
        odd_cands.sort_by_key(|&(n2, v)| (n2, v));
        odd_cands.dedup_by_key(|x| x.1);
        odd_cands.truncate(128);

        let mut abs_grid = [[0u8; 8]; 256];
        let mut lookup = HashMap::with_capacity(256);
        for (i, &(_, v)) in even_cands.iter().enumerate() {
            abs_grid[i] = v;
            lookup.insert(v, i as u8);
        }
        for (i, &(_, v)) in odd_cands.iter().enumerate() {
            abs_grid[128 + i] = v;
            lookup.insert(v, (128 + i) as u8);
        }
        E8PCodebook { abs_grid, lookup }
    })
}

/// Decodes a packed 16-bit `E8P` code into an exact 8D `2*E8` integer vector.
#[inline]
pub fn decode_e8p_u16(code: u16) -> [i8; 8] {
    let cb = e8p_codebook();
    let abs_idx = (code & 0xFF) as usize;
    let abs_v = cb.abs_grid[abs_idx];
    let sign_bits = (code >> 8) as u8;
    let mut out = [0i8; 8];
    let mut sum = 0i32;
    for i in 0..7 {
        let s: i8 = if ((sign_bits >> i) & 1) != 0 { -1 } else { 1 };
        out[i] = (abs_v[i] as i8) * s;
        sum += out[i] as i32;
    }
    // Derive 8th sign from bit 7 (or enforce exact 2*E8 mod-4 parity when non-zero)
    let s7_req: i8 = if ((sign_bits >> 7) & 1) != 0 { -1 } else { 1 };
    let v7 = (abs_v[7] as i8) * s7_req;
    if (sum + v7 as i32).rem_euclid(4) == 0 {
        out[7] = v7;
    } else {
        out[7] = -v7;
    }
    out
}

/// Encodes an 8D vector into `E8P` (`u16`, 2.0 b/e) using the exact O(8) Conway-Sloane decoder
/// projected onto the L1-resident `abs_grid`, with L2-optimal mod-4 parity selection across all 8 lanes.
pub fn encode_e8p_block(x: [f32; 8]) -> (u16, [i8; 8]) {
    let cb = e8p_codebook();
    if !x.iter().all(|v| v.is_finite()) {
        return (0, [0; 8]);
    }
    // 1. Exact O(8) Conway-Sloane nearest point in 2*E8 (scaled so x lives in E8 units)
    let mut pt = decode_e8_nearest(x.map(|v| v * 0.5));
    // Clamp magnitudes to representable shell range: even <= 4, odd <= 3
    let is_odd = (pt[0] & 1) != 0;
    let max_mag = if is_odd { 3 } else { 4 };
    for v in &mut pt {
        *v = (*v).clamp(-max_mag, max_mag);
    }
    // Fix mod-4 sum parity with exact minimum squared-error delta across all 8 lanes
    let sum: i32 = pt.iter().sum();
    if sum.rem_euclid(4) != 0 {
        let mut best_i = 0usize;
        let mut best_cand = pt[0];
        let mut best_delta = f32::INFINITY;
        for i in 0..8 {
            let cur_e = (x[i] - pt[i] as f32).powi(2);
            for &delta in &[-2i32, 2i32] {
                let cand = pt[i] + delta;
                if cand.abs() <= max_mag {
                    let cand_e = (x[i] - cand as f32).powi(2);
                    let inc = cand_e - cur_e;
                    if inc < best_delta {
                        best_delta = inc;
                        best_i = i;
                        best_cand = cand;
                    }
                }
            }
        }
        pt[best_i] = best_cand;
    }
    let abs_v = pt.map(|v| v.unsigned_abs() as u8);
    let abs_idx = if let Some(&idx) = cb.lookup.get(&abs_v) {
        idx
    } else {
        // Fallback when magnitude pattern is outside the 128-entry coset table:
        // project to nearest valid abs_grid entry in the same coset
        let range = if is_odd { 128..256 } else { 0..128 };
        let mut best_idx = range.start as u8;
        let mut best_d = f32::INFINITY;
        for idx in range {
            let g = &cb.abs_grid[idx];
            let mut d = 0.0f32;
            for i in 0..8 {
                let diff = x[i].abs() - g[i] as f32;
                d += diff * diff;
            }
            if d < best_d {
                best_d = d;
                best_idx = idx as u8;
            }
        }
        best_idx
    };
    let mut sign_bits: u8 = 0;
    let g = cb.abs_grid[abs_idx as usize];
    let mut signed_sum = 0i32;
    for i in 0..8 {
        let neg = if pt[i] != 0 { pt[i] < 0 } else { x[i] < 0.0 };
        if neg {
            sign_bits |= 1u8 << i;
            signed_sum -= g[i] as i32;
        } else {
            signed_sum += g[i] as i32;
        }
    }
    // If fallback `abs_grid` + `sign_bits` broke mod-4 parity (e.g. odd coset), flip the
    // single lane with minimum L2 error penalty instead of blindly letting lane 7 flip!
    if signed_sum.rem_euclid(4) != 0 {
        let mut best_packed = (abs_idx as u16) | ((sign_bits as u16) << 8);
        let mut best_dec = decode_e8p_u16(best_packed);
        let mut best_err: f32 = (0..8).map(|i| (x[i] - best_dec[i] as f32).powi(2)).sum();
        for flip_lane in 0..8 {
            if g[flip_lane] == 0 {
                continue;
            }
            let cand_signs = sign_bits ^ (1u8 << flip_lane);
            let cand_packed = (abs_idx as u16) | ((cand_signs as u16) << 8);
            let cand_dec = decode_e8p_u16(cand_packed);
            let err: f32 = (0..8).map(|i| (x[i] - cand_dec[i] as f32).powi(2)).sum();
            if err < best_err {
                best_err = err;
                best_packed = cand_packed;
                best_dec = cand_dec;
            }
        }
        return (best_packed, best_dec);
    }
    let packed = (abs_idx as u16) | ((sign_bits as u16) << 8);
    let decoded = decode_e8p_u16(packed);
    (packed, decoded)
}

/// 1024 positive half-codebook entries in `{-1, 0, +1}^16` (+1 sign bit = 2048 = 2^11 entries -> 11/16 = 0.6875 b/e).
/// Constructed deterministically from the 4D F4 root system (24 short roots +/-e_i +/-e_j + 8 axis roots +/-e_i = 32 signed 4D atoms)
/// tiled and permuted across 4x4=16 dimensions so every vector is strictly ternary `{-1, 0, +1}` with exact L2 norm.
pub struct WF4Codebook {
    pub atoms: Vec<[i8; 16]>,
    pub inv_norm2: Vec<f32>,
}

fn build_f4_4d_atoms() -> Vec<[i8; 4]> {
    let mut v = Vec::with_capacity(32);
    // 24 short roots of F4: (+/-1, +/-1, 0, 0) across all 6 coordinate pairs
    for i in 0..4 {
        for j in (i + 1)..4 {
            for &si in &[-1i8, 1] {
                for &sj in &[-1i8, 1] {
                    let mut a = [0i8; 4];
                    a[i] = si;
                    a[j] = sj;
                    v.push(a);
                }
            }
        }
    }
    // 8 coordinate roots (+/-1, 0, 0, 0)
    for i in 0..4 {
        for &si in &[-1i8, 1] {
            let mut a = [0i8; 4];
            a[i] = si;
            v.push(a);
        }
    }
    v
}

pub fn wf4_codebook() -> &'static WF4Codebook {
    static CB: OnceLock<WF4Codebook> = OnceLock::new();
    CB.get_or_init(|| {
        let f4 = build_f4_4d_atoms(); // 32 signed 4D F4 roots
        let mut atoms = Vec::with_capacity(1024);
        let mut inv_norm2 = Vec::with_capacity(1024);

        // 1024 deterministic 16D combinations (pair with 1 sign bit -> 2048 = 2^11 codewords -> 11/16 = 0.6875 b/e).
        // Mix dense F4 tiles (4 copies of F4 roots) and sparse F4 tiles so codebook covers both dense and sparse blocks.
        let mut state: u64 = 0x4634_5745_594c_1152;
        let mut next_u = || -> usize {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as usize
        };

        // First 512: structured Weyl-group permutations/reflections of 4 F4 blocks
        for idx in 0..512 {
            let a0 = f4[idx % 32];
            let a1 = f4[(idx / 32) % 32];
            let a2 = f4[(idx * 7 + 3) % 32];
            let a3 = f4[(idx * 13 + 11) % 32];
            let mut blk = [0i8; 16];
            blk[0..4].copy_from_slice(&a0);
            blk[4..8].copy_from_slice(&a1);
            blk[8..12].copy_from_slice(&a2);
            blk[12..16].copy_from_slice(&a3);
            let n2: f32 = blk.iter().map(|&x| (x as f32) * (x as f32)).sum();
            atoms.push(blk);
            inv_norm2.push(1.0 / n2.max(1.0));
        }

        // Next 512: Hadamard-mixed ternary {-1, 0, +1}^16 F4 superpositions
        for _ in 512..1024 {
            let mut blk = [0i8; 16];
            let mut n2 = 0.0f32;
            for b in 0..4 {
                let a = f4[next_u() % 32];
                for k in 0..4 {
                    blk[b * 4 + k] = a[k];
                    n2 += (a[k] as f32) * (a[k] as f32);
                }
            }
            // Add half-block orthogonal reflection on odd entries for richer angular coverage
            if (next_u() & 1) == 0 {
                let a = f4[next_u() % 32];
                for k in 0..4 {
                    let s = (blk[k] + a[k]).clamp(-1, 1);
                    blk[k] = s;
                }
                n2 = blk.iter().map(|&x| (x as f32) * (x as f32)).sum();
            }
            if n2 < 1.0 {
                blk[0] = 1;
                n2 = 1.0;
            }
            atoms.push(blk);
            inv_norm2.push(1.0 / n2);
        }

        WF4Codebook { atoms, inv_norm2 }
    })
}

/// Quantized row representation: ternary codes `q in {-1, 0, +1}` + per-row FP32 scale `scale`.
#[derive(Debug, Clone)]
pub struct QuantizedMatrix {
    pub rows: usize,
    pub cols: usize,
    pub codes: Vec<i8>,
    pub row_scales: Vec<f32>,
    /// Block indices (`0..2048`) when `QuantMode::WF4` was used (for exact bit-rate accounting).
    pub wf4_indices: Vec<u16>,
}

/// Quantize a row-major `[rows x cols]` weight matrix according to `mode`, returning both
/// the integer `QuantizedMatrix` and dequantized FP32 weights for STE forward/backward passes.
pub fn quantize_matrix(
    w: &[f32],
    rows: usize,
    cols: usize,
    mode: QuantMode,
) -> (QuantizedMatrix, Vec<f32>) {
    let mut codes = vec![0i8; rows * cols];
    let mut row_scales = vec![1.0f32; rows];
    let mut dequant = vec![0.0f32; rows * cols];
    let mut wf4_indices = Vec::new();

    match mode {
        QuantMode::Fp32 => {
            dequant.copy_from_slice(w);
        }
        QuantMode::Ternary => {
            for r in 0..rows {
                let row = &w[r * cols..(r + 1) * cols];
                let mean_abs: f32 =
                    row.iter().map(|x| x.abs()).sum::<f32>() / (cols.max(1) as f32);
                let scale = mean_abs.max(1e-5);
                row_scales[r] = scale;
                let inv_s = 1.0 / scale;
                for c in 0..cols {
                    let q = (row[c] * inv_s).round().clamp(-1.0, 1.0) as i8;
                    codes[r * cols + c] = q;
                    dequant[r * cols + c] = (q as f32) * scale;
                }
            }
        }
        QuantMode::WF4 => {
            let cb = wf4_codebook();
            let blocks_per_row = (cols + 15) / 16;
            // Parallelize across rows deterministically using rayon (identical output to serial).
            let row_results: Vec<(Vec<i8>, f32, Vec<u16>)> = (0..rows)
                .into_par_iter()
                .map(|r| {
                    let row = &w[r * cols..(r + 1) * cols];
                    let mut r_codes = vec![0i8; cols];
                    let mut r_indices = Vec::with_capacity(blocks_per_row);
                    let mut dot_wq = 0.0f32;
                    let mut dot_qq = 0.0f32;
                    for b in 0..blocks_per_row {
                        let c0 = b * 16;
                        let len = (cols - c0).min(16);
                        let mut best_k = 0usize;
                        let mut best_score = -1.0f32;
                        let mut best_sign = 1i8;
                        for k in 0..cb.atoms.len() {
                            let atom = &cb.atoms[k];
                            let mut dot = 0.0f32;
                            for j in 0..len {
                                let a = atom[j];
                                if a == 1 {
                                    dot += row[c0 + j];
                                } else if a == -1 {
                                    dot -= row[c0 + j];
                                }
                            }
                            let score = (dot * dot) * cb.inv_norm2[k];
                            if score > best_score {
                                best_score = score;
                                best_k = k;
                                best_sign = if dot >= 0.0 { 1 } else { -1 };
                            }
                        }
                        let packed_idx = (best_k as u16) | if best_sign < 0 { 1024 } else { 0 };
                        r_indices.push(packed_idx);
                        let atom = &cb.atoms[best_k];
                        for j in 0..len {
                            let q = atom[j] * best_sign;
                            r_codes[c0 + j] = q;
                            dot_wq += row[c0 + j] * (q as f32);
                            dot_qq += (q as f32) * (q as f32);
                        }
                    }
                    let scale = if dot_qq > 0.0 {
                        (dot_wq / dot_qq).max(1e-5)
                    } else {
                        1e-5
                    };
                    (r_codes, scale, r_indices)
                })
                .collect();

            wf4_indices.reserve(rows * blocks_per_row);
            for (r, (r_codes, scale, r_indices)) in row_results.into_iter().enumerate() {
                row_scales[r] = scale;
                wf4_indices.extend_from_slice(&r_indices);
                for c in 0..cols {
                    let q = r_codes[c];
                    codes[r * cols + c] = q;
                    dequant[r * cols + c] = (q as f32) * scale;
                }
            }
        }
        QuantMode::E8S | QuantMode::E8P => {
            let is_e8p = mode == QuantMode::E8P;
            let blocks_per_row = (cols + 7) / 8;
            let row_results: Vec<(Vec<i8>, Vec<f32>, f32, Vec<u16>)> = (0..rows)
                .into_par_iter()
                .map(|r| {
                    let row = &w[r * cols..(r + 1) * cols];
                    let rms = (row.iter().map(|&v| v * v).sum::<f32>() / (cols.max(1) as f32))
                        .sqrt()
                        .max(1e-5);
                    // Target scale aligns row RMS with the 2*E8 shell radius (~1.0 for E8S, ~1.5 for E8P)
                    let pre_scale = if is_e8p { rms / 1.45 } else { rms / 0.95 };
                    let inv_pre = 1.0 / pre_scale;

                    let mut r_codes = vec![0i8; cols];
                    let mut r_deq_unit = vec![0.0f32; cols];
                    let mut r_indices = Vec::with_capacity(blocks_per_row);
                    let mut dot_wq = 0.0f32;
                    let mut dot_qq = 0.0f32;

                    for b in 0..blocks_per_row {
                        let c0 = b * 8;
                        let len = (cols - c0).min(8);
                        let mut blk = [0.0f32; 8];
                        for j in 0..len {
                            blk[j] = row[c0 + j] * inv_pre;
                        }
                        // Hadamard incoherence transform before E8 quantization
                        let h_blk = fwht8_f32(blk);
                        let (idx_u16, q_h) = if is_e8p {
                            encode_e8p_block(h_blk)
                        } else {
                            let (c_u8, q) = encode_e8s_block(h_blk);
                            (c_u8 as u16, q)
                        };
                        r_indices.push(idx_u16);
                        // Inverse Hadamard to spatial weights for STE dequantization
                        let q_spatial = fwht8_f32(q_h.map(|v| v as f32));
                        for j in 0..len {
                            r_codes[c0 + j] = q_h[j];
                            r_deq_unit[c0 + j] = q_spatial[j];
                            dot_wq += row[c0 + j] * q_spatial[j];
                            dot_qq += q_spatial[j] * q_spatial[j];
                        }
                    }
                    let scale = if dot_qq > 0.0 {
                        (dot_wq / dot_qq).max(1e-5)
                    } else {
                        1e-5
                    };
                    (r_codes, r_deq_unit, scale, r_indices)
                })
                .collect();

            wf4_indices.reserve(rows * blocks_per_row);
            for (r, (r_codes, r_deq_unit, scale, r_indices)) in row_results.into_iter().enumerate() {
                row_scales[r] = scale;
                wf4_indices.extend_from_slice(&r_indices);
                for c in 0..cols {
                    codes[r * cols + c] = r_codes[c];
                    dequant[r * cols + c] = r_deq_unit[c] * scale;
                }
            }
        }
    }

    (
        QuantizedMatrix {
            rows,
            cols,
            codes,
            row_scales,
            wf4_indices,
        },
        dequant,
    )
}

/// Real on-disk 11-bit bit-packed binary serialization for `QuantMode::WF4` (`11` bits per `16`-weight block
/// + `8`-byte header + per-row `f32` scales).
/// Format:
///   - `rows: u32 LE` (4 B)
///   - `cols: u32 LE` (4 B)
///   - `row_scales: [f32 LE; rows]` (`4 * rows` B)
///   - Packed 11-bit indices (`0..2048`) LSB-first across `rows * ceil(cols / 16)` blocks (`ceil(n_blk * 11 / 8)` B).
pub fn pack_wf4_11bit(qm: &QuantizedMatrix) -> Result<Vec<u8>, String> {
    let blocks_per_row = (qm.cols + 15) / 16;
    let n_blocks = qm.rows * blocks_per_row;
    if qm.wf4_indices.len() != n_blocks {
        return Err(format!(
            "pack_wf4_11bit: expected {n_blocks} block indices for {}x{}, got {}",
            qm.rows,
            qm.cols,
            qm.wf4_indices.len()
        ));
    }
    if qm.row_scales.len() != qm.rows {
        return Err("pack_wf4_11bit: row_scales length mismatch".into());
    }
    let payload_bytes = (n_blocks * 11 + 7) / 8;
    let mut out = Vec::with_capacity(8 + qm.rows * 4 + payload_bytes);
    out.extend_from_slice(&(qm.rows as u32).to_le_bytes());
    out.extend_from_slice(&(qm.cols as u32).to_le_bytes());
    for &s in &qm.row_scales {
        out.extend_from_slice(&s.to_le_bytes());
    }
    let mut bit_buf: u64 = 0;
    let mut bit_cnt: u32 = 0;
    for &idx in &qm.wf4_indices {
        if idx >= 2048 {
            return Err(format!("pack_wf4_11bit: index {idx} out of 11-bit range 0..2048"));
        }
        bit_buf |= (idx as u64) << bit_cnt;
        bit_cnt += 11;
        while bit_cnt >= 8 {
            out.push((bit_buf & 0xFF) as u8);
            bit_buf >>= 8;
            bit_cnt -= 8;
        }
    }
    if bit_cnt > 0 {
        out.push((bit_buf & 0xFF) as u8);
    }
    Ok(out)
}

/// Bit-exact deserializer for `pack_wf4_11bit`: reconstructs `wf4_indices`, `row_scales`, and ternary `codes`.
pub fn unpack_wf4_11bit(bytes: &[u8]) -> Result<QuantizedMatrix, String> {
    if bytes.len() < 8 {
        return Err("unpack_wf4_11bit: truncated header".into());
    }
    let rows = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let cols = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let scales_end = 8 + rows * 4;
    let blocks_per_row = (cols + 15) / 16;
    let n_blocks = rows * blocks_per_row;
    let payload_bytes = (n_blocks * 11 + 7) / 8;
    if bytes.len() != scales_end + payload_bytes {
        return Err(format!(
            "unpack_wf4_11bit: byte length mismatch (got {}, expected {})",
            bytes.len(),
            scales_end + payload_bytes
        ));
    }
    let mut row_scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let off = 8 + r * 4;
        row_scales.push(f32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
    }
    let mut wf4_indices = Vec::with_capacity(n_blocks);
    let mut bit_buf: u64 = 0;
    let mut bit_cnt: u32 = 0;
    let mut pos = scales_end;
    for _ in 0..n_blocks {
        while bit_cnt < 11 {
            bit_buf |= (bytes[pos] as u64) << bit_cnt;
            bit_cnt += 8;
            pos += 1;
        }
        wf4_indices.push((bit_buf & 0x7FF) as u16);
        bit_buf >>= 11;
        bit_cnt -= 11;
    }
    let cb = wf4_codebook();
    let mut codes = vec![0i8; rows * cols];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let idx = wf4_indices[r * blocks_per_row + b];
            let sign: i8 = if (idx & 1024) != 0 { -1 } else { 1 };
            let atom = &cb.atoms[(idx & 1023) as usize];
            let c0 = b * 16;
            let len = (cols - c0).min(16);
            for j in 0..len {
                codes[r * cols + c0 + j] = atom[j] * sign;
            }
        }
    }
    Ok(QuantizedMatrix {
        rows,
        cols,
        codes,
        row_scales,
        wf4_indices,
    })
}

/// Real on-disk base-3 trit-packed binary serialization for `QuantMode::Ternary` (`5` trits per byte = `1.60 b/e`
/// codes + `8`-byte header + per-row `f32` scales).
pub fn pack_ternary_base3(qm: &QuantizedMatrix) -> Result<Vec<u8>, String> {
    let n = qm.rows * qm.cols;
    if qm.codes.len() != n {
        return Err(format!("pack_ternary_base3: expected {n} codes, got {}", qm.codes.len()));
    }
    if qm.row_scales.len() != qm.rows {
        return Err("pack_ternary_base3: row_scales length mismatch".into());
    }
    let payload_bytes = (n + 4) / 5;
    let mut out = Vec::with_capacity(8 + qm.rows * 4 + payload_bytes);
    out.extend_from_slice(&(qm.rows as u32).to_le_bytes());
    out.extend_from_slice(&(qm.cols as u32).to_le_bytes());
    for &s in &qm.row_scales {
        out.extend_from_slice(&s.to_le_bytes());
    }
    for chunk in qm.codes.chunks(5) {
        let mut acc: u8 = 0;
        let mut p: u8 = 1;
        for &c in chunk {
            let trit: u8 = match c {
                -1 => 0,
                0 => 1,
                1 => 2,
                other => return Err(format!("pack_ternary_base3: non-ternary code {other}")),
            };
            acc += trit * p;
            p = p.wrapping_mul(3);
        }
        out.push(acc);
    }
    Ok(out)
}

/// Bit-exact deserializer for `pack_ternary_base3`.
pub fn unpack_ternary_base3(bytes: &[u8]) -> Result<QuantizedMatrix, String> {
    if bytes.len() < 8 {
        return Err("unpack_ternary_base3: truncated header".into());
    }
    let rows = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let cols = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let n = rows * cols;
    let scales_end = 8 + rows * 4;
    let payload_bytes = (n + 4) / 5;
    if bytes.len() != scales_end + payload_bytes {
        return Err(format!(
            "unpack_ternary_base3: byte length mismatch (got {}, expected {})",
            bytes.len(),
            scales_end + payload_bytes
        ));
    }
    let mut row_scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let off = 8 + r * 4;
        row_scales.push(f32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
    }
    let mut codes = Vec::with_capacity(n);
    for &b in &bytes[scales_end..] {
        let mut rem = b;
        for _ in 0..5 {
            if codes.len() == n {
                break;
            }
            let trit = rem % 3;
            rem /= 3;
            codes.push((trit as i8) - 1);
        }
    }
    Ok(QuantizedMatrix {
        rows,
        cols,
        codes,
        row_scales,
        wf4_indices: Vec::new(),
    })
}

/// Real on-disk 1.0 bit/elem binary serialization for `QuantMode::E8S` (`u8` per 8 weights + header + scales).
pub fn pack_e8s_u8(qm: &QuantizedMatrix) -> Result<Vec<u8>, String> {
    let blocks_per_row = (qm.cols + 7) / 8;
    let n_blocks = qm.rows * blocks_per_row;
    if qm.wf4_indices.len() != n_blocks {
        return Err(format!("pack_e8s_u8: expected {n_blocks} indices, got {}", qm.wf4_indices.len()));
    }
    if qm.row_scales.len() != qm.rows {
        return Err("pack_e8s_u8: row_scales length mismatch".into());
    }
    let mut out = Vec::with_capacity(8 + qm.rows * 4 + n_blocks);
    out.extend_from_slice(&(qm.rows as u32).to_le_bytes());
    out.extend_from_slice(&(qm.cols as u32).to_le_bytes());
    for &s in &qm.row_scales {
        out.extend_from_slice(&s.to_le_bytes());
    }
    for &idx in &qm.wf4_indices {
        if idx > 255 {
            return Err(format!("pack_e8s_u8: code {idx} exceeds u8"));
        }
        out.push(idx as u8);
    }
    Ok(out)
}

pub fn unpack_e8s_u8(bytes: &[u8]) -> Result<QuantizedMatrix, String> {
    if bytes.len() < 8 {
        return Err("unpack_e8s_u8: truncated header".into());
    }
    let rows = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let cols = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let scales_end = 8 + rows * 4;
    let blocks_per_row = (cols + 7) / 8;
    let n_blocks = rows * blocks_per_row;
    if bytes.len() != scales_end + n_blocks {
        return Err("unpack_e8s_u8: byte length mismatch".into());
    }
    let mut row_scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let o = 8 + r * 4;
        row_scales.push(f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]));
    }
    let cb = e8s_codebook();
    let mut wf4_indices = Vec::with_capacity(n_blocks);
    let mut codes = vec![0i8; rows * cols];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let idx = bytes[scales_end + r * blocks_per_row + b];
            wf4_indices.push(idx as u16);
            let atom = cb.atoms[idx as usize];
            let c0 = b * 8;
            let len = (cols - c0).min(8);
            for j in 0..len {
                codes[r * cols + c0 + j] = atom[j];
            }
        }
    }
    Ok(QuantizedMatrix { rows, cols, codes, row_scales, wf4_indices })
}

/// Real on-disk 2.0 bit/elem binary serialization for `QuantMode::E8P` (`u16` per 8 weights + header + scales).
pub fn pack_e8p_u16(qm: &QuantizedMatrix) -> Result<Vec<u8>, String> {
    let blocks_per_row = (qm.cols + 7) / 8;
    let n_blocks = qm.rows * blocks_per_row;
    if qm.wf4_indices.len() != n_blocks {
        return Err(format!("pack_e8p_u16: expected {n_blocks} indices, got {}", qm.wf4_indices.len()));
    }
    if qm.row_scales.len() != qm.rows {
        return Err("pack_e8p_u16: row_scales length mismatch".into());
    }
    let mut out = Vec::with_capacity(8 + qm.rows * 4 + n_blocks * 2);
    out.extend_from_slice(&(qm.rows as u32).to_le_bytes());
    out.extend_from_slice(&(qm.cols as u32).to_le_bytes());
    for &s in &qm.row_scales {
        out.extend_from_slice(&s.to_le_bytes());
    }
    for &idx in &qm.wf4_indices {
        out.extend_from_slice(&idx.to_le_bytes());
    }
    Ok(out)
}

pub fn unpack_e8p_u16(bytes: &[u8]) -> Result<QuantizedMatrix, String> {
    if bytes.len() < 8 {
        return Err("unpack_e8p_u16: truncated header".into());
    }
    let rows = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let cols = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let scales_end = 8 + rows * 4;
    let blocks_per_row = (cols + 7) / 8;
    let n_blocks = rows * blocks_per_row;
    if bytes.len() != scales_end + n_blocks * 2 {
        return Err("unpack_e8p_u16: byte length mismatch".into());
    }
    let mut row_scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let o = 8 + r * 4;
        row_scales.push(f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]));
    }
    let mut wf4_indices = Vec::with_capacity(n_blocks);
    let mut codes = vec![0i8; rows * cols];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let p = scales_end + (r * blocks_per_row + b) * 2;
            let idx = u16::from_le_bytes([bytes[p], bytes[p + 1]]);
            wf4_indices.push(idx);
            let atom = decode_e8p_u16(idx);
            let c0 = b * 8;
            let len = (cols - c0).min(8);
            for j in 0..len {
                codes[r * cols + c0 + j] = atom[j];
            }
        }
    }
    Ok(QuantizedMatrix { rows, cols, codes, row_scales, wf4_indices })
}

/// Exact serialized byte count and effective bits/element (INCLUDING header, per-row FP32 scales,
/// and any unquantized FP32 biases/norms/gates) for honest disk-footprint reporting!
pub fn measure_serialized_footprint(
    matrices: &[&QuantizedMatrix],
    unquantized_f32_params: usize,
    mode: QuantMode,
) -> Result<(usize, f64), String> {
    let mut total_bytes = unquantized_f32_params * 4;
    let mut total_params = unquantized_f32_params;
    for qm in matrices {
        let n = qm.rows * qm.cols;
        total_params += n;
        let mat_bytes = match mode {
            QuantMode::Fp32 => 8 + n * 4,
            QuantMode::Ternary => pack_ternary_base3(qm)?.len(),
            QuantMode::WF4 => pack_wf4_11bit(qm)?.len(),
            QuantMode::E8S => pack_e8s_u8(qm)?.len(),
            QuantMode::E8P => pack_e8p_u16(qm)?.len(),
        };
        total_bytes += mat_bytes;
    }
    let eff_bpe = if total_params > 0 {
        (total_bytes as f64 * 8.0) / (total_params as f64)
    } else {
        0.0
    };
    Ok((total_bytes, eff_bpe))
}
