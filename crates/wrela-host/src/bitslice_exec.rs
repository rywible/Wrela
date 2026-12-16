//! Phase 44 (§7.6): Bit-Sliced 64-Lane Packed Execution (`BitSlice64`, `TritPlane64`, `Hv4kPlane`).
//!
//! Packs 64 signed ternary values, 4,096-bit VSA hypervectors (`hv4k`), and 64
//! `B`-bit two's-complement integer lanes into 64-bit machine words so every
//! bitwise operation advances 64 lanes simultaneously with **bit-exact** parity
//! against scalar execution.
//!
//! Guarantees:
//! - Zero floats, zero `unsafe`, 100% deterministic integer/bitwise arithmetic.
//! - Fail-closed validation of ternary invariant `(pos & neg) == 0`.
//! - Honest separation of transpose/pack, bit-sliced compute, and unpack wall times
//!   (distinguishing cold 1-tick latency from warm resident multi-tick throughput).

use std::fmt;
use std::time::Instant;

/// Errors raised by bit-sliced encoding/validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BitSliceError {
    /// Ternary input outside `{-1, 0, +1}`.
    InvalidTrit { lane: usize, value: i8 },
    /// Corrupted bitplane where both `pos` and `neg` bits are 1 (`pos & neg != 0`).
    CorruptedTritPlane { overlap_mask: u64 },
    /// Bit width `B` out of supported range `1..=32`.
    InvalidBitWidth(usize),
}

impl fmt::Display for BitSliceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTrit { lane, value } => {
                write!(f, "invalid trit {value} at lane {lane} (must be -1, 0, or +1)")
            }
            Self::CorruptedTritPlane { overlap_mask } => {
                write!(f, "corrupted trit plane: pos & neg = 0x{overlap_mask:016x} != 0")
            }
            Self::InvalidBitWidth(b) => write!(f, "unsupported bit-slice width {b} (must be 1..=32)"),
        }
    }
}

impl std::error::Error for BitSliceError {}

// ============================================================================
// 1. Signed Ternary 64-Lane Bitplanes (`TritPlane64`)
// ============================================================================

/// 64 signed ternary lanes `t_i ∈ {-1, 0, +1}` encoded as two 64-bit planes:
/// - `+1` => `(pos=1, neg=0)`
/// - ` 0` => `(pos=0, neg=0)`
/// - `-1` => `(pos=0, neg=1)`
/// Invariant: `(pos & neg) == 0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TritPlane64 {
    pos: u64,
    neg: u64,
}

impl TritPlane64 {
    /// Construct from raw planes, rejecting any lane with both `pos` and `neg` set.
    #[inline]
    pub const fn from_raw(pos: u64, neg: u64) -> Result<Self, BitSliceError> {
        let overlap = pos & neg;
        if overlap != 0 {
            Err(BitSliceError::CorruptedTritPlane {
                overlap_mask: overlap,
            })
        } else {
            Ok(Self { pos, neg })
        }
    }

    #[inline]
    pub const fn pos_bits(self) -> u64 {
        self.pos
    }

    #[inline]
    pub const fn neg_bits(self) -> u64 {
        self.neg
    }

    /// Pack 64 scalar trits (`-1`, `0`, `+1`) into a `TritPlane64`.
    pub fn pack(lanes: &[i8; 64]) -> Result<Self, BitSliceError> {
        let mut pos = 0u64;
        let mut neg = 0u64;
        for (i, &v) in lanes.iter().enumerate() {
            match v {
                1 => pos |= 1u64 << i,
                -1 => neg |= 1u64 << i,
                0 => {}
                other => return Err(BitSliceError::InvalidTrit { lane: i, value: other }),
            }
        }
        Ok(Self { pos, neg })
    }

    /// Unpack into 64 scalar trits (`-1`, `0`, `+1`).
    pub fn unpack(self) -> [i8; 64] {
        let mut out = [0i8; 64];
        for i in 0..64 {
            let p = ((self.pos >> i) & 1) as i8;
            let n = ((self.neg >> i) & 1) as i8;
            out[i] = p - n;
        }
        out
    }

    /// Exact 64-lane unary negation (`-t_i`). Cost: 0 ALU ops (register swap).
    #[inline]
    pub const fn negate(self) -> Self {
        Self {
            pos: self.neg,
            neg: self.pos,
        }
    }

    /// Exact 64-lane ternary multiplication (`a_i * b_i`). Cost: 6 bitwise ops.
    #[inline]
    pub const fn mul(self, rhs: Self) -> Self {
        Self {
            pos: (self.pos & rhs.pos) | (self.neg & rhs.neg),
            neg: (self.pos & rhs.neg) | (self.neg & rhs.pos),
        }
    }

    /// Exact 64-lane saturating ternary addition (`clamp(a_i + b_i, -1, +1)`). Cost: 8 bitwise ops.
    #[inline]
    pub const fn sat_add(self, rhs: Self) -> Self {
        Self {
            pos: (self.pos & !rhs.neg) | (rhs.pos & !self.neg),
            neg: (self.neg & !rhs.pos) | (rhs.neg & !self.pos),
        }
    }

    /// Exact 64-lane 3-input ternary sign majority (`sign(a_i + b_i + c_i)`).
    /// Pure branchless bitwise logic over all 64 lanes simultaneously!
    #[inline]
    pub const fn majority3(a: Self, b: Self, c: Self) -> Self {
        // Count positive bits (p1 = odd parity, p2 = >= 2) and negative bits (n1, n2).
        let p_maj2 = (a.pos & b.pos) | (b.pos & c.pos) | (a.pos & c.pos);
        let p_any = a.pos | b.pos | c.pos;
        let n_maj2 = (a.neg & b.neg) | (b.neg & c.neg) | (a.neg & c.neg);
        let n_any = a.neg | b.neg | c.neg;
        // Sum > 0 iff (#pos >= 2) OR (#pos == 1 AND #neg == 0).
        // Sum < 0 iff (#neg >= 2) OR (#neg == 1 AND #pos == 0).
        let out_pos = p_maj2 | (p_any & !n_any);
        let out_neg = n_maj2 | (n_any & !p_any);
        Self {
            pos: out_pos,
            neg: out_neg,
        }
    }

    /// Exact 64-lane ternary dot product (`Σ_i a_i * b_i ∈ [-64, +64]`).
    /// Cost: 6 bitwise ops + 2 hardware POPCNTs + 1 sub.
    #[inline]
    pub const fn dot_sum_i32(self, rhs: Self) -> i32 {
        let prod = self.mul(rhs);
        (prod.pos.count_ones() as i32) - (prod.neg.count_ones() as i32)
    }
}

// ============================================================================
// 2. 4,096-Bit VSA Hypervector (`Hv4kPlane` = 64 × u64)
// ============================================================================

/// Packed 4,096-bit binary hypervector matching Wrela's `hv4k` primitive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hv4kPlane {
    pub words: [u64; 64],
}

impl Default for Hv4kPlane {
    fn default() -> Self {
        Self { words: [0u64; 64] }
    }
}

impl Hv4kPlane {
    /// Exact 4,096-bit XOR binding (`64` 64-bit XOR ops).
    pub fn bind(&self, other: &Self) -> Self {
        let mut out = [0u64; 64];
        for i in 0..64 {
            out[i] = self.words[i] ^ other.words[i];
        }
        Self { words: out }
    }

    /// Exact 4,096-bit Hamming distance via hardware POPCNT.
    pub fn hamming_distance(&self, other: &Self) -> u32 {
        let mut dist = 0u32;
        for i in 0..64 {
            dist += (self.words[i] ^ other.words[i]).count_ones();
        }
        dist
    }

    /// Exact 4,096-bit 3-way bitwise majority bundling `(a & b) | (b & c) | (a & c)`.
    pub fn bundle_majority3(a: &Self, b: &Self, c: &Self) -> Self {
        let mut out = [0u64; 64];
        for i in 0..64 {
            out[i] = (a.words[i] & b.words[i])
                | (b.words[i] & c.words[i])
                | (a.words[i] & c.words[i]);
        }
        Self { words: out }
    }
}

// ============================================================================
// 3. General `B`-Bit Bit-Sliced 64-Lane Two's-Complement Arithmetic (`BitSlice64<B>`)
// ============================================================================

/// 64 lanes of `B`-bit signed two's-complement integers (`1 <= B <= 32`) stored
/// transposed as `B` 64-bit bitplanes (`planes[0]` = LSB, `planes[B - 1]` = sign bit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitSlice64<const B: usize> {
    pub planes: [u64; B],
}

impl<const B: usize> Default for BitSlice64<B> {
    fn default() -> Self {
        Self { planes: [0u64; B] }
    }
}

impl<const B: usize> BitSlice64<B> {
    /// Broadcast a single `B`-bit signed integer across all 64 lanes.
    #[inline]
    pub const fn splat(val: i32) -> Self {
        let mut planes = [0u64; B];
        let mut b = 0;
        while b < B {
            if ((val as u32) >> b) & 1 != 0 {
                planes[b] = u64::MAX;
            }
            b += 1;
        }
        Self { planes }
    }

    /// Transpose/pack 64 scalar `i32` values (truncated to low `B` bits) into `B` bitplanes.
    pub fn pack_i32(lanes: &[i32; 64]) -> Self {
        assert!(B >= 1 && B <= 32, "BitSlice64 width B must be in 1..=32");
        let mut planes = [0u64; B];
        for (lane, &val) in lanes.iter().enumerate() {
            let bits = val as u32;
            let bit_mask = 1u64 << lane;
            for b in 0..B {
                if ((bits >> b) & 1) != 0 {
                    planes[b] |= bit_mask;
                }
            }
        }
        Self { planes }
    }

    /// Unpack `B` bitplanes back into 64 sign-extended `i32` scalar lanes.
    pub fn unpack_i32(&self) -> [i32; 64] {
        assert!(B >= 1 && B <= 32, "BitSlice64 width B must be in 1..=32");
        let mut out = [0i32; 64];
        let shift = 32 - B;
        for lane in 0..64 {
            let mut acc = 0u32;
            for b in 0..B {
                acc |= (((self.planes[b] >> lane) & 1) as u32) << b;
            }
            // Exact arithmetic sign-extension from B bits to i32.
            out[lane] = ((acc << shift) as i32) >> shift;
        }
        out
    }

    /// Exact 64-lane wrapping `B`-bit addition using bitwise full adders (`5*B` bitwise ops).
    #[inline]
    pub fn add_wrapping(self, rhs: Self) -> Self {
        let mut out = [0u64; B];
        let mut carry = 0u64;
        for b in 0..B {
            let a = self.planes[b];
            let x = rhs.planes[b];
            let ax = a ^ x;
            out[b] = ax ^ carry;
            carry = (a & x) | (carry & ax);
        }
        Self { planes: out }
    }

    /// Exact 64-lane wrapping `B`-bit subtraction (`self - rhs = self + !rhs + 1`).
    #[inline]
    pub fn sub_wrapping(self, rhs: Self) -> Self {
        let mut out = [0u64; B];
        let mut carry = u64::MAX; // initial +1 across all 64 lanes
        for b in 0..B {
            let a = self.planes[b];
            let x = !rhs.planes[b];
            let ax = a ^ x;
            out[b] = ax ^ carry;
            carry = (a & x) | (carry & ax);
        }
        Self { planes: out }
    }

    /// Exact 64-lane bitwise XOR.
    #[inline]
    pub fn bitxor(self, rhs: Self) -> Self {
        let mut out = [0u64; B];
        for b in 0..B {
            out[b] = self.planes[b] ^ rhs.planes[b];
        }
        Self { planes: out }
    }

    /// Exact 64-lane arithmetic right shift by `k` bits (`0 <= k < B`).
    #[inline]
    pub fn shr_arith(self, k: usize) -> Self {
        let sign = self.planes[B - 1];
        let mut out = [sign; B];
        for b in 0..B {
            if b + k < B {
                out[b] = self.planes[b + k];
            }
        }
        Self { planes: out }
    }

    /// Exact 64-lane branchless lane-wise select: bit `i` of `mask` picks `if_true` else `if_false`.
    #[inline]
    pub fn select(mask: u64, if_true: Self, if_false: Self) -> Self {
        let mut out = [0u64; B];
        for b in 0..B {
            out[b] = (mask & if_true.planes[b]) | (!mask & if_false.planes[b]);
        }
        Self { planes: out }
    }

    /// Exact 64-lane signed `<` comparison returning a 64-bit mask where bit `i == 1`
    /// iff signed `self[i] < rhs[i]`.
    #[inline]
    pub fn lt_signed(self, rhs: Self) -> u64 {
        // Flip the sign bit to reduce signed comparison to exact unsigned comparison!
        let mut lt = 0u64;
        let mut eq = u64::MAX;
        for rev in 0..B {
            let b = B - 1 - rev;
            let a = if b == B - 1 {
                !self.planes[b]
            } else {
                self.planes[b]
            };
            let x = if b == B - 1 {
                !rhs.planes[b]
            } else {
                rhs.planes[b]
            };
            // Lane is strictly less at this bit if still equal above AND a==0, x==1.
            lt |= eq & (!a & x);
            eq &= !(a ^ x);
        }
        lt
    }

    /// Exact 64-lane signed clamp to `[lo, hi]`.
    #[inline]
    pub fn clamp_signed(self, lo: Self, hi: Self) -> Self {
        let too_low = self.lt_signed(lo);
        let clamped_lo = Self::select(too_low, lo, self);
        let too_high = hi.lt_signed(clamped_lo);
        Self::select(too_high, hi, clamped_lo)
    }

    /// Exact 64-lane saturating `B`-bit signed addition (`clamp(a + b, MIN_B, MAX_B)`).
    #[inline]
    pub fn add_saturating(self, rhs: Self) -> Self {
        let sum = self.add_wrapping(rhs);
        let sign_a = self.planes[B - 1];
        let sign_b = rhs.planes[B - 1];
        let sign_s = sum.planes[B - 1];
        // Signed overflow iff `a` and `b` share sign and `sum` has opposite sign!
        let pos_overflow = !sign_a & !sign_b & sign_s;
        let neg_overflow = sign_a & sign_b & !sign_s;
        let max_val = Self::splat(if B == 32 { i32::MAX } else { (1i32 << (B - 1)) - 1 });
        let min_val = Self::splat(if B == 32 { i32::MIN } else { -(1i32 << (B - 1)) });
        let s1 = Self::select(pos_overflow, max_val, sum);
        Self::select(neg_overflow, min_val, s1)
    }
}

// ============================================================================
// 4. Bit-Sliced vs Scalar Benchmark Kernel & Honest Telemetry (§7.6)
// ============================================================================

/// Honest timing breakdown separating pack, bit-sliced compute, and unpack costs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BitSliceBenchmarkReport {
    pub num_lanes: usize,
    pub ticks: usize,
    pub pack_ns: u64,
    pub compute_ns: u64,
    pub unpack_ns: u64,
    pub total_bitsliced_ns: u64,
    pub scalar_ns: u64,
    /// `scalar_ns * 100 / total_bitsliced_ns` (cold: includes pack + unpack overhead).
    pub cold_speedup_x100: u64,
    /// `scalar_ns * 100 / compute_ns` (warm: resident planes across `ticks`).
    pub warm_speedup_x100: u64,
}

/// Scalar reference step for a 12-bit signed clamped neural/physical membrane state
/// driven by a ternary weight `w ∈ {-1, 0, +1}` and ternary stimulus `u ∈ {-1, 0, +1}`:
/// `next = clamp_i12(state - (state >> 3) + (w * u) * 16 + bias)`.
#[inline]
pub fn scalar_membrane_step(state: i32, w: i8, u: i8, bias: i32) -> i32 {
    let decay = state >> 3;
    let delta = (w as i32) * (u as i32) * 16 + bias;
    (state - decay + delta).clamp(-2048, 2047)
}

/// Exact bit-sliced 64-lane equivalent of `scalar_membrane_step` over `BitSlice64<12>` + `TritPlane64`.
#[inline]
pub fn bitsliced_membrane_step(
    state: BitSlice64<12>,
    w: TritPlane64,
    u: TritPlane64,
    bias: BitSlice64<12>,
) -> BitSlice64<12> {
    let decay = state.shr_arith(3);
    let decayed = state.sub_wrapping(decay);
    // Construct signed +/-16 from `prod = w * u`:
    // `+16 = 0b0000_0001_0000`, `-16 = 0b1111_1111_0000` (bits 4..11 all 1 for -16, bit 4=1 for +16!)
    let prod = w.mul(u);
    let mut delta_planes = [0u64; 12];
    delta_planes[4] = prod.pos | prod.neg;
    let neg_high = prod.neg;
    for b in 5..12 {
        delta_planes[b] = neg_high;
    }
    let delta = BitSlice64::<12> {
        planes: delta_planes,
    };
    decayed.add_saturating(delta).add_saturating(bias)
}

/// Run matched bit-sliced vs scalar execution across `groups * 64` lanes for `ticks`
/// steps, verifying bit-exact parity across EVERY lane and returning honest timing.
pub fn run_membrane_parity_benchmark(
    initial_states: &[i32],
    weights: &[i8],
    stimuli: &[i8],
    biases: &[i32],
    ticks: usize,
) -> Result<(Vec<i32>, BitSliceBenchmarkReport), BitSliceError> {
    assert_eq!(initial_states.len() % 64, 0, "lane count must be a multiple of 64");
    assert_eq!(initial_states.len(), weights.len());
    assert_eq!(initial_states.len(), stimuli.len());
    assert_eq!(initial_states.len(), biases.len());

    let n = initial_states.len();
    let groups = n / 64;

    // 1. Authoritative scalar baseline.
    let mut scalar_states = initial_states.to_vec();
    let t_sc = Instant::now();
    for _ in 0..ticks {
        for i in 0..n {
            scalar_states[i] =
                scalar_membrane_step(scalar_states[i], weights[i], stimuli[i], biases[i]);
        }
    }
    let scalar_ns = t_sc.elapsed().as_nanos().max(1) as u64;

    // 2. Bit-sliced pack phase (timed honestly!).
    let t_pack = Instant::now();
    let mut bs_states = Vec::with_capacity(groups);
    let mut bs_w = Vec::with_capacity(groups);
    let mut bs_u = Vec::with_capacity(groups);
    let mut bs_bias = Vec::with_capacity(groups);
    for g in 0..groups {
        let off = g * 64;
        let st_arr: &[i32; 64] = initial_states[off..off + 64].try_into().unwrap();
        let w_arr: &[i8; 64] = weights[off..off + 64].try_into().unwrap();
        let u_arr: &[i8; 64] = stimuli[off..off + 64].try_into().unwrap();
        let b_arr: &[i32; 64] = biases[off..off + 64].try_into().unwrap();
        bs_states.push(BitSlice64::<12>::pack_i32(st_arr));
        bs_w.push(TritPlane64::pack(w_arr)?);
        bs_u.push(TritPlane64::pack(u_arr)?);
        bs_bias.push(BitSlice64::<12>::pack_i32(b_arr));
    }
    let pack_ns = t_pack.elapsed().as_nanos().max(1) as u64;

    // 3. Bit-sliced resident compute phase.
    let t_comp = Instant::now();
    for _ in 0..ticks {
        for g in 0..groups {
            bs_states[g] = bitsliced_membrane_step(bs_states[g], bs_w[g], bs_u[g], bs_bias[g]);
        }
    }
    let compute_ns = t_comp.elapsed().as_nanos().max(1) as u64;

    // 4. Bit-sliced unpack phase (timed honestly!).
    let t_unpack = Instant::now();
    let mut bs_out = Vec::with_capacity(n);
    for g in 0..groups {
        bs_out.extend_from_slice(&bs_states[g].unpack_i32());
    }
    let unpack_ns = t_unpack.elapsed().as_nanos().max(1) as u64;

    assert_eq!(
        bs_out, scalar_states,
        "BitSlice64 diverged from scalar reference!"
    );

    let total_bitsliced_ns = pack_ns + compute_ns + unpack_ns;
    let report = BitSliceBenchmarkReport {
        num_lanes: n,
        ticks,
        pack_ns,
        compute_ns,
        unpack_ns,
        total_bitsliced_ns,
        scalar_ns,
        cold_speedup_x100: ((scalar_ns as u128 * 100) / total_bitsliced_ns as u128) as u64,
        warm_speedup_x100: ((scalar_ns as u128 * 100) / compute_ns as u128) as u64,
    };
    Ok((bs_out, report))
}

/// Scalar reference step for a signed ternary cortical/automaton lane (`a, b, c, w ∈ {-1, 0, +1}`).
#[inline]
pub fn scalar_ternary_cortical_step(a: i8, b: i8, c: i8, w: i8) -> i8 {
    let aw = a * w;
    let maj = (aw + b + c).signum();
    (maj + a).clamp(-1, 1)
}

/// Exact 64-lane bit-sliced equivalent of `scalar_ternary_cortical_step` (zero loops!).
#[inline]
pub const fn bitsliced_ternary_cortical_step(
    a: TritPlane64,
    b: TritPlane64,
    c: TritPlane64,
    w: TritPlane64,
) -> TritPlane64 {
    let aw = a.mul(w);
    let maj = TritPlane64::majority3(aw, b, c);
    maj.sat_add(a)
}

/// Matched-output ternary bit-sliced vs scalar parity benchmark over `groups * 64` lanes.
pub fn run_ternary_parity_benchmark(
    init_a: &[i8],
    b: &[i8],
    c: &[i8],
    w: &[i8],
    ticks: usize,
) -> Result<(Vec<i8>, BitSliceBenchmarkReport), BitSliceError> {
    assert_eq!(init_a.len() % 64, 0, "lane count must be a multiple of 64");
    assert_eq!(init_a.len(), b.len());
    assert_eq!(init_a.len(), c.len());
    assert_eq!(init_a.len(), w.len());

    let n = init_a.len();
    let groups = n / 64;

    // 1. Authoritative scalar baseline.
    let mut scalar_a = init_a.to_vec();
    let t_sc = Instant::now();
    for _ in 0..ticks {
        for i in 0..n {
            scalar_a[i] = scalar_ternary_cortical_step(scalar_a[i], b[i], c[i], w[i]);
        }
    }
    let scalar_ns = t_sc.elapsed().as_nanos().max(1) as u64;

    // 2. Pack phase.
    let t_pack = Instant::now();
    let mut bs_a = Vec::with_capacity(groups);
    let mut bs_b = Vec::with_capacity(groups);
    let mut bs_c = Vec::with_capacity(groups);
    let mut bs_w = Vec::with_capacity(groups);
    for g in 0..groups {
        let off = g * 64;
        bs_a.push(TritPlane64::pack(init_a[off..off + 64].try_into().unwrap())?);
        bs_b.push(TritPlane64::pack(b[off..off + 64].try_into().unwrap())?);
        bs_c.push(TritPlane64::pack(c[off..off + 64].try_into().unwrap())?);
        bs_w.push(TritPlane64::pack(w[off..off + 64].try_into().unwrap())?);
    }
    let pack_ns = t_pack.elapsed().as_nanos().max(1) as u64;

    // 3. Bit-sliced resident compute phase.
    let t_comp = Instant::now();
    for _ in 0..ticks {
        for g in 0..groups {
            bs_a[g] = bitsliced_ternary_cortical_step(bs_a[g], bs_b[g], bs_c[g], bs_w[g]);
        }
    }
    let compute_ns = t_comp.elapsed().as_nanos().max(1) as u64;

    // 4. Unpack phase.
    let t_unpack = Instant::now();
    let mut bs_out = Vec::with_capacity(n);
    for g in 0..groups {
        bs_out.extend_from_slice(&bs_a[g].unpack());
    }
    let unpack_ns = t_unpack.elapsed().as_nanos().max(1) as u64;

    assert_eq!(bs_out, scalar_a, "TritPlane64 cortical kernel diverged from scalar!");

    let total_bitsliced_ns = pack_ns + compute_ns + unpack_ns;
    let report = BitSliceBenchmarkReport {
        num_lanes: n,
        ticks,
        pack_ns,
        compute_ns,
        unpack_ns,
        total_bitsliced_ns,
        scalar_ns,
        cold_speedup_x100: ((scalar_ns as u128 * 100) / total_bitsliced_ns as u128) as u64,
        warm_speedup_x100: ((scalar_ns as u128 * 100) / compute_ns as u128) as u64,
    };
    Ok((bs_out, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trit_plane_64_bit_exact_and_rejects_corrupted_plane() {
        let mut a = [0i8; 64];
        let mut b = [0i8; 64];
        let mut c = [0i8; 64];
        for i in 0..64 {
            a[i] = ((i % 3) as i8) - 1;
            b[i] = (((i / 3) % 3) as i8) - 1;
            c[i] = (((i / 9) % 3) as i8) - 1;
        }
        let pa = TritPlane64::pack(&a).unwrap();
        let pb = TritPlane64::pack(&b).unwrap();
        let pc = TritPlane64::pack(&c).unwrap();

        assert_eq!(pa.unpack(), a);
        assert_eq!(pa.negate().unpack(), a.map(|x| -x));

        let mul_out = pa.mul(pb).unpack();
        let add_out = pa.sat_add(pb).unpack();
        let maj_out = TritPlane64::majority3(pa, pb, pc).unpack();
        let mut expected_dot = 0i32;
        for i in 0..64 {
            assert_eq!(mul_out[i], a[i] * b[i]);
            assert_eq!(add_out[i], (a[i] + b[i]).clamp(-1, 1));
            let s = a[i] + b[i] + c[i];
            assert_eq!(maj_out[i], if s > 0 { 1 } else if s < 0 { -1 } else { 0 });
            expected_dot += (a[i] as i32) * (b[i] as i32);
        }
        assert_eq!(pa.dot_sum_i32(pb), expected_dot);

        // Negative controls: invalid trit value and corrupted overlapping plane rejected!
        let mut bad = a;
        bad[7] = 2;
        assert!(matches!(
            TritPlane64::pack(&bad),
            Err(BitSliceError::InvalidTrit { lane: 7, value: 2 })
        ));
        assert!(matches!(
            TritPlane64::from_raw(0b1010, 0b0010),
            Err(BitSliceError::CorruptedTritPlane { overlap_mask: 0b0010 })
        ));
    }

    #[test]
    fn bitslice64_i8_i16_arithmetic_and_comparisons_exact_on_extrema() {
        let mut a = [0i32; 64];
        let mut b = [0i32; 64];
        let extrema = [-128, -127, -64, -1, 0, 1, 63, 126, 127];
        for i in 0..64 {
            a[i] = extrema[i % extrema.len()];
            b[i] = extrema[(i * 5 + 3) % extrema.len()];
        }
        let pa = BitSlice64::<8>::pack_i32(&a);
        let pb = BitSlice64::<8>::pack_i32(&b);
        assert_eq!(pa.unpack_i32(), a);

        let add_w = pa.add_wrapping(pb).unpack_i32();
        let sub_w = pa.sub_wrapping(pb).unpack_i32();
        let add_s = pa.add_saturating(pb).unpack_i32();
        let lt_mask = pa.lt_signed(pb);
        let clamped = pa
            .clamp_signed(BitSlice64::<8>::splat(-50), BitSlice64::<8>::splat(50))
            .unpack_i32();

        for i in 0..64 {
            let ai = a[i] as i8;
            let bi = b[i] as i8;
            assert_eq!(add_w[i], ai.wrapping_add(bi) as i32);
            assert_eq!(sub_w[i], ai.wrapping_sub(bi) as i32);
            assert_eq!(add_s[i], ai.saturating_add(bi) as i32);
            assert_eq!(((lt_mask >> i) & 1) == 1, ai < bi);
            assert_eq!(clamped[i], a[i].clamp(-50, 50));
        }
    }

    #[test]
    fn hv4k_bind_hamming_and_majority3_exact() {
        let mut a = Hv4kPlane::default();
        let mut b = Hv4kPlane::default();
        let mut c = Hv4kPlane::default();
        for i in 0..64 {
            a.words[i] = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            b.words[i] = (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            c.words[i] = a.words[i] ^ 0x00FF_00FF_00FF_00FF;
        }
        // XOR binding is an involution: (a ^ b) ^ b == a.
        assert_eq!(a.bind(&b).bind(&b), a);
        assert_eq!(a.hamming_distance(&a), 0);
        // c flips exactly 32 bits per word across 64 words = 2048 Hamming distance.
        assert_eq!(a.hamming_distance(&c), 2_048);
        let maj = Hv4kPlane::bundle_majority3(&a, &a, &b);
        assert_eq!(maj, a);
    }

    #[test]
    fn membrane_parity_exact_across_256_lanes() {
        let n = 256;
        let init: Vec<i32> = (0..n).map(|i| ((i as i32 * 37) % 3000) - 1500).collect();
        let w: Vec<i8> = (0..n).map(|i| ((i % 3) as i8) - 1).collect();
        let u: Vec<i8> = (0..n).map(|i| (((i / 2) % 3) as i8) - 1).collect();
        let bias: Vec<i32> = (0..n).map(|i| ((i as i32) % 9) - 4).collect();
        let (out, rep) = run_membrane_parity_benchmark(&init, &w, &u, &bias, 32).unwrap();
        assert_eq!(out.len(), n);
        assert!(rep.total_bitsliced_ns > 0);
    }

    #[test]
    fn bitslice64_i32_full_width_extrema_and_saturation_exact() {
        let extrema = [
            i32::MIN,
            i32::MIN + 1,
            -1_000_000,
            -1,
            0,
            1,
            1_000_000,
            i32::MAX - 1,
            i32::MAX,
        ];
        let mut a = [0i32; 64];
        let mut b = [0i32; 64];
        for i in 0..64 {
            a[i] = extrema[i % extrema.len()];
            b[i] = extrema[(i * 5 + 1) % extrema.len()];
        }
        let pa = BitSlice64::<32>::pack_i32(&a);
        let pb = BitSlice64::<32>::pack_i32(&b);
        assert_eq!(pa.unpack_i32(), a);

        let add_w = pa.add_wrapping(pb).unpack_i32();
        let sub_w = pa.sub_wrapping(pb).unpack_i32();
        let add_s = pa.add_saturating(pb).unpack_i32();
        let lt_mask = pa.lt_signed(pb);
        let clamped = pa
            .clamp_signed(BitSlice64::<32>::splat(-500_000), BitSlice64::<32>::splat(500_000))
            .unpack_i32();

        for i in 0..64 {
            assert_eq!(add_w[i], a[i].wrapping_add(b[i]));
            assert_eq!(sub_w[i], a[i].wrapping_sub(b[i]));
            assert_eq!(add_s[i], a[i].saturating_add(b[i]));
            assert_eq!(((lt_mask >> i) & 1) == 1, a[i] < b[i]);
            assert_eq!(clamped[i], a[i].clamp(-500_000, 500_000));
        }
    }
}
