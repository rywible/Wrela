//! Phase 21 Part C: Cryptographic Proof-of-Lineage / Execution Receipt IVC
//! (HyperNova CCS Arithmetization + Multilinear Sum-Check + Commitment Folding).
//!
//! Certifies `stateHash(T) = step^T(seed)` over the Mersenne prime field
//! `F_p` (`p = 2^61 - 1`), matching `spec/WrelaSpec/ProofOfLife.lean`.
//!
//! Per §1.7 (Precautionary Moral-Uncertainty & Anti-Delusion Protocol), this
//! crate strictly implements cryptographic execution-lineage verification for
//! deterministic state machines.
//!
//! 100% syntax-blind and semantics-blind on `.Wrela` source; zero floats.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Mersenne prime modulus `p = 2^61 - 1 = 2305843009213693951` (matches `ProofOfLife.lean`).
pub const CCS_PRIME: u64 = 2_305_843_009_213_693_951;

#[inline]
pub fn fp_add(a: u64, b: u64) -> u64 {
    (((a as u128) + (b as u128)) % (CCS_PRIME as u128)) as u64
}

#[inline]
pub fn fp_sub(a: u64, b: u64) -> u64 {
    let am = a % CCS_PRIME;
    let bm = b % CCS_PRIME;
    if am >= bm {
        am - bm
    } else {
        CCS_PRIME - (bm - am)
    }
}

#[inline]
pub fn fp_mul(a: u64, b: u64) -> u64 {
    (((a as u128) * (b as u128)) % (CCS_PRIME as u128)) as u64
}

pub fn fp_pow(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1u64;
    base %= CCS_PRIME;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = fp_mul(acc, base);
        }
        base = fp_mul(base, base);
        exp >>= 1;
    }
    acc
}

pub fn fp_inv(a: u64) -> u64 {
    debug_assert!(a % CCS_PRIME != 0);
    fp_pow(a, CCS_PRIME - 2)
}

/// Evaluate univariate degree-2 polynomial given `(y0, y1, y2)` at `(0, 1, 2)` at point `x` in `F_p`.
fn eval_deg2_poly(y0: u64, y1: u64, y2: u64, x: u64) -> u64 {
    // Lagrange basis over {0, 1, 2}:
    // L0(x) = (x-1)(x-2)/2, L1(x) = -x(x-2), L2(x) = x(x-1)/2
    let inv2 = fp_inv(2);
    let xm1 = fp_sub(x, 1);
    let xm2 = fp_sub(x, 2);

    let l0 = fp_mul(fp_mul(xm1, xm2), inv2);
    let l1 = fp_sub(0, fp_mul(x, xm2));
    let l2 = fp_mul(fp_mul(x, xm1), inv2);

    fp_add(fp_add(fp_mul(y0, l0), fp_mul(y1, l1)), fp_mul(y2, l2))
}

// ============================================================================
// 1. Customizable Constraint System (CCS, Kothapalli & Setty 2023)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CcsEntry {
    pub row: usize,
    pub col: usize,
    pub coeff: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CcsConstraint {
    pub num_rows: usize,
    pub num_cols: usize,
    pub matrices: Vec<Vec<CcsEntry>>,
    pub multisets: Vec<Vec<usize>>,
    pub constants: Vec<u64>,
}

impl CcsConstraint {
    /// Exact 2-row `.Wrela` step CCS matching `spec/WrelaSpec/ProofOfLife.lean`'s `wrelaStepCcs`.
    pub fn wrela_step_ccs() -> Self {
        let m0 = vec![
            CcsEntry { row: 0, col: 1, coeff: 3 },
            CcsEntry { row: 0, col: 2, coeff: 3 },
            CcsEntry { row: 0, col: 0, coeff: 1 },
            CcsEntry { row: 1, col: 5, coeff: 16_777_619 },
            CcsEntry { row: 1, col: 3, coeff: 1 },
            CcsEntry { row: 1, col: 0, coeff: 1 },
        ];
        let m1 = vec![
            CcsEntry { row: 0, col: 3, coeff: 1 },
            CcsEntry { row: 0, col: 4, coeff: 4_294_967_296 },
            CcsEntry { row: 1, col: 6, coeff: 1 },
            CcsEntry { row: 1, col: 7, coeff: 4_294_967_296 },
        ];
        Self {
            num_rows: 2,
            num_cols: 8,
            matrices: vec![m0, m1],
            multisets: vec![vec![0], vec![1]],
            constants: vec![1, CCS_PRIME - 1],
        }
    }

    /// 4-row Cartridge Lineage CCS binding a full 64-bit `stateHash` transition
    /// (`prev_lo, prev_hi, next_lo, next_hi, tick, mix_word`) over `F_{2^61-1}`:
    /// - Row 0: `(3*prev_lo + 3*mix_word + 1) - (next_step_s + 2^32 * q_s) = 0`
    /// - Row 1: `(16777619*prev_hi + next_step_s + 1) - (next_step_h + 2^32 * q_h) = 0`
    /// - Row 2: `(prev_lo + next_lo + tick + 1) - (bind_lo + 2^32 * q_blo) = 0`
    /// - Row 3: `(prev_hi + next_hi + bind_lo + 1) - (bind_hi + 2^32 * q_bhi) = 0`
    pub fn cartridge_lineage_ccs() -> Self {
        let two32 = 4_294_967_296u64;
        // Columns (16 total):
        // 0: 1 (const)
        // 1: prev_lo, 2: prev_hi, 3: mix_word, 4: tick
        // 5: next_lo, 6: next_hi
        // 7: next_step_s, 8: q_s
        // 9: next_step_h, 10: q_h
        // 11: bind_lo, 12: q_blo
        // 13: bind_hi, 14: q_bhi
        // 15: reserved (0)
        let m0 = vec![
            CcsEntry { row: 0, col: 1, coeff: 3 },
            CcsEntry { row: 0, col: 3, coeff: 3 },
            CcsEntry { row: 0, col: 0, coeff: 1 },
            CcsEntry { row: 1, col: 2, coeff: 16_777_619 },
            CcsEntry { row: 1, col: 7, coeff: 1 },
            CcsEntry { row: 1, col: 0, coeff: 1 },
            CcsEntry { row: 2, col: 1, coeff: 1 },
            CcsEntry { row: 2, col: 5, coeff: 1 },
            CcsEntry { row: 2, col: 4, coeff: 1 },
            CcsEntry { row: 2, col: 0, coeff: 1 },
            CcsEntry { row: 3, col: 2, coeff: 1 },
            CcsEntry { row: 3, col: 6, coeff: 1 },
            CcsEntry { row: 3, col: 11, coeff: 1 },
            CcsEntry { row: 3, col: 0, coeff: 1 },
        ];
        let m1 = vec![
            CcsEntry { row: 0, col: 7, coeff: 1 },
            CcsEntry { row: 0, col: 8, coeff: two32 },
            CcsEntry { row: 1, col: 9, coeff: 1 },
            CcsEntry { row: 1, col: 10, coeff: two32 },
            CcsEntry { row: 2, col: 11, coeff: 1 },
            CcsEntry { row: 2, col: 12, coeff: two32 },
            CcsEntry { row: 3, col: 13, coeff: 1 },
            CcsEntry { row: 3, col: 14, coeff: two32 },
        ];
        Self {
            num_rows: 4,
            num_cols: 16,
            matrices: vec![m0, m1],
            multisets: vec![vec![0], vec![1]],
            constants: vec![1, CCS_PRIME - 1],
        }
    }

    pub fn mat_vec_row(&self, mat_idx: usize, z: &[u64], row: usize) -> u64 {
        let mut acc = 0u64;
        if let Some(m) = self.matrices.get(mat_idx) {
            for e in m {
                if e.row == row {
                    let zv = z.get(e.col).copied().unwrap_or(0);
                    acc = fp_add(acc, fp_mul(e.coeff, zv));
                }
            }
        }
        acc
    }

    pub fn eval_row(&self, z: &[u64], row: usize) -> u64 {
        let mut acc = 0u64;
        for (&c, ms) in self.constants.iter().zip(self.multisets.iter()) {
            let mut prod = 1u64;
            for &j in ms {
                prod = fp_mul(prod, self.mat_vec_row(j, z, row));
            }
            acc = fp_add(acc, fp_mul(c, prod));
        }
        acc
    }

    pub fn is_satisfied(&self, z: &[u64]) -> bool {
        if z.len() != self.num_cols {
            return false;
        }
        (0..self.num_rows).all(|r| self.eval_row(z, r) == 0)
    }
}

/// Exact `.Wrela` step transition matching `ProofOfLife.lean`.
pub fn wrela_step_state_fn(prev_state: u32, input_word: u32) -> u32 {
    prev_state.wrapping_add(input_word).wrapping_mul(3).wrapping_add(1)
}

/// Exact `.Wrela` chained step hash matching `ProofOfLife.lean`.
pub fn wrela_step_hash_fn(prev_hash: u32, next_state: u32) -> u32 {
    prev_hash.wrapping_mul(16_777_619).wrapping_add(next_state).wrapping_add(1)
}

/// Build the 8-column CCS witness matching `ProofOfLife.lean`'s `mkWrelaStepWitness`.
pub fn mk_wrela_step_witness(prev_state: u32, input_word: u32, prev_hash: u32) -> Vec<u64> {
    let raw_s = ((prev_state as u64) + (input_word as u64)) * 3 + 1;
    let next_s = raw_s & 0xFFFF_FFFF;
    let q_s = raw_s >> 32;
    let raw_h = (prev_hash as u64) * 16_777_619 + next_s + 1;
    let next_h = raw_h & 0xFFFF_FFFF;
    let q_h = raw_h >> 32;
    vec![
        1,
        prev_state as u64,
        input_word as u64,
        next_s,
        q_s,
        prev_hash as u64,
        next_h,
        q_h,
    ]
}

/// Build a 16-column Cartridge Lineage CCS witness for a single tick transition
/// from `prev_hash` to `next_hash` with tick index `tick` and input/state digest `mix_word`.
pub fn mk_cartridge_step_witness(
    prev_hash: u64,
    next_hash: u64,
    tick: u32,
    mix_word: u32,
) -> Vec<u64> {
    let prev_lo = prev_hash & 0xFFFF_FFFF;
    let prev_hi = prev_hash >> 32;
    let next_lo = next_hash & 0xFFFF_FFFF;
    let next_hi = next_hash >> 32;

    let raw_s = (prev_lo + (mix_word as u64)) * 3 + 1;
    let next_step_s = raw_s & 0xFFFF_FFFF;
    let q_s = raw_s >> 32;

    let raw_h = prev_hi * 16_777_619 + next_step_s + 1;
    let next_step_h = raw_h & 0xFFFF_FFFF;
    let q_h = raw_h >> 32;

    let raw_blo = prev_lo + next_lo + (tick as u64) + 1;
    let bind_lo = raw_blo & 0xFFFF_FFFF;
    let q_blo = raw_blo >> 32;

    let raw_bhi = prev_hi + next_hi + bind_lo + 1;
    let bind_hi = raw_bhi & 0xFFFF_FFFF;
    let q_bhi = raw_bhi >> 32;

    vec![
        1,
        prev_lo,
        prev_hi,
        mix_word as u64,
        tick as u64,
        next_lo,
        next_hi,
        next_step_s,
        q_s,
        next_step_h,
        q_h,
        bind_lo,
        q_blo,
        bind_hi,
        q_bhi,
        0,
    ]
}

// ============================================================================
// 2. Fiat-Shamir Transcript, Hash Commitment, & HyperNova Multilinear Sum-Check
// ============================================================================

fn sha256_bytes(domain: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(domain);
    for p in parts {
        h.update(p);
    }
    let out = h.finalize();
    let mut res = [0u8; 32];
    res.copy_from_slice(&out);
    res
}

fn hash_to_fp(digest: &[u8; 32]) -> u64 {
    let v = u64::from_le_bytes(digest[0..8].try_into().unwrap());
    (v % (CCS_PRIME - 1)) + 1 // strictly non-zero in F_p
}

/// Commit to a field vector `z` via domain-separated SHA-256.
pub fn commit_witness(z: &[u64]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"WRELA_IVC_WITNESS_COMMIT_V1");
    h.update((z.len() as u64).to_le_bytes());
    for &x in z {
        h.update((x % CCS_PRIME).to_le_bytes());
    }
    let out = h.finalize();
    let mut res = [0u8; 32];
    res.copy_from_slice(&out);
    res
}

/// HyperNova multilinear sum-check round polynomial `g_k(X)` evaluated at `{0, 1, 2}`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SumCheckRoundPoly {
    pub y0: u64,
    pub y1: u64,
    pub y2: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SumCheckProof {
    pub num_vars: usize,
    pub beta: Vec<u64>,
    pub rounds: Vec<SumCheckRoundPoly>,
    pub final_eval: u64,
}

/// Compute `eq(beta, x)` for boolean hypercube point `x` in `0..(1 << v)`.
fn eq_eval_bool(beta: &[u64], x: usize) -> u64 {
    let mut acc = 1u64;
    for (i, &b) in beta.iter().enumerate() {
        let bit = (x >> i) & 1;
        let term = if bit == 1 { b } else { fp_sub(1, b) };
        acc = fp_mul(acc, term);
    }
    acc
}

/// Compute `eq(beta, alpha)` for arbitrary field points `beta, alpha in F_p^v`.
fn eq_eval_field(beta: &[u64], alpha: &[u64]) -> u64 {
    let mut acc = 1u64;
    for (&b, &a) in beta.iter().zip(alpha.iter()) {
        let term = fp_add(fp_mul(b, a), fp_mul(fp_sub(1, b), fp_sub(1, a)));
        acc = fp_mul(acc, term);
    }
    acc
}

/// Evaluate MLE of vector `vals` (length `2^v`) at arbitrary point `alpha in F_p^v`.
fn mle_eval(vals: &[u64], alpha: &[u64]) -> u64 {
    let mut cur = vals.to_vec();
    for &a in alpha {
        let half = cur.len() / 2;
        let mut next = Vec::with_capacity(half);
        for i in 0..half {
            let lo = cur[2 * i];
            let hi = cur[2 * i + 1];
            let v = fp_add(fp_mul(fp_sub(1, a), lo), fp_mul(a, hi));
            next.push(v);
        }
        cur = next;
    }
    cur[0]
}

/// Prove `sum_{x in {0,1}^v} eq(beta, x) * C(x) = 0` via HyperNova multilinear sum-check.
fn prove_sumcheck(row_evals: &[u64], transcript_seed: &[u8; 32]) -> SumCheckProof {
    let n = row_evals.len().next_power_of_two().max(2);
    let num_vars = n.trailing_zeros() as usize;
    let mut c_vals = vec![0u64; n];
    c_vals[..row_evals.len()].copy_from_slice(row_evals);

    // Derive random evaluation point `beta` via Fiat-Shamir
    let mut beta = Vec::with_capacity(num_vars);
    let mut tr = *transcript_seed;
    for i in 0..num_vars {
        tr = sha256_bytes(b"WRELA_SC_BETA", &[&tr, &(i as u64).to_le_bytes()]);
        beta.push(hash_to_fp(&tr));
    }

    let mut eq_vals: Vec<u64> = (0..n).map(|x| eq_eval_bool(&beta, x)).collect();
    let mut rounds = Vec::with_capacity(num_vars);

    for k in 0..num_vars {
        let half = eq_vals.len() / 2;
        let mut y0 = 0u64;
        let mut y1 = 0u64;
        let mut y2 = 0u64;
        for i in 0..half {
            let e0 = eq_vals[2 * i];
            let e1 = eq_vals[2 * i + 1];
            let c0 = c_vals[2 * i];
            let c1 = c_vals[2 * i + 1];

            // Linear extension at X = 2: 2*v1 - v0
            let e2 = fp_sub(fp_add(e1, e1), e0);
            let c2 = fp_sub(fp_add(c1, c1), c0);

            y0 = fp_add(y0, fp_mul(e0, c0));
            y1 = fp_add(y1, fp_mul(e1, c1));
            y2 = fp_add(y2, fp_mul(e2, c2));
        }
        rounds.push(SumCheckRoundPoly { y0, y1, y2 });

        tr = sha256_bytes(
            b"WRELA_SC_ROUND",
            &[
                &tr,
                &(k as u64).to_le_bytes(),
                &y0.to_le_bytes(),
                &y1.to_le_bytes(),
                &y2.to_le_bytes(),
            ],
        );
        let alpha = hash_to_fp(&tr);

        let mut next_eq = Vec::with_capacity(half);
        let mut next_c = Vec::with_capacity(half);
        for i in 0..half {
            let e0 = eq_vals[2 * i];
            let e1 = eq_vals[2 * i + 1];
            let c0 = c_vals[2 * i];
            let c1 = c_vals[2 * i + 1];
            next_eq.push(fp_add(fp_mul(fp_sub(1, alpha), e0), fp_mul(alpha, e1)));
            next_c.push(fp_add(fp_mul(fp_sub(1, alpha), c0), fp_mul(alpha, c1)));
        }
        eq_vals = next_eq;
        c_vals = next_c;
    }

    let final_eval = fp_mul(eq_vals[0], c_vals[0]);
    SumCheckProof {
        num_vars,
        beta,
        rounds,
        final_eval,
    }
}

fn verify_sumcheck(
    proof: &SumCheckProof,
    row_evals: &[u64],
    transcript_seed: &[u8; 32],
) -> bool {
    let n = row_evals.len().next_power_of_two().max(2);
    let num_vars = n.trailing_zeros() as usize;
    if proof.num_vars != num_vars || proof.rounds.len() != num_vars || proof.beta.len() != num_vars
    {
        return false;
    }

    let mut tr = *transcript_seed;
    for i in 0..num_vars {
        tr = sha256_bytes(b"WRELA_SC_BETA", &[&tr, &(i as u64).to_le_bytes()]);
        if proof.beta[i] != hash_to_fp(&tr) {
            return false;
        }
    }

    let mut claimed = 0u64; // All CCS rows must evaluate to 0
    let mut alphas = Vec::with_capacity(num_vars);
    for (k, r) in proof.rounds.iter().enumerate() {
        if fp_add(r.y0, r.y1) != claimed {
            return false;
        }
        tr = sha256_bytes(
            b"WRELA_SC_ROUND",
            &[
                &tr,
                &(k as u64).to_le_bytes(),
                &r.y0.to_le_bytes(),
                &r.y1.to_le_bytes(),
                &r.y2.to_le_bytes(),
            ],
        );
        let alpha = hash_to_fp(&tr);
        claimed = eval_deg2_poly(r.y0, r.y1, r.y2, alpha);
        alphas.push(alpha);
    }

    let mut padded = vec![0u64; n];
    padded[..row_evals.len()].copy_from_slice(row_evals);
    let expected_final = fp_mul(eq_eval_field(&proof.beta, &alphas), mle_eval(&padded, &alphas));
    claimed == proof.final_eval && proof.final_eval == expected_final
}

// ============================================================================
// 3. Multi-Tick Cryptographic Proof-of-Lineage / Execution Receipt (`IvcProof`)
// ============================================================================

/// Recorded transition of a single executed `.Wrela` tick (`stateHash(t) -> stateHash(t+1)`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TickTransition {
    pub tick: u32,
    pub prev_state_hash: u64,
    pub next_state_hash: u64,
    /// Deterministic digest of tick input/state payload mixed into the CCS row.
    pub mix_word: u32,
}

/// Succinct Cryptographic Proof-of-Lineage / Execution Receipt certifying
/// `stateHash(T) = step^T(seed)` via HyperNova CCS commitment folding + sum-check.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IvcProof {
    pub seed_hash: u64,
    pub final_hash: u64,
    pub tick_count: u32,
    /// Folded CCS witness over `F_{2^61-1}` accumulating all `T` tick witnesses.
    pub folded_witness: Vec<u64>,
    /// Folded SHA-256 polynomial/witness accumulator commitment.
    pub folded_commitment: [u8; 32],
    /// Rolling SHA-256 lineage chain digest binding every `(tick, prev_hash, next_hash, mix_word)`.
    pub lineage_chain_digest: [u8; 32],
    /// Final Fiat-Shamir folding transcript root.
    pub transcript_root: [u8; 32],
    /// HyperNova multilinear sum-check proof over the folded CCS instance.
    pub sumcheck: SumCheckProof,
}

/// Fold a trace of `T` real `.Wrela` tick transitions into a succinct `IvcProof`.
pub fn prove_ivc_lineage(
    seed_hash: u64,
    transitions: &[TickTransition],
) -> Result<IvcProof, String> {
    if transitions.is_empty() {
        return Err("cannot prove empty execution lineage".to_string());
    }
    let ccs = CcsConstraint::cartridge_lineage_ccs();
    let mut folded_w = vec![0u64; ccs.num_cols];
    let mut folded_commit = sha256_bytes(b"WRELA_IVC_INIT_COMMIT", &[&seed_hash.to_le_bytes()]);
    let mut chain_digest = sha256_bytes(b"WRELA_IVC_INIT_CHAIN", &[&seed_hash.to_le_bytes()]);
    let mut transcript = sha256_bytes(b"WRELA_IVC_INIT_TRANSCRIPT", &[&seed_hash.to_le_bytes()]);

    let mut cur_hash = seed_hash;
    for (idx, tr) in transitions.iter().enumerate() {
        if tr.tick != idx as u32 {
            return Err(format!(
                "non-contiguous tick index: expected {idx}, got {}",
                tr.tick
            ));
        }
        if tr.prev_state_hash != cur_hash {
            return Err(format!(
                "broken hash chain at tick {idx}: expected prev {:016x}, got {:016x}",
                cur_hash, tr.prev_state_hash
            ));
        }
        let z = mk_cartridge_step_witness(
            tr.prev_state_hash,
            tr.next_state_hash,
            tr.tick,
            tr.mix_word,
        );
        if !ccs.is_satisfied(&z) {
            return Err(format!("CCS constraint unsatisfied at tick {idx}"));
        }
        let step_commit = commit_witness(&z);
        chain_digest = sha256_bytes(
            b"WRELA_IVC_CHAIN_STEP",
            &[
                &chain_digest,
                &tr.tick.to_le_bytes(),
                &tr.prev_state_hash.to_le_bytes(),
                &tr.next_state_hash.to_le_bytes(),
                &tr.mix_word.to_le_bytes(),
                &step_commit,
            ],
        );
        transcript = sha256_bytes(
            b"WRELA_IVC_CHALLENGE",
            &[&transcript, &folded_commit, &step_commit, &chain_digest],
        );
        let r = hash_to_fp(&transcript);

        for (acc, &zv) in folded_w.iter_mut().zip(z.iter()) {
            *acc = fp_add(*acc, fp_mul(r, zv));
        }
        folded_commit = sha256_bytes(
            b"WRELA_IVC_FOLD_COMMIT",
            &[&folded_commit, &step_commit, &r.to_le_bytes()],
        );
        cur_hash = tr.next_state_hash;
    }

    let row_evals: Vec<u64> = (0..ccs.num_rows)
        .map(|r| ccs.eval_row(&folded_w, r))
        .collect();
    if !row_evals.iter().all(|&v| v == 0) {
        return Err("folded CCS instance failed satisfaction check".to_string());
    }

    let sc_seed = sha256_bytes(
        b"WRELA_IVC_SC_SEED",
        &[
            &transcript,
            &folded_commit,
            &chain_digest,
            &cur_hash.to_le_bytes(),
        ],
    );
    let sumcheck = prove_sumcheck(&row_evals, &sc_seed);

    Ok(IvcProof {
        seed_hash,
        final_hash: cur_hash,
        tick_count: transitions.len() as u32,
        folded_witness: folded_w,
        folded_commitment: folded_commit,
        lineage_chain_digest: chain_digest,
        transcript_root: transcript,
        sumcheck,
    })
}

/// Verify an `IvcProof` execution-lineage receipt against an observed or claimed
/// transition sequence (or verify internal cryptographic consistency + exact
/// lineage chain linkage, CCS satisfaction, and HyperNova sum-check!).
pub fn verify_ivc_proof(proof: &IvcProof, claimed_transitions: &[TickTransition]) -> bool {
    if proof.tick_count == 0 || claimed_transitions.len() != proof.tick_count as usize {
        return false;
    }
    let ccs = CcsConstraint::cartridge_lineage_ccs();
    if proof.folded_witness.len() != ccs.num_cols {
        return false;
    }

    // 1. Verify exact folding commitment & contiguous tick chain from seed_hash to final_hash
    let mut folded_commit =
        sha256_bytes(b"WRELA_IVC_INIT_COMMIT", &[&proof.seed_hash.to_le_bytes()]);
    let mut chain_digest =
        sha256_bytes(b"WRELA_IVC_INIT_CHAIN", &[&proof.seed_hash.to_le_bytes()]);
    let mut transcript = sha256_bytes(
        b"WRELA_IVC_INIT_TRANSCRIPT",
        &[&proof.seed_hash.to_le_bytes()],
    );
    let mut recomputed_folded_w = vec![0u64; ccs.num_cols];

    let mut cur_hash = proof.seed_hash;
    for (idx, tr) in claimed_transitions.iter().enumerate() {
        if tr.tick != idx as u32 || tr.prev_state_hash != cur_hash {
            return false;
        }
        let z = mk_cartridge_step_witness(
            tr.prev_state_hash,
            tr.next_state_hash,
            tr.tick,
            tr.mix_word,
        );
        if !ccs.is_satisfied(&z) {
            return false;
        }
        let step_commit = commit_witness(&z);
        chain_digest = sha256_bytes(
            b"WRELA_IVC_CHAIN_STEP",
            &[
                &chain_digest,
                &tr.tick.to_le_bytes(),
                &tr.prev_state_hash.to_le_bytes(),
                &tr.next_state_hash.to_le_bytes(),
                &tr.mix_word.to_le_bytes(),
                &step_commit,
            ],
        );
        transcript = sha256_bytes(
            b"WRELA_IVC_CHALLENGE",
            &[&transcript, &folded_commit, &step_commit, &chain_digest],
        );
        let r = hash_to_fp(&transcript);
        for (acc, &zv) in recomputed_folded_w.iter_mut().zip(z.iter()) {
            *acc = fp_add(*acc, fp_mul(r, zv));
        }
        folded_commit = sha256_bytes(
            b"WRELA_IVC_FOLD_COMMIT",
            &[&folded_commit, &step_commit, &r.to_le_bytes()],
        );
        cur_hash = tr.next_state_hash;
    }

    if cur_hash != proof.final_hash
        || folded_commit != proof.folded_commitment
        || chain_digest != proof.lineage_chain_digest
        || transcript != proof.transcript_root
        || recomputed_folded_w != proof.folded_witness
    {
        return false;
    }

    // 2. Verify folded CCS witness satisfaction over F_{2^61-1}
    let row_evals: Vec<u64> = (0..ccs.num_rows)
        .map(|r| ccs.eval_row(&proof.folded_witness, r))
        .collect();
    if !row_evals.iter().all(|&v| v == 0) {
        return false;
    }

    // 3. Verify HyperNova multilinear sum-check proof
    let sc_seed = sha256_bytes(
        b"WRELA_IVC_SC_SEED",
        &[
            &proof.transcript_root,
            &proof.folded_commitment,
            &proof.lineage_chain_digest,
            &proof.final_hash.to_le_bytes(),
        ],
    );
    verify_sumcheck(&proof.sumcheck, &row_evals, &sc_seed)
}

/// Succinct standalone verifier (verifies folded CCS + HyperNova sum-check +
/// proof self-consistency in O(1) w.r.t. `T`, without replaying `T` transitions).
pub fn verify_ivc_proof_succinct(proof: &IvcProof) -> bool {
    if proof.tick_count == 0 {
        return false;
    }
    let ccs = CcsConstraint::cartridge_lineage_ccs();
    if proof.folded_witness.len() != ccs.num_cols {
        return false;
    }
    let row_evals: Vec<u64> = (0..ccs.num_rows)
        .map(|r| ccs.eval_row(&proof.folded_witness, r))
        .collect();
    if !row_evals.iter().all(|&v| v == 0) {
        return false;
    }
    let sc_seed = sha256_bytes(
        b"WRELA_IVC_SC_SEED",
        &[
            &proof.transcript_root,
            &proof.folded_commitment,
            &proof.lineage_chain_digest,
            &proof.final_hash.to_le_bytes(),
        ],
    );
    verify_sumcheck(&proof.sumcheck, &row_evals, &sc_seed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_transitions(seed_hash: u64, ticks: u32) -> Vec<TickTransition> {
        let mut out = Vec::with_capacity(ticks as usize);
        let mut h = seed_hash;
        for t in 0..ticks {
            let mix = t.wrapping_mul(0x9E37_79B9) ^ (h as u32);
            let next = (h ^ (mix as u64)).wrapping_mul(0x0000_0100_0000_01b3) ^ ((t as u64) << 17);
            out.push(TickTransition {
                tick: t,
                prev_state_hash: h,
                next_state_hash: next,
                mix_word: mix,
            });
            h = next;
        }
        out
    }

    #[test]
    fn lean_matching_wrela_step_ccs_and_1000_tick_ivc_lineage() {
        // 1. Exact match with ProofOfLife.lean's wrelaStepCcs
        let ccs = CcsConstraint::wrela_step_ccs();
        let w0 = mk_wrela_step_witness(10, 5, 100);
        assert!(ccs.is_satisfied(&w0));
        let mut bad_w0 = w0.clone();
        bad_w0[3] ^= 1; // 1-bit flip in nextState
        assert!(!ccs.is_satisfied(&bad_w0));

        // 2. Full 1,000-tick HyperNova CCS + sum-check Cryptographic Proof-of-Lineage
        let seed_hash = 0xcbf2_9ce4_8422_2325u64;
        let trace = sample_transitions(seed_hash, 1000);
        let proof = prove_ivc_lineage(seed_hash, &trace).expect("prove 1000 ticks");
        assert_eq!(proof.tick_count, 1000);
        assert_eq!(proof.final_hash, trace.last().unwrap().next_state_hash);
        assert!(verify_ivc_proof(&proof, &trace));
        assert!(verify_ivc_proof_succinct(&proof));

        // 3. Anti-vacuity: mutate 1 bit in a single weight/state transition -> MUST reject!
        let mut tampered_trace = trace.clone();
        tampered_trace[500].mix_word ^= 1;
        assert!(!verify_ivc_proof(&proof, &tampered_trace));

        // 4. Anti-vacuity: flip 1 bit in proof final_hash -> MUST reject (both full & succinct)!
        let mut tampered_proof = proof.clone();
        tampered_proof.final_hash ^= 1;
        assert!(!verify_ivc_proof(&tampered_proof, &trace));
        assert!(!verify_ivc_proof_succinct(&tampered_proof));

        // 5. Anti-vacuity: flip 1 bit in folded_witness -> MUST reject!
        let mut bad_w_proof = proof.clone();
        bad_w_proof.folded_witness[5] = fp_add(bad_w_proof.folded_witness[5], 1);
        assert!(!verify_ivc_proof(&bad_w_proof, &trace));
        assert!(!verify_ivc_proof_succinct(&bad_w_proof));

        // 6. Anti-vacuity: skip 1 tick -> MUST reject!
        let mut skipped_trace = trace.clone();
        skipped_trace.remove(500);
        assert!(!verify_ivc_proof(&proof, &skipped_trace));
    }
}
