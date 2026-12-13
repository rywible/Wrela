//! Phase 11 Untrusted Offline Solvers for Proof-Carrying Synthesis & Compressed Compute:
//!
//! 1. **Syndrome-Corrected Speculative `i8x16` Verifier** mirroring Lean
//!    `i8ByteOverflowSyndrome` / `speculativeAddI8x16`.
//! 2. **Bitsliced 8×8 Transpose & SAT/CEGIS Minimal Boolean Circuit Synthesizer**
//!    (iterative-deepening DAG search over `{AND, OR, XOR, NOT}` with truth-table
//!    equivalence deduplication, emitting `BoolDag` circuits validated by exhaustive
//!    equivalence checking mirroring Lean `checkBoolDagEquiv`).
//! 3. **2-Level Hierarchical Sparsity Skip-Tree Builder** mirroring Lean
//!    `checkSparsityBitmap` / `sparseSkipDot`.
//! 4. **Larsson–Moffat Re-Pair Grammar DAG Compressor & Reduced Hash-Consed ZDD Builder**
//!    emitting compact acyclic DAGs/ZDDs and the exact 128-byte ROM baked into
//!    `cartridges/bench/phase11_synth_bench.Wrela`.
//!
//! 100% syntax-blind and semantics-blind on `.Wrela` source.

use std::collections::HashMap;

// ============================================================================
// 1. Speculative `i8x16` Bitwise Overflow Syndrome
// ============================================================================

/// Exact signed 8-bit overflow syndrome mirroring `WrelaSpec.i8ByteOverflowSyndrome`.
pub fn i8_byte_overflow_syndrome(bx: u8, by: u8) -> bool {
    let s = bx.wrapping_add(by);
    (((bx ^ s) & (by ^ s)) & 0x80) != 0
}

pub fn speculative_add_i8x16(a: &[i8; 16], b: &[i8; 16]) -> ([i16; 16], bool) {
    let mut overflow = false;
    for i in 0..16 {
        if i8_byte_overflow_syndrome(a[i] as u8, b[i] as u8) {
            overflow = true;
        }
    }
    let mut out = [0i16; 16];
    if !overflow {
        for i in 0..16 {
            out[i] = a[i].saturating_add(b[i]) as i16;
        }
    } else {
        for i in 0..16 {
            out[i] = (a[i] as i16) + (b[i] as i16);
        }
    }
    (out, overflow)
}

// ============================================================================
// 2. Bitsliced 8×8 Transpose & SAT/CEGIS Minimal Boolean Circuit Synthesizer
// ============================================================================

/// Exact 8×8 bit-matrix transpose over `u64` mirroring `WrelaSpec.bitsliceTranspose64`.
pub fn bitslice_transpose_64(m: u64) -> u64 {
    let mut out = 0u64;
    for r in 0..8 {
        for c in 0..8 {
            if ((m >> (8 * c + r)) & 1) == 1 {
                out |= 1u64 << (8 * r + c);
            }
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BoolGate {
    Input(usize),
    Const(bool),
    Not(usize),
    And(usize, usize),
    Or(usize, usize),
    Xor(usize, usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoolDag {
    pub num_inputs: usize,
    pub gates: Vec<BoolGate>,
    pub outputs: Vec<usize>,
}

impl BoolDag {
    pub fn eval(&self, inp: &[bool]) -> Vec<bool> {
        let mut wires = Vec::with_capacity(self.gates.len());
        for &g in &self.gates {
            let v = match g {
                BoolGate::Input(i) => *inp.get(i).unwrap_or(&false),
                BoolGate::Const(c) => c,
                BoolGate::Not(a) => !wires.get(a).copied().unwrap_or(false),
                BoolGate::And(a, b) => {
                    wires.get(a).copied().unwrap_or(false)
                        && wires.get(b).copied().unwrap_or(false)
                }
                BoolGate::Or(a, b) => {
                    wires.get(a).copied().unwrap_or(false)
                        || wires.get(b).copied().unwrap_or(false)
                }
                BoolGate::Xor(a, b) => {
                    wires.get(a).copied().unwrap_or(false)
                        ^ wires.get(b).copied().unwrap_or(false)
                }
            };
            wires.push(v);
        }
        self.outputs
            .iter()
            .map(|&o| wires.get(o).copied().unwrap_or(false))
            .collect()
    }

    /// Exhaustive truth-table equivalence check mirroring `WrelaSpec.checkBoolDagEquiv`.
    pub fn check_equiv(&self, other: &Self) -> bool {
        if self.num_inputs != other.num_inputs {
            return false;
        }
        let n = self.num_inputs;
        let total = 1usize << n;
        let mut inp = vec![false; n];
        for mask in 0..total {
            for i in 0..n {
                inp[i] = ((mask >> i) & 1) == 1;
            }
            if self.eval(&inp) != other.eval(&inp) {
                return false;
            }
        }
        true
    }
}

/// Truth-table mask over `num_inputs <= 4` (`u16`, bit `m` = output on input assignment `m`).
fn input_truth_mask(num_inputs: usize, var: usize) -> u16 {
    let mut mask = 0u16;
    for m in 0..(1usize << num_inputs) {
        if ((m >> var) & 1) == 1 {
            mask |= 1u16 << m;
        }
    }
    mask
}

/// SAT/CEGIS iterative-deepening minimal Boolean circuit synthesizer over `{AND, OR, XOR, NOT}`
/// for any single-output Boolean function `target_tt` over `num_inputs <= 4` variables.
/// Finds a gate-optimal DAG up to `max_gates` gates (guaranteed minimal gate count!).
pub fn synthesize_min_bool_dag(
    num_inputs: usize,
    target_tt: u16,
    max_gates: usize,
) -> Option<BoolDag> {
    assert!(num_inputs <= 4, "truth table u16 supports up to 4 inputs");
    let full_mask: u16 = if num_inputs == 4 {
        0xffff
    } else {
        ((1u32 << (1usize << num_inputs)) - 1) as u16
    };
    let target = target_tt & full_mask;

    let mut base_gates = Vec::with_capacity(num_inputs);
    let mut base_tts = Vec::with_capacity(num_inputs);
    for i in 0..num_inputs {
        base_gates.push(BoolGate::Input(i));
        base_tts.push(input_truth_mask(num_inputs, i));
    }
    if target == 0 {
        base_gates.push(BoolGate::Const(false));
        return Some(BoolDag {
            num_inputs,
            outputs: vec![base_gates.len() - 1],
            gates: base_gates,
        });
    }
    if target == full_mask {
        base_gates.push(BoolGate::Const(true));
        return Some(BoolDag {
            num_inputs,
            outputs: vec![base_gates.len() - 1],
            gates: base_gates,
        });
    }
    if let Some(pos) = base_tts.iter().position(|&tt| tt == target) {
        return Some(BoolDag {
            num_inputs,
            outputs: vec![pos],
            gates: base_gates,
        });
    }

    fn dfs(
        rem: usize,
        full_mask: u16,
        target: u16,
        gates: &mut Vec<BoolGate>,
        tts: &mut Vec<u16>,
    ) -> bool {
        if rem == 0 {
            return false;
        }
        let n = tts.len();
        // Try binary gates `(a < b)` and unary `NOT(a)`.
        let mut cands: Vec<(BoolGate, u16)> = Vec::new();
        for a in 0..n {
            let nt = (!tts[a]) & full_mask;
            if !tts.contains(&nt) {
                cands.push((BoolGate::Not(a), nt));
            }
            for b in (a + 1)..n {
                for (g, tt) in [
                    (BoolGate::Xor(a, b), tts[a] ^ tts[b]),
                    (BoolGate::And(a, b), tts[a] & tts[b]),
                    (BoolGate::Or(a, b), tts[a] | tts[b]),
                ] {
                    if tt == target {
                        gates.push(g);
                        tts.push(tt);
                        return true;
                    }
                    if rem > 1 && !tts.contains(&tt) && tt != 0 && tt != full_mask {
                        cands.push((g, tt));
                    }
                }
            }
        }
        // Check unary NOT match directly first.
        for &(g, tt) in &cands {
            if tt == target {
                gates.push(g);
                tts.push(tt);
                return true;
            }
        }
        if rem == 1 {
            return false;
        }
        // Deduplicate candidate truth tables at this depth to prune search space cleanly.
        let mut seen = Vec::new();
        for (g, tt) in cands {
            if seen.contains(&tt) {
                continue;
            }
            seen.push(tt);
            gates.push(g);
            tts.push(tt);
            if dfs(rem - 1, full_mask, target, gates, tts) {
                return true;
            }
            gates.pop();
            tts.pop();
        }
        false
    }

    for depth in 1..=max_gates {
        let mut gates = base_gates.clone();
        let mut tts = base_tts.clone();
        if dfs(depth, full_mask, target, &mut gates, &mut tts) {
            return Some(BoolDag {
                num_inputs,
                outputs: vec![gates.len() - 1],
                gates,
            });
        }
    }
    None
}

// ============================================================================
// 3. Hierarchical 2-Level Sparsity Skip-Tree Builder
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparsitySkipTree {
    pub block_size: usize,
    pub root_mask: u32,
    pub leaf_masks: Vec<u32>,
}

impl SparsitySkipTree {
    pub fn build(weights: &[i64], block_size: usize) -> Self {
        assert!(block_size > 0 && block_size <= 32);
        assert_eq!(weights.len() % block_size, 0);
        let num_blocks = weights.len() / block_size;
        assert!(num_blocks <= 32);
        let mut root_mask = 0u32;
        let mut leaf_masks = vec![0u32; num_blocks];
        for b in 0..num_blocks {
            let mut lm = 0u32;
            for j in 0..block_size {
                if weights[b * block_size + j] != 0 {
                    lm |= 1u32 << j;
                }
            }
            leaf_masks[b] = lm;
            if lm != 0 {
                root_mask |= 1u32 << b;
            }
        }
        Self {
            block_size,
            root_mask,
            leaf_masks,
        }
    }

    pub fn check(&self, weights: &[i64]) -> bool {
        if weights.len() != self.leaf_masks.len() * self.block_size {
            return false;
        }
        for (b, &lm) in self.leaf_masks.iter().enumerate() {
            for j in 0..self.block_size {
                let w = weights[b * self.block_size + j];
                if w != 0 && (((self.root_mask >> b) & 1) == 0 || ((lm >> j) & 1) == 0) {
                    return false;
                }
            }
        }
        true
    }

    pub fn sparse_dot(&self, weights: &[i64], xs: &[i64]) -> i64 {
        let mut acc = 0i64;
        let mut rm = self.root_mask;
        while rm != 0 {
            let b = rm.trailing_zeros() as usize;
            rm &= rm - 1;
            let mut lm = self.leaf_masks[b];
            while lm != 0 {
                let j = lm.trailing_zeros() as usize;
                lm &= lm - 1;
                let idx = b * self.block_size + j;
                acc += weights[idx] * xs[idx];
            }
        }
        acc
    }
}

// ============================================================================
// 4. Re-Pair Grammar DAG Compressor & Reduced Hash-Consed ZDD Builder
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DagRule {
    Term(i64),
    Concat(usize, usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlpDag {
    pub rules: Vec<DagRule>,
    pub root: usize,
}

impl SlpDag {
    pub fn check_acyclic(&self) -> bool {
        if self.rules.is_empty() || self.root >= self.rules.len() {
            return false;
        }
        for (i, r) in self.rules.iter().enumerate() {
            if let DagRule::Concat(l, ri) = *r {
                if l >= i || ri >= i {
                    return false;
                }
            }
        }
        true
    }

    pub fn expand(&self) -> Vec<i64> {
        let mut memo: Vec<Vec<i64>> = Vec::with_capacity(self.rules.len());
        for &r in &self.rules {
            let v = match r {
                DagRule::Term(val) => vec![val],
                DagRule::Concat(l, ri) => {
                    let mut out = memo[l].clone();
                    out.extend_from_slice(&memo[ri]);
                    out
                }
            };
            memo.push(v);
        }
        memo[self.root].clone()
    }

    /// Compressed-domain O(|G|) monoid sum without decompression!
    pub fn eval_sum(&self) -> i64 {
        let mut memo = vec![0i64; self.rules.len()];
        for (i, &r) in self.rules.iter().enumerate() {
            memo[i] = match r {
                DagRule::Term(v) => v,
                DagRule::Concat(l, ri) => memo[l] + memo[ri],
            };
        }
        memo[self.root]
    }
}

/// Larsson–Moffat Re-Pair iterative most-frequent digram compressor.
pub fn repair_compress_slp(seq: &[i64]) -> Option<SlpDag> {
    if seq.is_empty() {
        return None;
    }
    let mut rules: Vec<DagRule> = Vec::new();
    let mut term_id: HashMap<i64, usize> = HashMap::new();
    let mut syms: Vec<usize> = Vec::with_capacity(seq.len());
    for &v in seq {
        let id = *term_id.entry(v).or_insert_with(|| {
            let idx = rules.len();
            rules.push(DagRule::Term(v));
            idx
        });
        syms.push(id);
    }

    // Repeatedly replace the most frequent non-overlapping digram with count >= 2.
    while syms.len() >= 2 {
        let mut counts: HashMap<(usize, usize), usize> = HashMap::new();
        let mut i = 0;
        while i + 1 < syms.len() {
            let pair = (syms[i], syms[i + 1]);
            *counts.entry(pair).or_insert(0) += 1;
            if i + 2 < syms.len() && syms[i] == syms[i + 1] && syms[i + 1] == syms[i + 2] {
                // Skip overlap for triple runs (e.g. a,a,a counts 1 pair).
                i += 2;
            } else {
                i += 1;
            }
        }
        let best = counts
            .into_iter()
            .filter(|&(_, c)| c >= 2)
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
        let Some(((a, b), _)) = best else {
            break;
        };
        let new_id = rules.len();
        rules.push(DagRule::Concat(a, b));
        let mut next = Vec::with_capacity(syms.len());
        let mut k = 0;
        while k < syms.len() {
            if k + 1 < syms.len() && syms[k] == a && syms[k + 1] == b {
                next.push(new_id);
                k += 2;
            } else {
                next.push(syms[k]);
                k += 1;
            }
        }
        syms = next;
    }

    // Fold any remaining top-level symbols left-to-right into a single root rule.
    let mut root = syms[0];
    for &s in &syms[1..] {
        let new_id = rules.len();
        rules.push(DagRule::Concat(root, s));
        root = new_id;
    }
    Some(SlpDag { rules, root })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ZddNode {
    Bot,
    Top,
    Branch { var: usize, lo: usize, hi: usize },
}

#[derive(Debug, Clone)]
pub struct Zdd {
    pub nodes: Vec<ZddNode>,
    unique: HashMap<(usize, usize, usize), usize>,
}

impl Zdd {
    pub fn new() -> Self {
        Self {
            nodes: vec![ZddNode::Bot, ZddNode::Top],
            unique: HashMap::new(),
        }
    }

    /// Hash-consed ZDD node constructor enforcing zero-suppression (`hi == 0 => lo`).
    pub fn mk(&mut self, var: usize, lo: usize, hi: usize) -> usize {
        if hi == 0 {
            return lo;
        }
        if let Some(&id) = self.unique.get(&(var, lo, hi)) {
            return id;
        }
        let id = self.nodes.len();
        self.nodes.push(ZddNode::Branch { var, lo, hi });
        self.unique.insert((var, lo, hi), id);
        id
    }

    pub fn count(&self, root: usize) -> usize {
        let mut cnt = vec![0usize; self.nodes.len()];
        for (i, &nd) in self.nodes.iter().enumerate() {
            cnt[i] = match nd {
                ZddNode::Bot => 0,
                ZddNode::Top => 1,
                ZddNode::Branch { lo, hi, .. } => cnt[lo] + cnt[hi],
            };
        }
        cnt[root]
    }

    pub fn weighted_sum(&self, root: usize, weights: &[i64]) -> i64 {
        let mut cnt = vec![0i64; self.nodes.len()];
        let mut wsum = vec![0i64; self.nodes.len()];
        for (i, &nd) in self.nodes.iter().enumerate() {
            match nd {
                ZddNode::Bot => {}
                ZddNode::Top => cnt[i] = 1,
                ZddNode::Branch { var, lo, hi } => {
                    cnt[i] = cnt[lo] + cnt[hi];
                    wsum[i] = wsum[lo] + wsum[hi] + cnt[hi] * weights[var];
                }
            }
        }
        wsum[root]
    }
}

/// Canonical 128-byte ROM baked into `cartridges/bench/phase11_synth_bench.Wrela`:
/// - `table[0..4]`: `root_mask` (`0b0101` = 5)
/// - `table[4..20]`: 4 leaf masks (`[0x25, 0x00, 0x92, 0x00]` as `u32` LE)
/// - `table[20..52]`: 32 sparse weights (`sampleSparseWeights32` shifted by `+16` as `u8`)
/// - `table[52..88]`: 9 Re-Pair SLP DAG rules (`benchRepairDag`, 4 bytes each:
///   `tag (0=term, 1=concat) | (left << 8) | (right << 16) | ((val + 16) << 24)`)
/// - `table[88..108]`: 5 ZDD nodes (`benchZdd`, 4 bytes each:
///   `tag (0=bot, 1=top, 2=branch) | (var << 8) | (lo << 16) | (hi << 24)`)
/// - `table[108..112]`: zero pad
/// - `table[112..128]`: 16-byte Hamming `[8,4,4]` parity LUT (`popcnt(i) & 1` for `i = 0..15`)
pub fn build_phase11_rom_bytes() -> [u8; 128] {
    let mut rom = [0u8; 128];
    let weights32: [i64; 32] = [
        3, 0, -2, 0, 0, 5, 0, 0,
        0, 0,  0, 0, 0, 0, 0, 0,
        0, 7,  0, 0, -4, 0, 0, 2,
        0, 0,  0, 0, 0, 0, 0, 0,
    ];
    let tree = SparsitySkipTree::build(&weights32, 8);
    rom[0..4].copy_from_slice(&tree.root_mask.to_le_bytes());
    for b in 0..4 {
        rom[4 + b * 4..8 + b * 4].copy_from_slice(&tree.leaf_masks[b].to_le_bytes());
    }
    for (i, &w) in weights32.iter().enumerate() {
        rom[20 + i] = (w + 16) as u8;
    }
    let dag_rules: [DagRule; 9] = [
        DagRule::Term(3),
        DagRule::Term(-1),
        DagRule::Term(2),
        DagRule::Term(5),
        DagRule::Concat(0, 1),
        DagRule::Concat(2, 3),
        DagRule::Concat(4, 5),
        DagRule::Concat(6, 6),
        DagRule::Concat(7, 7),
    ];
    for (i, &r) in dag_rules.iter().enumerate() {
        let word: u32 = match r {
            DagRule::Term(v) => ((v + 16) as u32) << 24,
            DagRule::Concat(l, ri) => 1u32 | ((l as u32) << 8) | ((ri as u32) << 16),
        };
        rom[52 + i * 4..56 + i * 4].copy_from_slice(&word.to_le_bytes());
    }
    let zdd_nodes: [ZddNode; 5] = [
        ZddNode::Bot,
        ZddNode::Top,
        ZddNode::Branch { var: 2, lo: 1, hi: 1 },
        ZddNode::Branch { var: 1, lo: 2, hi: 1 },
        ZddNode::Branch { var: 0, lo: 3, hi: 2 },
    ];
    for (i, &nd) in zdd_nodes.iter().enumerate() {
        let word: u32 = match nd {
            ZddNode::Bot => 0,
            ZddNode::Top => 1,
            ZddNode::Branch { var, lo, hi } => {
                2u32 | ((var as u32) << 8) | ((lo as u32) << 16) | ((hi as u32) << 24)
            }
        };
        rom[88 + i * 4..92 + i * 4].copy_from_slice(&word.to_le_bytes());
    }
    for i in 0..16u8 {
        rom[112 + i as usize] = (i.count_ones() & 1) as u8;
    }
    rom
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_i8x16_syndrome_matches_exact_across_overflow_and_safe_lanes() {
        let safe_a: [i8; 16] = [10, -20, 30, -40, 50, -60, 12, -13, 0, 1, -1, 63, -64, 7, -8, 15];
        let safe_b: [i8; 16] = [20, -30, 40, -50, 60, -50, 15, -14, 0, -1, 1, 64, -64, 9, -9, 16];
        let (out, ovf) = speculative_add_i8x16(&safe_a, &safe_b);
        assert!(!ovf, "non-overflowing vectors must take speculative fast path");
        for i in 0..16 {
            assert_eq!(out[i], (safe_a[i] as i16) + (safe_b[i] as i16));
        }

        let mut bad_a = safe_a;
        bad_a[7] = 100;
        let mut bad_b = safe_b;
        bad_b[7] = 80;
        let (out2, ovf2) = speculative_add_i8x16(&bad_a, &bad_b);
        assert!(ovf2, "100 + 80 = 180 must trigger overflow syndrome");
        assert_eq!(out2[7], 180);
    }

    #[test]
    fn bitslice_transpose_and_cegis_synthesizer_find_minimal_hamming_and_majority() {
        let m: u64 = 0x0123_4567_89ab_cdef;
        let mt = bitslice_transpose_64(m);
        assert_ne!(mt, m);
        assert_eq!(bitslice_transpose_64(mt), m);

        // Synthesize 4-input Hamming parity `x0 ^ x1 ^ x2 ^ x3` -> exactly 3 binary gates!
        let mut parity_tt = 0u16;
        for mask in 0..16u16 {
            if (mask.count_ones() & 1) == 1 {
                parity_tt |= 1u16 << mask;
            }
        }
        let synth = synthesize_min_bool_dag(4, parity_tt, 4).expect("parity circuit");
        assert_eq!(synth.gates.len(), 4 + 3, "4 inputs + 3 XOR gates minimal");
        let ref_dag = BoolDag {
            num_inputs: 4,
            gates: vec![
                BoolGate::Input(0),
                BoolGate::Input(1),
                BoolGate::Input(2),
                BoolGate::Input(3),
                BoolGate::Xor(0, 1),
                BoolGate::Xor(4, 2),
                BoolGate::Xor(5, 3),
            ],
            outputs: vec![6],
        };
        assert!(synth.check_equiv(&ref_dag));

        // Synthesize 3-input majority `maj(x0, x1, x2)` -> 4 gates!
        let maj_tt: u16 = 0b1110_1000;
        let maj = synthesize_min_bool_dag(3, maj_tt, 4).expect("3-input majority circuit");
        assert_eq!(maj.gates.len(), 3 + 4);
        for m3 in 0..8usize {
            let inp = [(m3 & 1) != 0, ((m3 >> 1) & 1) != 0, ((m3 >> 2) & 1) != 0];
            assert_eq!(maj.eval(&inp)[0], m3.count_ones() >= 2);
        }
    }

    #[test]
    fn sparsity_skip_tree_repair_dag_and_zdd_compressed_compute_exact() {
        let weights32: [i64; 32] = [
            3, 0, -2, 0, 0, 5, 0, 0,
            0, 0,  0, 0, 0, 0, 0, 0,
            0, 7,  0, 0, -4, 0, 0, 2,
            0, 0,  0, 0, 0, 0, 0, 0,
        ];
        let xs: Vec<i64> = (0..32).map(|i| (i as i64) * 3 - 20).collect();
        let tree = SparsitySkipTree::build(&weights32, 8);
        assert!(tree.check(&weights32));
        assert_eq!(tree.root_mask, 0b0101);
        let dense: i64 = weights32.iter().zip(xs.iter()).map(|(w, x)| w * x).sum();
        assert_eq!(tree.sparse_dot(&weights32, &xs), dense);

        let mut bad_tree = tree.clone();
        bad_tree.leaf_masks[0] &= !(1 << 2);
        assert!(!bad_tree.check(&weights32));

        // Re-Pair grammar DAG compression of 16-element periodic sequence.
        let seq = vec![3, -1, 2, 5, 3, -1, 2, 5, 3, -1, 2, 5, 3, -1, 2, 5];
        let slp = repair_compress_slp(&seq).expect("Re-Pair compression");
        assert!(slp.check_acyclic());
        assert!(slp.rules.len() <= 9, "16 elements should compress to <=9 DAG rules");
        assert_eq!(slp.expand(), seq);
        assert_eq!(slp.eval_sum(), seq.iter().sum::<i64>());

        // Reduced ZDD matching Lean `benchZdd` (`{∅, {2}, {1}, {0}, {0, 2}}`).
        let mut zdd = Zdd::new();
        let n2 = zdd.mk(2, 1, 1);
        let n3 = zdd.mk(1, n2, 1);
        let n4 = zdd.mk(0, n3, n2);
        assert_eq!(zdd.count(n4), 5);
        assert_eq!(zdd.weighted_sum(n4, &[1, 2, 3]), 10);
        // Zero-suppression: `hi == 0` collapses directly to `lo`.
        assert_eq!(zdd.mk(0, n3, 0), n3);
    }
}
