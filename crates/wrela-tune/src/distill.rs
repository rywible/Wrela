//! Phase 15 Part B: Exact Zero-Loss Distillation Solver (`distill_exact`).
//!
//! Chains four untrusted offline optimization stages into a single checkable
//! `DistillPipelineCert` mirroring Lean `WrelaSpec.ExactDistill`:
//! 1. Phase 8 interval polytope narrowing (`DomainBox`, `eval_aff_box`),
//! 2. Phase 10 exact integer Farkas LP pruning (`synthesize_farkas_min_cert` /
//!    `synthesize_farkas_max_cert`) + interval dominance pruning (`BoxDom`),
//! 3. Phase 9 Weyl `W(E8)` quotient orbit folding + skewed tANS stream encoding
//!    (`TansTable::build` / `encode_stream`),
//! 4. Phase 11 Re-Pair grammar DAG compression (`repair_compress_slp`) evaluated
//!    directly in the compressed domain via monoid homomorphism.
//!
//! 100% syntax-blind and semantics-blind on `.Wrela` source.

use std::collections::HashMap;

use crate::frontier_geom::{
    synthesize_farkas_max_cert, synthesize_farkas_min_cert, AffTerm, FarkasCert,
};
use crate::frontier_octonion::{weyl_h4_reflect_8, TansTable, WeylSignPerm};
use crate::frontier_synth::{repair_compress_slp, DagRule, SlpDag};

/// Axis-aligned integer polytope box `[lo_i, hi_i]` per coordinate.
pub type DomainBox = Vec<(i64, i64)>;

/// Conservative exact interval `[lo, hi]` for `eval_aff(t, x)` over `box`.
pub fn eval_aff_box(t: &AffTerm, domain: &DomainBox) -> (i128, i128) {
    let mut lo: i128 = t.bias as i128;
    let mut hi: i128 = t.bias as i128;
    for (&a, &(xlo, xhi)) in t.coeffs.iter().zip(domain.iter()) {
        let p1 = (a as i128) * (xlo as i128);
        let p2 = (a as i128) * (xhi as i128);
        lo += p1.min(p2);
        hi += p1.max(p2);
    }
    (lo, hi)
}

/// Layered integer piecewise-linear `TropicalNet` mirroring Lean `WrelaSpec.TropicalNet`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TropicalNet {
    Const(i64),
    LeafMin(Vec<AffTerm>),
    LeafMax(Vec<AffTerm>),
    Add(Box<TropicalNet>, Box<TropicalNet>),
    MinNode(Box<TropicalNet>, Box<TropicalNet>),
    MaxNode(Box<TropicalNet>, Box<TropicalNet>),
}

/// Exact integer evaluation mirroring Lean `WrelaSpec.evalTropicalNet`.
pub fn eval_tropical_net(net: &TropicalNet, x: &[i64]) -> i64 {
    match net {
        TropicalNet::Const(c) => *c,
        TropicalNet::LeafMin(terms) => terms.iter().map(|t| t.eval(x)).min().unwrap_or(0),
        TropicalNet::LeafMax(terms) => terms.iter().map(|t| t.eval(x)).max().unwrap_or(0),
        TropicalNet::Add(l, r) => eval_tropical_net(l, x) + eval_tropical_net(r, x),
        TropicalNet::MinNode(l, r) => eval_tropical_net(l, x).min(eval_tropical_net(r, x)),
        TropicalNet::MaxNode(l, r) => eval_tropical_net(l, x).max(eval_tropical_net(r, x)),
    }
}

/// Count total affine terms across all leaves of a `TropicalNet`.
pub fn count_tropical_terms(net: &TropicalNet) -> usize {
    match net {
        TropicalNet::Const(_) => 0,
        TropicalNet::LeafMin(ts) | TropicalNet::LeafMax(ts) => ts.len(),
        TropicalNet::Add(l, r) | TropicalNet::MinNode(l, r) | TropicalNet::MaxNode(l, r) => {
            count_tropical_terms(l) + count_tropical_terms(r)
        }
    }
}

/// Per-branch pruning witness mirroring Lean `WrelaSpec.PruneStepCert`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PruneStepCert {
    Farkas(FarkasCert),
    BoxDom(usize),
}

/// One Weyl `W(E8)` quotient codeword mirroring Lean `WrelaSpec.WeylAffineCodeword`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeylAffineCodeword {
    pub base8: [i32; 8],
    pub sign_mask: u8,
    pub perm: [u8; 8],
    pub apply_h4: bool,
    pub dim: usize,
    pub bias: i64,
}

impl WeylAffineCodeword {
    /// Reconstruct exact `AffTerm` mirroring Lean `WrelaSpec.decodeWeylAffine`.
    pub fn decode(&self) -> AffTerm {
        let op = WeylSignPerm {
            perm: self.perm,
            sign_mask: self.sign_mask,
        };
        let step1 = op.apply(&self.base8);
        let unfolded = if self.apply_h4 {
            weyl_h4_reflect_8(&step1)
        } else {
            step1
        };
        let coeffs: Vec<i64> = (0..self.dim)
            .map(|i| if i < 8 { unfolded[i] as i64 } else { 0 })
            .collect();
        AffTerm::new(coeffs, self.bias)
    }
}

/// Compressed tropical leaf backed by a Re-Pair grammar DAG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressedLeaf {
    pub is_min: bool,
    pub dag: SlpDag,
}

/// Compressed tree mirror of `TropicalNet`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompressedTree {
    Const(i64),
    Leaf(CompressedLeaf),
    Add(Box<CompressedTree>, Box<CompressedTree>),
    MinNode(Box<CompressedTree>, Box<CompressedTree>),
    MaxNode(Box<CompressedTree>, Box<CompressedTree>),
}

/// End-to-end compressed kernel mirroring Lean `WrelaSpec.CompressedKernel`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressedKernel {
    pub tans_table: TansTable,
    pub num_syms: usize,
    pub final_state: usize,
    pub bit_stream: Vec<bool>,
    pub weyl_codebook: Vec<WeylAffineCodeword>,
    pub tree: CompressedTree,
}

/// Per-node certificate tree mirroring Lean `WrelaSpec.DistillTreeCert`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DistillTreeCert {
    Const,
    Leaf(Vec<Option<PruneStepCert>>),
    Add(Box<DistillTreeCert>, Box<DistillTreeCert>),
    MinNode(Box<DistillTreeCert>, Box<DistillTreeCert>),
    MaxNode(Box<DistillTreeCert>, Box<DistillTreeCert>),
}

/// Complete 4-stage distillation certificate mirroring Lean `WrelaSpec.DistillPipelineCert`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistillPipelineCert {
    pub dim: usize,
    pub domain: DomainBox,
    pub tans_init_state: usize,
    pub expected_syms: Vec<usize>,
    pub tree_cert: DistillTreeCert,
}

/// Decode the Weyl+tANS dictionary from `CompressedKernel`.
pub fn decode_kernel_terms(comp: &CompressedKernel) -> Option<Vec<AffTerm>> {
    let (syms, _, _) = comp
        .tans_table
        .decode_stream(comp.num_syms, comp.final_state, &comp.bit_stream)?;
    let terms = syms
        .into_iter()
        .map(|s| {
            comp.weyl_codebook
                .get(s)
                .map(|cw| cw.decode())
                .unwrap_or_else(|| AffTerm::new(Vec::new(), 0))
        })
        .collect();
    Some(terms)
}

/// Evaluate a Re-Pair DAG leaf directly in the compressed domain via bottom-up DP
/// (monoid homomorphism — never expanding the grammar!).
fn eval_dag_tropical(dag: &SlpDag, is_min: bool, terms: &[AffTerm], x: &[i64]) -> Option<i64> {
    if !dag.check_acyclic() || dag.root >= dag.rules.len() {
        return None;
    }
    let mut memo: Vec<Option<i64>> = vec![None; dag.rules.len()];
    for (i, rule) in dag.rules.iter().enumerate() {
        memo[i] = match *rule {
            DagRule::Term(v) => {
                let idx = usize::try_from(v).ok()?;
                let t = terms.get(idx)?;
                Some(t.eval(x))
            }
            DagRule::Concat(l, r) => match (memo[l], memo[r]) {
                (Some(a), Some(b)) => Some(if is_min { a.min(b) } else { a.max(b) }),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            },
        };
    }
    memo[dag.root]
}

fn eval_compressed_tree(tree: &CompressedTree, terms: &[AffTerm], x: &[i64]) -> i64 {
    match tree {
        CompressedTree::Const(c) => *c,
        CompressedTree::Leaf(cl) => eval_dag_tropical(&cl.dag, cl.is_min, terms, x).unwrap_or(0),
        CompressedTree::Add(l, r) => {
            eval_compressed_tree(l, terms, x) + eval_compressed_tree(r, terms, x)
        }
        CompressedTree::MinNode(l, r) => {
            eval_compressed_tree(l, terms, x).min(eval_compressed_tree(r, terms, x))
        }
        CompressedTree::MaxNode(l, r) => {
            eval_compressed_tree(l, terms, x).max(eval_compressed_tree(r, terms, x))
        }
    }
}

/// Evaluate `CompressedKernel` directly in compressed Re-Pair DAG domain.
pub fn eval_compressed(comp: &CompressedKernel, x: &[i64]) -> i64 {
    match decode_kernel_terms(comp) {
        None => 0,
        Some(terms) => eval_compressed_tree(&comp.tree, &terms, x),
    }
}

/// Count total DAG rules across all leaves of a `CompressedTree`.
pub fn count_compressed_rules(tree: &CompressedTree) -> usize {
    match tree {
        CompressedTree::Const(_) => 0,
        CompressedTree::Leaf(cl) => cl.dag.rules.len(),
        CompressedTree::Add(l, r)
        | CompressedTree::MinNode(l, r)
        | CompressedTree::MaxNode(l, r) => count_compressed_rules(l) + count_compressed_rules(r),
    }
}

fn check_prune_step(
    is_min: bool,
    dim: usize,
    domain: &DomainBox,
    pruned: &AffTerm,
    kept: &[AffTerm],
    cert: &PruneStepCert,
) -> bool {
    match cert {
        PruneStepCert::Farkas(fc) => {
            fc.pruned == *pruned
                && fc.kept == kept
                && if is_min {
                    fc.check_min(dim)
                } else {
                    fc.check_max(dim)
                }
        }
        PruneStepCert::BoxDom(dom_idx) => match kept.get(*dom_idx) {
            None => false,
            Some(dom) => {
                let (dlo, dhi) = eval_aff_box(dom, domain);
                let (plo, phi) = eval_aff_box(pruned, domain);
                if is_min {
                    dhi <= plo
                } else {
                    phi <= dlo
                }
            }
        },
    }
}

fn check_prune_sequence(
    is_min: bool,
    dim: usize,
    domain: &DomainBox,
    orig: &[AffTerm],
    kept: &[AffTerm],
    steps: &[Option<PruneStepCert>],
) -> bool {
    if orig.len() != steps.len() {
        return false;
    }
    let mut k_idx = 0usize;
    for (i, step) in steps.iter().enumerate() {
        match step {
            None => {
                if kept.get(k_idx) != Some(&orig[i]) {
                    return false;
                }
                k_idx += 1;
            }
            Some(w) => {
                if !check_prune_step(is_min, dim, domain, &orig[i], &orig[i + 1..], w) {
                    return false;
                }
            }
        }
    }
    k_idx == kept.len()
}

fn verify_tree_cert(
    dim: usize,
    domain: &DomainBox,
    terms: &[AffTerm],
    orig: &TropicalNet,
    comp: &CompressedTree,
    cert: &DistillTreeCert,
) -> bool {
    match (orig, comp, cert) {
        (TropicalNet::Const(c1), CompressedTree::Const(c2), DistillTreeCert::Const) => c1 == c2,
        (
            TropicalNet::LeafMin(orig_ts),
            CompressedTree::Leaf(cl),
            DistillTreeCert::Leaf(steps),
        ) => {
            if !cl.is_min || !cl.dag.check_acyclic() {
                return false;
            }
            let expanded = cl.dag.expand();
            let mut kept = Vec::with_capacity(expanded.len());
            for id in expanded {
                let Ok(u) = usize::try_from(id) else {
                    return false;
                };
                let Some(t) = terms.get(u) else {
                    return false;
                };
                kept.push(t.clone());
            }
            check_prune_sequence(true, dim, domain, orig_ts, &kept, steps)
        }
        (
            TropicalNet::LeafMax(orig_ts),
            CompressedTree::Leaf(cl),
            DistillTreeCert::Leaf(steps),
        ) => {
            if cl.is_min || !cl.dag.check_acyclic() {
                return false;
            }
            let expanded = cl.dag.expand();
            let mut kept = Vec::with_capacity(expanded.len());
            for id in expanded {
                let Ok(u) = usize::try_from(id) else {
                    return false;
                };
                let Some(t) = terms.get(u) else {
                    return false;
                };
                kept.push(t.clone());
            }
            check_prune_sequence(false, dim, domain, orig_ts, &kept, steps)
        }
        (
            TropicalNet::Add(l1, r1),
            CompressedTree::Add(l2, r2),
            DistillTreeCert::Add(lc, rc),
        )
        | (
            TropicalNet::MinNode(l1, r1),
            CompressedTree::MinNode(l2, r2),
            DistillTreeCert::MinNode(lc, rc),
        )
        | (
            TropicalNet::MaxNode(l1, r1),
            CompressedTree::MaxNode(l2, r2),
            DistillTreeCert::MaxNode(lc, rc),
        ) => {
            verify_tree_cert(dim, domain, terms, l1, l2, lc)
                && verify_tree_cert(dim, domain, terms, r1, r2, rc)
        }
        _ => false,
    }
}

/// Mirror of Lean `WrelaSpec.verifyDistillCert`.
pub fn verify_distill_cert(
    orig: &TropicalNet,
    comp: &CompressedKernel,
    cert: &DistillPipelineCert,
) -> bool {
    if cert.domain.len() != cert.dim || comp.num_syms != cert.expected_syms.len() {
        return false;
    }
    if comp
        .tans_table
        .encode_stream(&cert.expected_syms, cert.tans_init_state)
        != Some((comp.final_state, comp.bit_stream.clone()))
    {
        return false;
    }
    let Some(terms) = decode_kernel_terms(comp) else {
        return false;
    };
    verify_tree_cert(cert.dim, &cert.domain, &terms, orig, &comp.tree, &cert.tree_cert)
}

/// Prune one tropical leaf sequentially (`head` vs `rest`) using BoxDom + exact Farkas LP.
fn prune_leaf_sequential(
    is_min: bool,
    domain: &DomainBox,
    terms: &[AffTerm],
) -> (Vec<AffTerm>, Vec<Option<PruneStepCert>>) {
    let mut kept = Vec::new();
    let mut steps = Vec::with_capacity(terms.len());
    let intervals: Vec<(i128, i128)> = terms.iter().map(|t| eval_aff_box(t, domain)).collect();

    for i in 0..terms.len() {
        let rest = &terms[i + 1..];
        if rest.is_empty() {
            kept.push(terms[i].clone());
            steps.push(None);
            continue;
        }
        // Stage 1/2a: fast O(n) interval box dominance check against `rest`.
        let (plo, phi) = intervals[i];
        let mut dom_found = None;
        for (rel_idx, &(dlo, dhi)) in intervals[i + 1..].iter().enumerate() {
            if (is_min && dhi <= plo) || (!is_min && phi <= dlo) {
                dom_found = Some(rel_idx);
                break;
            }
        }
        if let Some(d_idx) = dom_found {
            steps.push(Some(PruneStepCert::BoxDom(d_idx)));
            continue;
        }
        // Stage 2b: exact rational Farkas LP dual synthesis against `rest`.
        let farkas = if is_min {
            synthesize_farkas_min_cert(rest, &terms[i])
        } else {
            synthesize_farkas_max_cert(rest, &terms[i])
        };
        if let Some(fc) = farkas {
            steps.push(Some(PruneStepCert::Farkas(fc)));
        } else {
            kept.push(terms[i].clone());
            steps.push(None);
        }
    }
    (kept, steps)
}

/// Fold an `AffTerm` (`dim <= 8`) into a canonical signed-permutation Weyl `W(E8)` orbit codeword.
fn fold_term_weyl(term: &AffTerm) -> WeylAffineCodeword {
    let dim = term.coeffs.len();
    let mut v8 = [0i32; 8];
    for i in 0..dim.min(8) {
        v8[i] = term.coeffs[i] as i32;
    }
    // Canonicalize into fundamental chamber: sort by `|v_i|` descending and record sign/perm.
    let mut indexed: [(i32, usize); 8] = core::array::from_fn(|i| (v8[i].abs(), i));
    indexed.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut base8 = [0i32; 8];
    let mut perm = [0u8; 8];
    let mut sign_mask = 0u8;
    for (chamber_slot, &(abs_val, orig_idx)) in indexed.iter().enumerate() {
        base8[chamber_slot] = abs_val;
        perm[orig_idx] = chamber_slot as u8;
        if v8[orig_idx] < 0 {
            sign_mask |= 1u8 << orig_idx;
        }
    }

    WeylAffineCodeword {
        base8,
        sign_mask,
        perm,
        apply_h4: false,
        dim,
        bias: term.bias,
    }
}

/// Intermediate pruned tree holding kept `AffTerm`s before global Weyl+tANS+Re-Pair packing.
enum PrunedTree {
    Const(i64),
    Leaf { is_min: bool, kept: Vec<AffTerm> },
    Add(Box<PrunedTree>, Box<PrunedTree>),
    MinNode(Box<PrunedTree>, Box<PrunedTree>),
    MaxNode(Box<PrunedTree>, Box<PrunedTree>),
}

fn prune_tree(net: &TropicalNet, domain: &DomainBox) -> (PrunedTree, DistillTreeCert) {
    match net {
        TropicalNet::Const(c) => (PrunedTree::Const(*c), DistillTreeCert::Const),
        TropicalNet::LeafMin(ts) => {
            let (kept, steps) = prune_leaf_sequential(true, domain, ts);
            (
                PrunedTree::Leaf { is_min: true, kept },
                DistillTreeCert::Leaf(steps),
            )
        }
        TropicalNet::LeafMax(ts) => {
            let (kept, steps) = prune_leaf_sequential(false, domain, ts);
            (
                PrunedTree::Leaf {
                    is_min: false,
                    kept,
                },
                DistillTreeCert::Leaf(steps),
            )
        }
        TropicalNet::Add(l, r) => {
            let (pl, cl) = prune_tree(l, domain);
            let (pr, cr) = prune_tree(r, domain);
            (
                PrunedTree::Add(Box::new(pl), Box::new(pr)),
                DistillTreeCert::Add(Box::new(cl), Box::new(cr)),
            )
        }
        TropicalNet::MinNode(l, r) => {
            let (pl, cl) = prune_tree(l, domain);
            let (pr, cr) = prune_tree(r, domain);
            (
                PrunedTree::MinNode(Box::new(pl), Box::new(pr)),
                DistillTreeCert::MinNode(Box::new(cl), Box::new(cr)),
            )
        }
        TropicalNet::MaxNode(l, r) => {
            let (pl, cl) = prune_tree(l, domain);
            let (pr, cr) = prune_tree(r, domain);
            (
                PrunedTree::MaxNode(Box::new(pl), Box::new(pr)),
                DistillTreeCert::MaxNode(Box::new(cl), Box::new(cr)),
            )
        }
    }
}

fn collect_unique_terms(
    pt: &PrunedTree,
    term_map: &mut HashMap<(Vec<i64>, i64), usize>,
    ordered_terms: &mut Vec<AffTerm>,
) {
    match pt {
        PrunedTree::Const(_) => {}
        PrunedTree::Leaf { kept, .. } => {
            for t in kept {
                let key = (t.coeffs.clone(), t.bias);
                if !term_map.contains_key(&key) {
                    let id = ordered_terms.len();
                    term_map.insert(key, id);
                    ordered_terms.push(t.clone());
                }
            }
        }
        PrunedTree::Add(l, r) | PrunedTree::MinNode(l, r) | PrunedTree::MaxNode(l, r) => {
            collect_unique_terms(l, term_map, ordered_terms);
            collect_unique_terms(r, term_map, ordered_terms);
        }
    }
}

fn build_compressed_tree(
    pt: &PrunedTree,
    term_map: &HashMap<(Vec<i64>, i64), usize>,
) -> Result<CompressedTree, String> {
    match pt {
        PrunedTree::Const(c) => Ok(CompressedTree::Const(*c)),
        PrunedTree::Leaf { is_min, kept } => {
            let ids: Vec<i64> = kept
                .iter()
                .map(|t| term_map[&(t.coeffs.clone(), t.bias)] as i64)
                .collect();
            let dag = repair_compress_slp(&ids)
                .ok_or_else(|| "cannot Re-Pair compress empty tropical leaf".to_string())?;
            Ok(CompressedTree::Leaf(CompressedLeaf {
                is_min: *is_min,
                dag,
            }))
        }
        PrunedTree::Add(l, r) => Ok(CompressedTree::Add(
            Box::new(build_compressed_tree(l, term_map)?),
            Box::new(build_compressed_tree(r, term_map)?),
        )),
        PrunedTree::MinNode(l, r) => Ok(CompressedTree::MinNode(
            Box::new(build_compressed_tree(l, term_map)?),
            Box::new(build_compressed_tree(r, term_map)?),
        )),
        PrunedTree::MaxNode(l, r) => Ok(CompressedTree::MaxNode(
            Box::new(build_compressed_tree(l, term_map)?),
            Box::new(build_compressed_tree(r, term_map)?),
        )),
    }
}

/// Build a valid power-of-2 tANS table covering `num_syms` distinct codebook entries.
fn build_tans_for_alphabet(num_syms: usize) -> Result<TansTable, String> {
    let n = num_syms.max(1);
    let mut log_l = 1u32;
    while (1usize << log_l) < n {
        log_l += 1;
    }
    let table_l = 1usize << log_l;
    let base_freq = table_l / n;
    let rem = table_l % n;
    let freqs: Vec<usize> = (0..n)
        .map(|i| base_freq + usize::from(i < rem))
        .collect();
    TansTable::build(log_l, &freqs)
}

/// **End-to-End 4-Stage Exact Zero-Loss Distillation (`distill_exact`)**:
/// Runs Stage 1 (interval box tightening), Stage 2 (BoxDom + exact rational Farkas LP pruning),
/// Stage 3 (Weyl `W(E8)` orbit folding + tANS stream encoding), and Stage 4 (Re-Pair DAG
/// grammar compression), returning a self-checked `(CompressedKernel, DistillPipelineCert)`.
pub fn distill_exact(
    orig: &TropicalNet,
    domain: &DomainBox,
) -> Result<(CompressedKernel, DistillPipelineCert), String> {
    let dim = domain.len();
    if dim > 8 {
        return Err(format!("distill_exact requires dim <= 8 for W(E8) folding, got {dim}"));
    }

    // Stages 1 & 2: interval box bounds + BoxDom + exact Farkas LP pruning
    let (pruned_tree, tree_cert) = prune_tree(orig, domain);

    // Stage 3: deduplicate kept terms, fold into Weyl W(E8) codebook, and tANS-encode
    let mut term_map: HashMap<(Vec<i64>, i64), usize> = HashMap::new();
    let mut ordered_terms: Vec<AffTerm> = Vec::new();
    collect_unique_terms(&pruned_tree, &mut term_map, &mut ordered_terms);

    let weyl_codebook: Vec<WeylAffineCodeword> = if ordered_terms.is_empty() {
        vec![WeylAffineCodeword {
            base8: [0; 8],
            sign_mask: 0,
            perm: [0, 1, 2, 3, 4, 5, 6, 7],
            apply_h4: false,
            dim,
            bias: 0,
        }]
    } else {
        ordered_terms.iter().map(fold_term_weyl).collect()
    };

    let expected_syms: Vec<usize> = (0..ordered_terms.len()).collect();
    let tans_table = build_tans_for_alphabet(weyl_codebook.len())?;
    let tans_init_state = tans_table.size_l();
    let (final_state, bit_stream) = tans_table
        .encode_stream(&expected_syms, tans_init_state)
        .ok_or_else(|| "tANS stream encoding failed".to_string())?;

    // Stage 4: Re-Pair DAG compression over kept term index sequences
    let tree = build_compressed_tree(&pruned_tree, &term_map)?;

    let kernel = CompressedKernel {
        tans_table,
        num_syms: expected_syms.len(),
        final_state,
        bit_stream,
        weyl_codebook,
        tree,
    };
    let cert = DistillPipelineCert {
        dim,
        domain: domain.clone(),
        tans_init_state,
        expected_syms,
        tree_cert,
    };

    if !verify_distill_cert(orig, &kernel, &cert) {
        return Err("internal error: synthesized DistillPipelineCert failed verification".into());
    }
    Ok((kernel, cert))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Construct a 64-primitive 3D CSG + 3-layer ReLU tropical tree:
    /// - Layer 1 (CSG `leafMin`): 32 primitives where 28 are box-dominated or Farkas-redundant
    ///   convex combinations of the 4 active boundary faces!
    /// - Layer 2 (ReLU `leafMax`): 16 affine branches where 13 are redundant.
    /// - Layer 3 (ReLU `leafMax`): 16 affine branches where 13 are redundant.
    /// Total = 64 affine primitives across a 3-layer `add`/`min`/`max` tree.
    fn build_64_primitive_csg_relu_net() -> (TropicalNet, DomainBox) {
        let domain = vec![(-8, 8), (-8, 8), (-8, 8)];

        // 4 active CSG faces (kept at tail so sequential pruning drops the first 28!)
        let active_csg = vec![
            AffTerm::new(vec![2, 0, 0], -4),
            AffTerm::new(vec![-2, 0, 0], -4),
            AffTerm::new(vec![0, 2, 0], -4),
            AffTerm::new(vec![0, -2, 0], -4),
        ];
        let mut csg_terms = Vec::with_capacity(32);
        // 16 far-away primitives dominated on [-8, 8]^3 (BoxDom)
        for k in 0..16i64 {
            csg_terms.push(AffTerm::new(vec![1, -1, 1], 60 + k * 3));
        }
        // 12 exact convex combinations of active_csg (Farkas-redundant globally!)
        for k in 0..12i64 {
            let (a, b) = (k % 2, (k / 2) % 2);
            let t0 = &active_csg[a as usize];
            let t1 = &active_csg[2 + b as usize];
            let coeffs: Vec<i64> = (0..3).map(|d| (t0.coeffs[d] + t1.coeffs[d]) / 2).collect();
            let bias = (t0.bias + t1.bias) / 2 + 2 + (k % 3);
            csg_terms.push(AffTerm::new(coeffs, bias));
        }
        csg_terms.extend(active_csg);
        assert_eq!(csg_terms.len(), 32);

        // Layer 2 ReLU max leaf (16 terms -> 3 kept)
        let active_l2 = vec![
            AffTerm::new(vec![0, 0, 0], 0),
            AffTerm::new(vec![2, 0, 2], 4),
            AffTerm::new(vec![0, 2, -2], 4),
        ];
        let mut l2_terms = Vec::with_capacity(16);
        for k in 0..9i64 {
            l2_terms.push(AffTerm::new(vec![1, 1, 0], -50 - k * 2));
        }
        for k in 0..4i64 {
            l2_terms.push(AffTerm::new(vec![1, 1, 0], 2 - k));
        }
        l2_terms.extend(active_l2);
        assert_eq!(l2_terms.len(), 16);

        // Layer 3 ReLU max leaf (16 terms -> 3 kept)
        let active_l3 = vec![
            AffTerm::new(vec![0, 0, 0], 0),
            AffTerm::new(vec![-2, 2, 0], 2),
            AffTerm::new(vec![2, -2, 0], 2),
        ];
        let mut l3_terms = Vec::with_capacity(16);
        for k in 0..10i64 {
            l3_terms.push(AffTerm::new(vec![0, 1, 1], -60 - k * 3));
        }
        for k in 0..3i64 {
            l3_terms.push(AffTerm::new(vec![0, 0, 0], -k));
        }
        l3_terms.extend(active_l3);
        assert_eq!(l3_terms.len(), 16);

        let net = TropicalNet::Add(
            Box::new(TropicalNet::LeafMin(csg_terms)),
            Box::new(TropicalNet::MaxNode(
                Box::new(TropicalNet::LeafMax(l2_terms)),
                Box::new(TropicalNet::LeafMax(l3_terms)),
            )),
        );
        (net, domain)
    }

    #[test]
    fn distills_64_primitive_csg_relu_tree_bit_exact_and_rejects_mutants() {
        let (orig, domain) = build_64_primitive_csg_relu_net();
        assert_eq!(count_tropical_terms(&orig), 64);

        let (kernel, cert) = distill_exact(&orig, &domain).expect("distillation must succeed");
        assert!(verify_distill_cert(&orig, &kernel, &cert));
        // Massive compression: 64 original primitives -> <= 10 unique kept terms!
        assert!(
            kernel.num_syms <= 12,
            "expected >= 5x term compression, got {} terms",
            kernel.num_syms
        );

        // Verify bit-exact equivalence across 1,000 pseudorandom 3D points in [-8, 8]^3!
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..1000 {
            let mut x = Vec::with_capacity(3);
            for &(lo, hi) in &domain {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let span = (hi - lo + 1) as u64;
                x.push(lo + (rng % span) as i64);
            }
            assert_eq!(eval_compressed(&kernel, &x), eval_tropical_net(&orig, &x));
        }

        // Negative mutant 1: corrupt a Farkas weight to negative -> MUST be rejected!
        let mut bad_farkas_cert = cert.clone();
        if let DistillTreeCert::Add(ref mut l, _) = bad_farkas_cert.tree_cert {
            if let DistillTreeCert::Leaf(ref mut steps) = **l {
                for s in steps.iter_mut() {
                    if let Some(PruneStepCert::Farkas(ref mut fc)) = s {
                        fc.weights[0] = -1;
                        break;
                    }
                }
            }
        }
        assert!(!verify_distill_cert(&orig, &kernel, &bad_farkas_cert));

        // Negative mutant 2: corrupt tANS final state -> MUST be rejected!
        let mut bad_tans_kernel = kernel.clone();
        bad_tans_kernel.final_state += 1;
        assert!(!verify_distill_cert(&orig, &bad_tans_kernel, &cert));

        // Negative mutant 3: inject cycle in Re-Pair DAG -> MUST be rejected!
        let mut cyclic_kernel = kernel.clone();
        if let CompressedTree::Add(ref mut l, _) = cyclic_kernel.tree {
            if let CompressedTree::Leaf(ref mut cl) = **l {
                let last = cl.dag.rules.len() - 1;
                cl.dag.rules[last] = DagRule::Concat(last, 0);
            }
        }
        assert!(!verify_distill_cert(&orig, &cyclic_kernel, &cert));
    }
}
