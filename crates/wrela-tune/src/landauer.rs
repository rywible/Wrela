//! Phase 19: Landauer Bit-Erasure Cost Metric & DreamCoder Sleep Combinator Extractor.
//!
//! Architecture boundary (100% syntax-blind on `.Wrela` source):
//! - Operates strictly on Lean-exported `RvsdgProgJson` / `RvsdgRegionJson` /
//!   `LeanRewriteStep` structures.
//! - Computes worst-case Landauer bit-erasure (`erased_bits_of_region`, matching
//!   `LandauerGodel.erasedBitsOfStmt`), identifies zero-erasure bijective XOR-shear
//!   assignments, computes combined `(fuel, tape_bits)` Pareto scores for `egg`/STOKE,
//!   and extracts recurring verified rewrite macros (`SleepCombinator`) during sleep.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::rvsdg::{LeanRewriteStep, RvsdgExprJson, RvsdgProgJson, RvsdgRegionJson};

/// Summary of Landauer bit erasure across an RVSDG function or program.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LandauerCostMetrics {
    /// Worst-case erased bits (exact mirror of Lean `erasedBitsOfStmt`).
    pub erased_bits: u64,
    /// Number of zero-erasure bijective XOR-shear assignments (`x <- x ^ rhs`, `x ∉ FV(rhs)`).
    pub bijective_assigns: usize,
    /// Number of irreversible assignments.
    pub irreversible_assigns: usize,
    /// Number of irreversible memory stores.
    pub irreversible_stores: usize,
    /// Number of control-flow branch/loop decision bits.
    pub control_decision_bits: u64,
}

impl LandauerCostMetrics {
    /// Combined Pareto objective weighting execution fuel and Landauer tape bits.
    #[inline]
    pub fn composite_score(&self, fuel: u64, tape_weight: u64) -> u64 {
        fuel.saturating_add(self.erased_bits.saturating_mul(tape_weight))
    }
}

fn ty_size_bits(ty: &str) -> u64 {
    match ty {
        "i8" | "u8" => 8,
        "i16" | "u16" | "fix16" | "q15" | "q12" | "bam16" => 16,
        "i32" => 32,
        "i64" => 64,
        "v128" => 128,
        "void" => 0,
        _ => 64,
    }
}

fn is_scalar_ty(ty: &str) -> bool {
    crate::rvsdg::is_scalar_ty(ty) && ty != "v128"
}

/// Check whether variable `var` occurs free inside `expr`.
pub fn expr_mentions_var(var: &str, expr: &RvsdgExprJson) -> bool {
    match expr {
        RvsdgExprJson::Var { n } => n == var,
        RvsdgExprJson::Binop { a, b, .. } | RvsdgExprJson::Lane { a, b, .. } => {
            expr_mentions_var(var, a) || expr_mentions_var(var, b)
        }
        RvsdgExprJson::Unop { a, .. }
        | RvsdgExprJson::Cast { a, .. }
        | RvsdgExprJson::EnumMk { p: a, .. } => expr_mentions_var(var, a),
        RvsdgExprJson::Load { idx, .. } => expr_mentions_var(var, idx),
        RvsdgExprJson::StructMk { fs, .. } => fs.iter().any(|e| expr_mentions_var(var, e)),
        RvsdgExprJson::Lit { .. }
        | RvsdgExprJson::SizeOf { .. }
        | RvsdgExprJson::AlignOf { .. }
        | RvsdgExprJson::OffsetOf { .. } => false,
    }
}

/// Exact mirror of Lean `isBijectiveXorAssign`:
/// recognizes `x <- x ^ rhs` (or `rhs ^ x`) where `x` is not free in `rhs`.
pub fn is_bijective_xor_assign(name: &str, expr: &RvsdgExprJson) -> bool {
    if let RvsdgExprJson::Binop { ty, op, a, b } = expr {
        if !is_scalar_ty(ty) || op != "bxor" {
            return false;
        }
        if let RvsdgExprJson::Var { n } = a.as_ref() {
            if n == name && !expr_mentions_var(name, b) {
                return true;
            }
        }
        if let RvsdgExprJson::Var { n } = b.as_ref() {
            if n == name && !expr_mentions_var(name, a) {
                return true;
            }
        }
    }
    false
}

fn expr_target_bits(expr: &RvsdgExprJson) -> u64 {
    match expr {
        RvsdgExprJson::Lit { ty, .. }
        | RvsdgExprJson::Binop { ty, .. }
        | RvsdgExprJson::Unop { ty, .. }
        | RvsdgExprJson::Load { ty, .. }
        | RvsdgExprJson::Cast { ty, .. }
        | RvsdgExprJson::EnumMk { ty, .. }
        | RvsdgExprJson::StructMk { ty, .. } => ty_size_bits(ty),
        RvsdgExprJson::Lane { .. } => 128,
        _ => 64,
    }
}

/// Compute exact Landauer bit-erasure metrics over an exported `RvsdgRegionJson`.
pub fn analyze_region_landauer_cost(region: &RvsdgRegionJson) -> LandauerCostMetrics {
    let mut m = LandauerCostMetrics::default();
    match region {
        RvsdgRegionJson::Noop
        | RvsdgRegionJson::Brk
        | RvsdgRegionJson::Ret { .. }
        | RvsdgRegionJson::BakeLut { .. }
        | RvsdgRegionJson::AssignComptime { .. } => {}
        RvsdgRegionJson::Assign { n, e } => {
            if is_bijective_xor_assign(n, e) {
                m.bijective_assigns = 1;
            } else {
                m.irreversible_assigns = 1;
                m.erased_bits = expr_target_bits(e);
            }
        }
        RvsdgRegionJson::Store { ty, .. } => {
            m.irreversible_stores = 1;
            m.erased_bits = ty_size_bits(ty);
        }
        RvsdgRegionJson::Call { .. } => {
            m.irreversible_assigns = 1;
            m.erased_bits = 64;
        }
        RvsdgRegionJson::Seq { a, b } => {
            let ma = analyze_region_landauer_cost(a);
            let mb = analyze_region_landauer_cost(b);
            m.erased_bits = ma.erased_bits.saturating_add(mb.erased_bits);
            m.bijective_assigns = ma.bijective_assigns + mb.bijective_assigns;
            m.irreversible_assigns = ma.irreversible_assigns + mb.irreversible_assigns;
            m.irreversible_stores = ma.irreversible_stores + mb.irreversible_stores;
            m.control_decision_bits = ma.control_decision_bits + mb.control_decision_bits;
        }
        RvsdgRegionJson::Gamma { t, e, .. } => {
            let mt = analyze_region_landauer_cost(t);
            let me = analyze_region_landauer_cost(e);
            m.erased_bits = 1 + mt.erased_bits.max(me.erased_bits);
            m.bijective_assigns = mt.bijective_assigns.max(me.bijective_assigns);
            m.irreversible_assigns = mt.irreversible_assigns.max(me.irreversible_assigns);
            m.irreversible_stores = mt.irreversible_stores.max(me.irreversible_stores);
            m.control_decision_bits = 1 + mt.control_decision_bits.max(me.control_decision_bits);
        }
        RvsdgRegionJson::Theta { b, .. } => {
            let mb = analyze_region_landauer_cost(b);
            m.erased_bits = 1 + mb.erased_bits;
            m.bijective_assigns = mb.bijective_assigns;
            m.irreversible_assigns = mb.irreversible_assigns;
            m.irreversible_stores = mb.irreversible_stores;
            m.control_decision_bits = 1 + mb.control_decision_bits;
        }
        RvsdgRegionJson::ComptimeFor { lo, hi, b, .. } => {
            let trips = hi.saturating_sub(*lo);
            let mb = analyze_region_landauer_cost(b);
            m.erased_bits = trips.saturating_mul(mb.erased_bits);
            m.bijective_assigns = (trips as usize).saturating_mul(mb.bijective_assigns);
            m.irreversible_assigns = (trips as usize).saturating_mul(mb.irreversible_assigns);
            m.irreversible_stores = (trips as usize).saturating_mul(mb.irreversible_stores);
            m.control_decision_bits = trips.saturating_mul(mb.control_decision_bits);
        }
        RvsdgRegionJson::Switch { arms, d, .. } => {
            let md = analyze_region_landauer_cost(d);
            let mut max_e = md.erased_bits;
            let mut max_c = md.control_decision_bits;
            let mut max_b = md.bijective_assigns;
            let mut max_ia = md.irreversible_assigns;
            let mut max_is = md.irreversible_stores;
            for arm in arms {
                let ma = analyze_region_landauer_cost(&arm.b);
                max_e = max_e.max(ma.erased_bits);
                max_c = max_c.max(ma.control_decision_bits);
                max_b = max_b.max(ma.bijective_assigns);
                max_ia = max_ia.max(ma.irreversible_assigns);
                max_is = max_is.max(ma.irreversible_stores);
            }
            m.erased_bits = 1 + max_e;
            m.bijective_assigns = max_b;
            m.irreversible_assigns = max_ia;
            m.irreversible_stores = max_is;
            m.control_decision_bits = 1 + max_c;
        }
        RvsdgRegionJson::CatchBreak { b, ob } => {
            let mb = analyze_region_landauer_cost(b);
            let mo = analyze_region_landauer_cost(ob);
            m.erased_bits = 1 + mb.erased_bits.saturating_add(mo.erased_bits);
            m.bijective_assigns = mb.bijective_assigns + mo.bijective_assigns;
            m.irreversible_assigns = mb.irreversible_assigns + mo.irreversible_assigns;
            m.irreversible_stores = mb.irreversible_stores + mo.irreversible_stores;
            m.control_decision_bits = 1 + mb.control_decision_bits + mo.control_decision_bits;
        }
    }
    m
}

/// Analyze Landauer bit-erasure cost for a named function in an exported `RvsdgProgJson`.
pub fn analyze_fn_landauer_cost(prog: &RvsdgProgJson, fn_name: &str) -> Option<LandauerCostMetrics> {
    prog.fns
        .iter()
        .find(|f| f.name == fn_name)
        .map(|f| analyze_region_landauer_cost(&f.body))
}

/// DreamCoder sleep-phase discovered rewrite combinator (recurring rule sequence
/// ready for `LandauerGodel.promoteDefectCombinator`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepCombinator {
    pub name: String,
    pub rule_pattern: Vec<String>,
    pub support_count: usize,
    pub sample_trace: String,
}

/// Mine recurring verified rewrite rule patterns (`len >= 1`) across a library of
/// certified rewrite traces discovered by `wrela-tune` / STOKE.
pub fn extract_sleep_combinators(
    traces: &[Vec<LeanRewriteStep>],
    min_support: usize,
) -> Vec<SleepCombinator> {
    let mut counts: BTreeMap<Vec<String>, (usize, String)> = BTreeMap::new();
    for tr in traces {
        if tr.is_empty() {
            continue;
        }
        let rule_seq: Vec<String> = tr
            .iter()
            .map(|s| match s {
                LeanRewriteStep::Tier1 { rule, .. } => format!("t1:{rule}"),
                LeanRewriteStep::Tier2 { rule, .. } => format!("t2:{rule}"),
            })
            .collect();
        let serialized = tr
            .iter()
            .map(|s| s.render())
            .collect::<Vec<_>>()
            .join(";");
        let entry = counts.entry(rule_seq).or_insert((0, serialized));
        entry.0 += 1;
    }
    let mut out = Vec::new();
    for (idx, (pattern, (count, sample))) in counts.into_iter().enumerate() {
        if count >= min_support.max(1) {
            out.push(SleepCombinator {
                name: format!("dreamcoder_comb_{idx}"),
                rule_pattern: pattern,
                support_count: count,
                sample_trace: sample,
            });
        }
    }
    out.sort_by(|a, b| b.support_count.cmp(&a.support_count));
    out
}

/// Extract the true 2D Pareto-optimal frontier over `(fuel, erased_bits)`
/// (returns all non-dominated candidates sorted ascending by fuel).
pub fn pareto_frontier(
    candidates: &[(usize, u64, LandauerCostMetrics)],
) -> Vec<(usize, u64, u64)> {
    let mut frontier = Vec::new();
    for &(id_a, fuel_a, ref m_a) in candidates {
        let bits_a = m_a.erased_bits;
        let dominated = candidates.iter().any(|&(id_b, fuel_b, ref m_b)| {
            let bits_b = m_b.erased_bits;
            id_b != id_a
                && fuel_b <= fuel_a
                && bits_b <= bits_a
                && (fuel_b < fuel_a || bits_b < bits_a)
        });
        if !dominated {
            frontier.push((id_a, fuel_a, bits_a));
        }
    }
    frontier.sort_by_key(|&(_, fuel, bits)| (fuel, bits));
    frontier
}

/// Scalarized weighted-sum ranking over `(fuel + tape_weight * erased_bits)` (ascending).
pub fn rank_by_weighted_score(
    candidates: &[(usize, u64, LandauerCostMetrics)],
    tape_weight: u64,
) -> Vec<(usize, u64)> {
    let mut scored: Vec<(usize, u64)> = candidates
        .iter()
        .map(|(id, fuel, m)| (*id, m.composite_score(*fuel, tape_weight)))
        .collect();
    scored.sort_by_key(|&(_, score)| score);
    scored
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bijective_xor_swap_has_zero_erased_bits() {
        let mk_xor = |dst: &str, other: &str| RvsdgRegionJson::Assign {
            n: dst.to_string(),
            e: RvsdgExprJson::Binop {
                ty: "i32".to_string(),
                op: "bxor".to_string(),
                a: Box::new(RvsdgExprJson::Var { n: dst.to_string() }),
                b: Box::new(RvsdgExprJson::Var {
                    n: other.to_string(),
                }),
            },
        };
        let swap = RvsdgRegionJson::Seq {
            a: Box::new(mk_xor("a", "b")),
            b: Box::new(RvsdgRegionJson::Seq {
                a: Box::new(mk_xor("b", "a")),
                b: Box::new(mk_xor("a", "b")),
            }),
        };
        let m = analyze_region_landauer_cost(&swap);
        assert_eq!(m.erased_bits, 0);
        assert_eq!(m.bijective_assigns, 3);
        assert_eq!(m.irreversible_assigns, 0);
    }

    #[test]
    fn irreversible_store_and_branch_count_exact_erased_bits() {
        let region = RvsdgRegionJson::Gamma {
            c: RvsdgExprJson::Var {
                n: "flag".to_string(),
            },
            t: Box::new(RvsdgRegionJson::Store {
                slice: crate::rvsdg::SliceRefJson {
                    seg: "state".to_string(),
                    off: 0,
                    len: 1024,
                    is_mut: true,
                },
                ty: "i32".to_string(),
                idx: RvsdgExprJson::Lit {
                    ty: "i32".to_string(),
                    v: "0".to_string(),
                },
                e: RvsdgExprJson::Lit {
                    ty: "i32".to_string(),
                    v: "42".to_string(),
                },
            }),
            e: Box::new(RvsdgRegionJson::Noop),
        };
        let m = analyze_region_landauer_cost(&region);
        // 1 branch decision bit + 32 overwritten store bits = 33 erased bits.
        assert_eq!(m.erased_bits, 33);
        assert_eq!(m.irreversible_stores, 1);
        assert_eq!(m.control_decision_bits, 1);
    }
}
