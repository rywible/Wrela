//! Analytical cost models for Top-K structurally diverse extraction from `egg`
//! e-graphs.
//!
//! Models three hardware-relevant dimensions without inspecting `.Wrela` syntax:
//! 1. Instruction count (`w_inst`): ALU, multiply, SIMD128 lane ops, branches.
//! 2. Memory traffic (`w_mem`): linear-memory loads and stores.
//! 3. Estimated live `v128` register pressure (`w_v128_reg`): Ershov/Sethi–Ullman
//!    tree register-pressure estimate over `v128` subexpressions.

use crate::rvsdg::RvsdgExprJson;

/// Analytical cost profile weights used to extract structurally diverse
/// candidate kernels from saturated Tier 1 and Tier 2 e-graphs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostProfile {
    pub name: String,
    /// Weight per scalar/SIMD instruction.
    pub w_inst: u64,
    /// Weight per memory load/store.
    pub w_mem: u64,
    /// Weight per estimated simultaneously live `v128` register (Ershov number).
    pub w_v128_reg: u64,
    /// Weight per control-flow construct (`gamma`, `theta`, `switch`, `catchBreak`).
    pub w_ctrl: u64,
    /// Bias on commutative/associative orientation (0 = canonical, 1 = left-assoc,
    /// 2 = right-assoc, 3 = reversed operands, 4 = store-first scheduling).
    pub orientation_bias: u8,
    /// Deterministic salt for tie-breaking structural diversity across K profiles.
    pub diversity_salt: u64,
}

/// Summary breakdown of a candidate expression or region under the analytical
/// cost model (reported in tuning diagnostics).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnalyticalMetrics {
    pub inst_count: u64,
    pub mem_ops: u64,
    pub est_v128_regs: u64,
    pub ctrl_nodes: u64,
}

impl AnalyticalMetrics {
    pub fn score(&self, p: &CostProfile) -> u64 {
        self.inst_count
            .saturating_mul(p.w_inst)
            .saturating_add(self.mem_ops.saturating_mul(p.w_mem))
            .saturating_add(self.est_v128_regs.saturating_mul(p.w_v128_reg))
            .saturating_add(self.ctrl_nodes.saturating_mul(p.w_ctrl))
    }
}

/// Ershov / Sethi–Ullman estimate of live `v128` registers for an `RvsdgExprJson`,
/// alongside instruction count and memory load count.
pub fn analyze_expr_metrics(e: &RvsdgExprJson) -> AnalyticalMetrics {
    match e {
        RvsdgExprJson::Lit { ty, .. } => AnalyticalMetrics {
            inst_count: 1,
            mem_ops: 0,
            est_v128_regs: if ty == "v128" { 1 } else { 0 },
            ctrl_nodes: 0,
        },
        RvsdgExprJson::Var { .. }
        | RvsdgExprJson::SizeOf { .. }
        | RvsdgExprJson::AlignOf { .. }
        | RvsdgExprJson::OffsetOf { .. } => AnalyticalMetrics {
            inst_count: 1,
            mem_ops: 0,
            est_v128_regs: 0,
            ctrl_nodes: 0,
        },
        RvsdgExprJson::Binop { ty, op, a, b } => {
            let ma = analyze_expr_metrics(a);
            let mb = analyze_expr_metrics(b);
            let op_cost = match op.as_str() {
                "mul" => 3,
                "div" | "rem" => 6,
                _ => 1,
            };
            let is_v128 = ty == "v128";
            let regs = ershov_combine(ma.est_v128_regs, mb.est_v128_regs, is_v128);
            AnalyticalMetrics {
                inst_count: ma.inst_count + mb.inst_count + op_cost,
                mem_ops: ma.mem_ops + mb.mem_ops,
                est_v128_regs: regs,
                ctrl_nodes: 0,
            }
        }
        RvsdgExprJson::Unop { ty, a, .. } | RvsdgExprJson::Cast { ty, a } => {
            let ma = analyze_expr_metrics(a);
            let regs = if ty == "v128" {
                ma.est_v128_regs.max(1)
            } else {
                ma.est_v128_regs
            };
            AnalyticalMetrics {
                inst_count: ma.inst_count + 1,
                mem_ops: ma.mem_ops,
                est_v128_regs: regs,
                ctrl_nodes: 0,
            }
        }
        RvsdgExprJson::Load { ty, idx, .. } => {
            let mi = analyze_expr_metrics(idx);
            let regs = if ty == "v128" {
                mi.est_v128_regs.max(1)
            } else {
                mi.est_v128_regs
            };
            AnalyticalMetrics {
                inst_count: mi.inst_count + 2,
                mem_ops: mi.mem_ops + 1,
                est_v128_regs: regs,
                ctrl_nodes: 0,
            }
        }
        RvsdgExprJson::Lane { op, a, b } => {
            let ma = analyze_expr_metrics(a);
            let mb = analyze_expr_metrics(b);
            let lane_cost = match op.as_str() {
                "dotI16" | "swizzle" | "popcnt8" => 3,
                "satAdd16" | "satSub16" | "satAdd8" | "satSub8" | "satUAdd8" | "satUSub8"
                | "satUAdd16" | "satUSub16" => 2,
                _ => 2,
            };
            let regs = ershov_combine(ma.est_v128_regs.max(1), mb.est_v128_regs.max(1), true);
            AnalyticalMetrics {
                inst_count: ma.inst_count + mb.inst_count + lane_cost,
                mem_ops: ma.mem_ops + mb.mem_ops,
                est_v128_regs: regs,
                ctrl_nodes: 0,
            }
        }
        RvsdgExprJson::EnumMk { p, .. } => {
            let mp = analyze_expr_metrics(p);
            AnalyticalMetrics {
                inst_count: mp.inst_count + 1,
                mem_ops: mp.mem_ops,
                est_v128_regs: mp.est_v128_regs,
                ctrl_nodes: 0,
            }
        }
        RvsdgExprJson::StructMk { fs, .. } => {
            let mut m = AnalyticalMetrics::default();
            for f in fs {
                let mf = analyze_expr_metrics(f);
                m.inst_count += mf.inst_count;
                m.mem_ops += mf.mem_ops;
                m.est_v128_regs = m.est_v128_regs.max(mf.est_v128_regs);
            }
            m.inst_count += 1;
            m
        }
    }
}

/// Ershov / Sethi–Ullman register pressure combination rule.
#[inline]
pub fn ershov_combine(left: u64, right: u64, produces_v128: bool) -> u64 {
    if !produces_v128 && left == 0 && right == 0 {
        return 0;
    }
    let l = if produces_v128 { left.max(1) } else { left };
    let r = if produces_v128 { right.max(1) } else { right };
    if l == r {
        l + 1
    } else {
        l.max(r)
    }
}

/// Generate `k` deterministic, structurally diverse analytical cost profiles
/// (clamped to `[1, 100]`, with Phase 5's recommended range `20..=100`).
pub fn diverse_cost_profiles(k: usize) -> Vec<CostProfile> {
    let k = k.clamp(1, 100);
    let base: [(&str, u64, u64, u64, u64, u8); 12] = [
        ("balanced_canon", 10, 25, 18, 30, 0),
        ("min_inst_right_assoc", 25, 10, 8, 20, 2),
        ("min_v128_reg_pressure", 8, 15, 45, 20, 0),
        ("min_memory_traffic", 8, 50, 15, 20, 0),
        ("min_control_flow", 10, 15, 12, 60, 0),
        ("left_assoc_schedule", 12, 20, 18, 25, 1),
        ("commuted_operands", 12, 20, 18, 25, 3),
        ("store_first_schedule", 10, 30, 15, 25, 4),
        ("simd_throughput", 18, 22, 35, 28, 2),
        ("low_spill_commuted", 9, 18, 42, 22, 3),
        ("compact_code", 30, 12, 6, 40, 0),
        ("latency_hiding", 14, 38, 26, 32, 4),
    ];

    let mut profiles = Vec::with_capacity(k);
    for i in 0..k {
        let (name, w_inst, w_mem, w_v128_reg, w_ctrl, orient) = base[i % base.len()];
        let tier = (i / base.len()) as u64;
        // Deterministic perturbation across extra profiles up to K=100.
        let salt = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (tier << 8);
        profiles.push(CostProfile {
            name: if tier == 0 {
                name.to_string()
            } else {
                format!("{name}_v{tier}")
            },
            w_inst: w_inst + ((salt & 7) * 2),
            w_mem: w_mem + (((salt >> 3) & 7) * 3),
            w_v128_reg: w_v128_reg + (((salt >> 6) & 7) * 4),
            w_ctrl: w_ctrl + (((salt >> 9) & 7) * 3),
            orientation_bias: ((orient as usize + i / base.len()) % 5) as u8,
            diversity_salt: salt,
        });
    }
    profiles
}
