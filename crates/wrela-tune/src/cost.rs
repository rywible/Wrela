//! Target-aware analytical cost models for Top-K structurally diverse extraction
//! from `egg` e-graphs.
//!
//! Models four hardware-relevant dimensions parameterized by [`CpuTarget`]:
//! 1. Instruction count (`w_inst`): ALU, multiply, SIMD128 lane ops.
//! 2. Memory traffic (`w_mem`): linear-memory loads and stores.
//! 3. Estimated live `v128` register pressure (`w_v128_reg`): Ershov/Sethi–Ullman
//!    tree register-pressure estimate over `v128` subexpressions, scaled to the
//!    target CPU's SIMD register file (`AppleM4` 32 NEON, `Rpi5` narrower 2-wide
//!    NEON, `GenericX86_64` 16 XMM).
//! 4. Control-flow cost (`w_ctrl`) and scheduling preference (`prefer_store_first`).

use crate::bench::CpuTarget;
use crate::rvsdg::RvsdgExprJson;

/// Microarchitectural baseline model for a physical [`CpuTarget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetArchModel {
    pub target: CpuTarget,
    pub v128_reg_budget: u64,
    pub w_inst: u64,
    pub w_mem: u64,
    pub w_v128_reg: u64,
    pub w_ctrl: u64,
    /// Scheduling tie-breaker: `true` favors issuing independent stores before
    /// dependent register-heavy assigns (hiding store-buffer latency on wide OoO
    /// cores like Apple M4); `false` favors keeping assigns compact before stores
    /// (reducing live pressure on narrower cores like RPi5 / x86-64 XMM).
    pub prefer_store_first: bool,
    /// Default AC/commutation orientation for this target (`0` = canonical,
    /// `1` = left-assoc compact, `2` = right-assoc ILP tree).
    pub default_orientation: u8,
}

impl TargetArchModel {
    pub const fn for_target(target: CpuTarget) -> Self {
        match target {
            CpuTarget::AppleM4 => Self {
                target,
                v128_reg_budget: 32,
                w_inst: 10,
                w_mem: 32,
                w_v128_reg: 12,
                w_ctrl: 38,
                prefer_store_first: true,
                default_orientation: 0,
            },
            CpuTarget::Rpi5 => Self {
                target,
                v128_reg_budget: 16,
                w_inst: 14,
                w_mem: 28,
                w_v128_reg: 34,
                w_ctrl: 30,
                prefer_store_first: false,
                default_orientation: 1,
            },
            CpuTarget::GenericX86_64 => Self {
                target,
                v128_reg_budget: 16,
                w_inst: 12,
                w_mem: 26,
                w_v128_reg: 42,
                w_ctrl: 34,
                prefer_store_first: false,
                default_orientation: 2,
            },
        }
    }

    /// Commensurable target-specific analytical score used to compare and rank
    /// candidates extracted from different diversity profiles on the same scale.
    pub fn score(&self, m: &AnalyticalMetrics) -> u64 {
        let spill_excess = m.est_v128_regs.saturating_sub(self.v128_reg_budget / 4);
        let sched_pen = if self.prefer_store_first {
            m.assign_before_store_pairs.saturating_mul(6)
        } else {
            m.store_before_assign_pairs.saturating_mul(6)
        };
        m.inst_count
            .saturating_mul(self.w_inst)
            .saturating_add(m.mem_ops.saturating_mul(self.w_mem))
            .saturating_add(m.est_v128_regs.saturating_mul(self.w_v128_reg))
            .saturating_add(spill_excess.saturating_mul(self.w_v128_reg))
            .saturating_add(m.ctrl_nodes.saturating_mul(self.w_ctrl))
            .saturating_add(sched_pen)
    }
}

/// Analytical cost profile weights used to extract structurally diverse
/// candidate kernels from saturated Tier 1 and Tier 2 e-graphs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostProfile {
    pub name: String,
    pub target: CpuTarget,
    /// Weight per scalar/SIMD instruction.
    pub w_inst: u64,
    /// Weight per memory load/store.
    pub w_mem: u64,
    /// Weight per estimated simultaneously live `v128` register (Ershov number).
    pub w_v128_reg: u64,
    /// Weight per control-flow construct (`gamma`, `theta`, `switch`, `catchBreak`).
    pub w_ctrl: u64,
    /// Bias on commutative/associative orientation (0 = original/minimal, 1 = left-assoc,
    /// 2 = right-assoc, 3 = reversed operands, 4 = store-first scheduling).
    pub orientation_bias: u8,
    /// Deterministic salt for tie-breaking structural diversity across K profiles.
    pub diversity_salt: u64,
}

/// Summary breakdown of a candidate expression or region under the analytical
/// cost model (reported in tuning diagnostics and scored commensurably via
/// [`TargetArchModel::score`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnalyticalMetrics {
    pub inst_count: u64,
    pub mem_ops: u64,
    pub est_v128_regs: u64,
    pub ctrl_nodes: u64,
    pub store_before_assign_pairs: u64,
    pub assign_before_store_pairs: u64,
}

impl AnalyticalMetrics {
    pub fn score(&self, p: &CostProfile) -> u64 {
        let sched_pen = if p.orientation_bias == 4 {
            self.assign_before_store_pairs.saturating_mul(6)
        } else {
            self.store_before_assign_pairs.saturating_mul(6)
        };
        self.inst_count
            .saturating_mul(p.w_inst)
            .saturating_add(self.mem_ops.saturating_mul(p.w_mem))
            .saturating_add(self.est_v128_regs.saturating_mul(p.w_v128_reg))
            .saturating_add(self.ctrl_nodes.saturating_mul(p.w_ctrl))
            .saturating_add(sched_pen)
    }

    pub fn target_score(&self, target: CpuTarget) -> u64 {
        TargetArchModel::for_target(target).score(self)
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
            ..Default::default()
        },
        RvsdgExprJson::Var { .. }
        | RvsdgExprJson::SizeOf { .. }
        | RvsdgExprJson::AlignOf { .. }
        | RvsdgExprJson::OffsetOf { .. } => AnalyticalMetrics {
            inst_count: 1,
            ..Default::default()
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
                ..Default::default()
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
                ..Default::default()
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
                ..Default::default()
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
                ..Default::default()
            }
        }
        RvsdgExprJson::EnumMk { p, .. } => {
            let mp = analyze_expr_metrics(p);
            AnalyticalMetrics {
                inst_count: mp.inst_count + 1,
                mem_ops: mp.mem_ops,
                est_v128_regs: mp.est_v128_regs,
                ..Default::default()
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
/// anchored to `target`'s [`TargetArchModel`] (clamped to `[1, 100]`).
pub fn diverse_cost_profiles_for_target(target: CpuTarget, k: usize) -> Vec<CostProfile> {
    let k = k.clamp(1, 100);
    let arch = TargetArchModel::for_target(target);
    let base: [(&str, i64, i64, i64, i64, u8); 12] = [
        ("target_baseline", 0, 0, 0, 0, if arch.prefer_store_first { 4 } else { 0 }),
        ("balanced_canon", 0, 0, 0, 0, 0),
        ("min_inst_right_assoc", 14, -6, -4, -6, 2),
        ("min_v128_reg_pressure", -2, -4, 28, -4, 0),
        ("min_memory_traffic", -2, 26, 0, -4, 0),
        ("min_control_flow", 0, -6, -4, 28, 0),
        ("left_assoc_schedule", 2, 0, 4, -2, 1),
        ("commuted_operands", 2, 0, 4, -2, 3),
        ("store_first_schedule", 0, 8, 0, -2, 4),
        ("simd_throughput", 8, 2, 18, 0, 2),
        ("low_spill_commuted", -1, -2, 24, -4, 3),
        ("latency_hiding", 4, 16, 10, 4, 4),
    ];

    let clamp_w = |base_w: u64, delta: i64| -> u64 {
        (base_w as i64 + delta).max(2) as u64
    };

    let target_salt = match target {
        CpuTarget::AppleM4 => 0x1111_2222_3333_4444u64,
        CpuTarget::Rpi5 => 0x5555_6666_7777_8888u64,
        CpuTarget::GenericX86_64 => 0x9999_AAAA_BBBB_CCCCu64,
    };

    let mut profiles = Vec::with_capacity(k);
    for i in 0..k {
        let (name, d_inst, d_mem, d_reg, d_ctrl, orient) = base[i % base.len()];
        let tier = (i / base.len()) as u64;
        let salt = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ target_salt ^ (tier << 8);
        profiles.push(CostProfile {
            name: if tier == 0 {
                format!("{}_{}", target.cli_name(), name)
            } else {
                format!("{}_{}_v{}", target.cli_name(), name, tier)
            },
            target,
            w_inst: clamp_w(arch.w_inst, d_inst) + ((salt & 3) * 2),
            w_mem: clamp_w(arch.w_mem, d_mem) + (((salt >> 2) & 3) * 3),
            w_v128_reg: clamp_w(arch.w_v128_reg, d_reg) + (((salt >> 4) & 3) * 4),
            w_ctrl: clamp_w(arch.w_ctrl, d_ctrl) + (((salt >> 6) & 3) * 3),
            orientation_bias: if i < base.len() {
                orient
            } else {
                ((orient as usize + i / base.len()) % 5) as u8
            },
            diversity_salt: salt,
        });
    }
    profiles
}

/// Convenience wrapper using [`CpuTarget::AppleM4`].
pub fn diverse_cost_profiles(k: usize) -> Vec<CostProfile> {
    diverse_cost_profiles_for_target(CpuTarget::AppleM4, k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_models_differentiate_scheduling_and_register_pressure() {
        let store_first = AnalyticalMetrics {
            inst_count: 10,
            mem_ops: 2,
            est_v128_regs: 4,
            ctrl_nodes: 0,
            store_before_assign_pairs: 1,
            assign_before_store_pairs: 0,
        };
        let assign_first = AnalyticalMetrics {
            store_before_assign_pairs: 0,
            assign_before_store_pairs: 1,
            ..store_first
        };
        // Apple M4 prefers store-first scheduling; RPi5 & x86_64 prefer assign-first.
        assert!(store_first.target_score(CpuTarget::AppleM4) < assign_first.target_score(CpuTarget::AppleM4));
        assert!(assign_first.target_score(CpuTarget::Rpi5) < store_first.target_score(CpuTarget::Rpi5));
        assert!(assign_first.target_score(CpuTarget::GenericX86_64) < store_first.target_score(CpuTarget::GenericX86_64));
        // x86_64 penalizes high v128 register pressure more heavily than Apple M4.
        let high_v128 = AnalyticalMetrics {
            inst_count: 10,
            mem_ops: 1,
            est_v128_regs: 10,
            ctrl_nodes: 0,
            store_before_assign_pairs: 0,
            assign_before_store_pairs: 0,
        };
        assert!(high_v128.target_score(CpuTarget::GenericX86_64) > high_v128.target_score(CpuTarget::AppleM4));
    }
}
