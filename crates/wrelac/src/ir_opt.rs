//! Unified Region-SSA Optimizer Pipeline (`wrelac/src/ir_opt.rs`).
//!
//! Replaces the 2,258-LOC AST optimizer (`opt.rs`) with clean SSA passes over `ir::IrModule`:
//!   1. `inline_module`          : Inlines `inline_hint` functions via simple ID offset remapping
//!   2. `unroll_for_loops`       : Expands `@unroll(N)` counted loops
//!   3. `simplify_and_dce`       : Constant folding, algebraic/SIMD peepholes, interval bounds-check
//!                                 elimination, dead branch pruning, and dead-op DCE
//!   4. `licm_loops`             : Hoists loop-invariant pure SSA ops out of `For`/`While` loops
//!   5. `mem_opt`                : `BufId`-aware loop `mem2reg`, load/store forwarding & DSE
//!   6. `vectorize_par_for`      : Auto-vectorizes `par_for` loops to 4-wide `i32x4` SIMD128 + scalar tail
//!   7. `egraph_opt_func`        : Whole-DAG `egg` equality saturation for `I32` & `V128`
//!   8. `dce_funcs`              : Reachability pruning of unused non-exported functions

use std::collections::{HashMap, HashSet};

use crate::egraph::{
    expr_dag_profile_cost, expr_dag_stats, optimize_kernel_bounded, optimize_v128, v128_dag_stats,
    IrExpr, Profile, V128Expr,
};
use crate::ir::*;

/// Per-pass isolation flags for deterministic compiler bisection & hardening.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptFlags {
    pub enable_coi: bool,
    pub enable_fuse_buf: bool,
    pub enable_fuse_ticks: bool,
    pub enable_lut4: bool,
    pub enable_narrow_i16: bool,
    pub enable_tropical_egg: bool,
}

impl Default for OptFlags {
    fn default() -> Self {
        Self {
            enable_coi: true,
            enable_fuse_buf: true,
            enable_fuse_ticks: true,
            enable_lut4: true,
            enable_narrow_i16: true,
            enable_tropical_egg: true,
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct OptStats {
    pub inlined_calls: usize,
    pub const_folds: usize,
    pub simd_peepholes: usize,
    pub dead_branches: usize,
    pub dead_lets: usize,
    pub licm_hoists: usize,
    pub mem2reg_loops: usize,
    pub load_forwards: usize,
    pub dead_stores: usize,
    pub bounds_checks_eliminated: usize,
    pub par_for_vectorized: usize,
    pub par_for_narrowed_i16x8: usize,
    pub tropical_rewrites: usize,
    pub lut4_lowered: usize,
    pub egraph_hits: usize,
    pub egraph_muls_saved: usize,
    pub coi_ops_removed: usize,
    pub bufs_fused: usize,
    pub ticks_fused: usize,
    pub funcs_pruned: usize,
}

/// Runs inlining only (used to measure pre-egraph pure kernel DAG stats accurately).
pub fn inline_only_for_stats(m: &mut IrModule) {
    let mut stats = OptStats::default();
    for _ in 0..4 {
        let before = stats.inlined_calls;
        inline_module(m, &mut stats);
        if stats.inlined_calls == before {
            break;
        }
    }
}

pub fn optimize_ir_module(m: &mut IrModule, profile: Profile) -> OptStats {
    optimize_ir_module_with_flags(m, profile, OptFlags::default(), false)
        .expect("default IR optimization failed")
}

pub fn optimize_ir_module_with_flags(
    m: &mut IrModule,
    profile: Profile,
    flags: OptFlags,
    bounds_checked: bool,
) -> Result<OptStats, String> {
    let mut stats = OptStats::default();

    // Pass 1: Inlining (up to 4 rounds for nested helpers)
    for _ in 0..4 {
        let before = stats.inlined_calls;
        inline_module(m, &mut stats);
        if stats.inlined_calls == before {
            break;
        }
    }

    // Whole-program structural synthesis (COI output slicing & multi-tick temporal fusion)
    if flags.enable_coi {
        crate::slice::synthesize_coi_slices(m, bounds_checked, &mut stats)?;
    }
    if flags.enable_fuse_ticks {
        crate::slice::synthesize_fused_ticks(m, &mut stats)?;
    }

    // Per-function optimization pipeline (runs over original, `slice_*`, and `fused_*` fns!)
    for f in &mut m.funcs {
        unroll_for_in_func(f, &mut stats);
        for _ in 0..2 {
            simplify_func(f, &mut stats);
        }
        if flags.enable_fuse_buf {
            crate::slice::fuse_scratch_buffers_func(f, &m.buffers, &mut stats);
        }
        if flags.enable_tropical_egg {
            tropical_and_sat_rewrite_func(f, &mut stats);
        }
        licm_func(f, &mut stats);
        mem_opt_func(f, &m.buffers, &mut stats);
        vectorize_par_for_func(f, flags.enable_narrow_i16, &mut stats);
        egraph_opt_func(f, profile, flags.enable_tropical_egg, &mut stats);
        if flags.enable_lut4 {
            lower_lut4_func(f, &mut stats);
        }
        simplify_func(f, &mut stats);
    }

    // Pass 8: Prune unreachable non-exported functions (trims unused std/math helpers!)
    dce_funcs(m, &mut stats);

    Ok(stats)
}

// ============================================================================
// Pass 1: Zero-Shadowing SSA Inlining
// ============================================================================

fn block_has_return(b: &IrBlock) -> bool {
    let mut found = false;
    for op in &b.ops {
        if matches!(op, IrOp::Return(_)) {
            return true;
        }
        op.visit_subblocks(|sb| found |= block_has_return(sb));
        if found {
            return true;
        }
    }
    false
}

fn remap_block(blk: &IrBlock, vo: u32, so: u32, repl: &HashMap<ValId, ValId>) -> IrBlock {
    let rv = |v: ValId| {
        let r = ValId(v.0 + vo);
        repl.get(&r).copied().unwrap_or(r)
    };
    let mut out = blk.clone();
    fn go(b: &mut IrBlock, vo: u32, so: u32, repl: &HashMap<ValId, ValId>, rv: &impl Fn(ValId) -> ValId) {
        for op in &mut b.ops {
            if let Some(d) = op.def_val_mut() {
                *d = rv(*d);
            }
            op.visit_uses_mut(|v| *v = rv(*v));
            op.visit_slots_mut(|s| s.0 += so);
            op.visit_subblocks_mut(|sb| go(sb, vo, so, repl, rv));
        }
        if let Some(res) = &mut b.result {
            *res = rv(*res);
        }
    }
    go(&mut out, vo, so, repl, &rv);
    out
}

fn inline_module(m: &mut IrModule, stats: &mut OptStats) {
    let snap: Vec<IrFunc> = m.funcs.clone();
    let inlineable: Vec<bool> = snap
        .iter()
        .map(|f| {
            f.inline_hint
                && !f.name.starts_with("__wrela_ir_q__")
                && !block_has_return(&f.body)
                && (f.ret == Ty::Void || f.body.result.is_some())
                && f.vals.len() <= 256
        })
        .collect();

    for (fi, f) in m.funcs.iter_mut().enumerate() {
        let mut repl = HashMap::new();
        let body = std::mem::take(&mut f.body);
        f.body = inline_block(body, fi, f, &snap, &inlineable, &mut repl, stats);
        if !repl.is_empty() {
            subst_block_vals(&mut f.body, &repl);
        }
    }
}

fn inline_block(
    blk: IrBlock,
    cur_fi: usize,
    cur_fn: &mut IrFunc,
    snap: &[IrFunc],
    inlineable: &[bool],
    repl: &mut HashMap<ValId, ValId>,
    stats: &mut OptStats,
) -> IrBlock {
    let mut out = Vec::with_capacity(blk.ops.len());
    for op in blk.ops {
        match op {
            IrOp::Call { dst, callee, args }
                if (callee.0 as usize) != cur_fi && inlineable[callee.0 as usize] =>
            {
                let cf = &snap[callee.0 as usize];
                let vo = cur_fn.vals.len() as u32;
                let so = cur_fn.slots.len() as u32;
                cur_fn.vals.extend_from_slice(&cf.vals);
                cur_fn.slots.extend_from_slice(&cf.slots);
                // Bind arguments into callee's parameter slots
                for (pi, &arg) in args.iter().enumerate() {
                    let a = resolve_repl(arg, repl);
                    out.push(IrOp::SlotSet(SlotId(so + pi as u32), a));
                }
                let empty = HashMap::new();
                let inlined = remap_block(&cf.body, vo, so, &empty);
                out.extend(inlined.ops);
                if let (Some(d), Some(res)) = (dst, inlined.result) {
                    repl.insert(d, res);
                }
                stats.inlined_calls += 1;
            }
            IrOp::If { dst, cond, then_blk, else_blk } => {
                let tb = inline_block(then_blk, cur_fi, cur_fn, snap, inlineable, repl, stats);
                let eb = inline_block(else_blk, cur_fi, cur_fn, snap, inlineable, repl, stats);
                out.push(IrOp::If { dst, cond, then_blk: tb, else_blk: eb });
            }
            IrOp::While { cond_blk, cond_val, body, unroll } => {
                let cb = inline_block(cond_blk, cur_fi, cur_fn, snap, inlineable, repl, stats);
                let nb = inline_block(body, cur_fi, cur_fn, snap, inlineable, repl, stats);
                out.push(IrOp::While { cond_blk: cb, cond_val, body: nb, unroll });
            }
            IrOp::For { iv, start, end, step, parallel, unroll, body } => {
                let nb = inline_block(body, cur_fi, cur_fn, snap, inlineable, repl, stats);
                out.push(IrOp::For { iv, start, end, step, parallel, unroll, body: nb });
            }
            other => out.push(other),
        }
    }
    IrBlock { ops: out, result: blk.result }
}

fn resolve_repl(mut v: ValId, repl: &HashMap<ValId, ValId>) -> ValId {
    while let Some(&n) = repl.get(&v) {
        if n == v {
            break;
        }
        v = n;
    }
    v
}

fn subst_block_vals(blk: &mut IrBlock, repl: &HashMap<ValId, ValId>) {
    for op in &mut blk.ops {
        op.visit_uses_mut(|v| *v = resolve_repl(*v, repl));
        op.visit_subblocks_mut(|sb| subst_block_vals(sb, repl));
    }
    if let Some(res) = &mut blk.result {
        *res = resolve_repl(*res, repl);
    }
}

// ============================================================================
// Pass 2: `@unroll(N)` for Counted `For` Loops
// ============================================================================

fn block_has_break(b: &IrBlock) -> bool {
    b.ops.iter().any(|op| match op {
        IrOp::Break => true,
        IrOp::If { then_blk, else_blk, .. } => block_has_break(then_blk) || block_has_break(else_blk),
        _ => false,
    })
}

fn unroll_for_in_func(f: &mut IrFunc, stats: &mut OptStats) {
    let body = std::mem::take(&mut f.body);
    f.body = unroll_block(body, f, stats);
}

fn clone_block_fresh_vals_with_iv(
    blk: &IrBlock,
    f: &mut IrFunc,
    iv: SlotId,
    iv_repl: ValId,
) -> IrBlock {
    let mut vmap: HashMap<ValId, ValId> = HashMap::new();
    fn rec(
        blk: &IrBlock,
        f: &mut IrFunc,
        iv: SlotId,
        iv_repl: ValId,
        vmap: &mut HashMap<ValId, ValId>,
    ) -> IrBlock {
        let mut ops = Vec::with_capacity(blk.ops.len());
        for op in &blk.ops {
            if let IrOp::SlotGet(d, s) = op {
                if *s == iv {
                    vmap.insert(*d, iv_repl);
                    continue;
                }
            }
            let mut c = op.clone();
            c.visit_uses_mut(|u| {
                if let Some(&nu) = vmap.get(u) {
                    *u = nu;
                }
            });
            if let Some(d) = c.def_val_mut() {
                let old = *d;
                let nv = f.fresh_val(f.val_ty(old));
                vmap.insert(old, nv);
                *d = nv;
            }
            match &mut c {
                IrOp::If { then_blk, else_blk, .. } => {
                    *then_blk = rec(then_blk, f, iv, iv_repl, vmap);
                    *else_blk = rec(else_blk, f, iv, iv_repl, vmap);
                }
                IrOp::While { cond_blk, cond_val, body, .. } => {
                    *cond_blk = rec(cond_blk, f, iv, iv_repl, vmap);
                    if let Some(&nu) = vmap.get(cond_val) {
                        *cond_val = nu;
                    }
                    *body = rec(body, f, iv, iv_repl, vmap);
                }
                IrOp::For { body, .. } => {
                    *body = rec(body, f, iv, iv_repl, vmap);
                }
                _ => {}
            }
            ops.push(c);
        }
        let result = blk.result.map(|r| vmap.get(&r).copied().unwrap_or(r));
        IrBlock { ops, result }
    }
    rec(blk, f, iv, iv_repl, &mut vmap)
}

fn unroll_block(blk: IrBlock, f: &mut IrFunc, stats: &mut OptStats) -> IrBlock {
    let mut out = Vec::with_capacity(blk.ops.len());
    for op in blk.ops {
        match op {
            IrOp::For { iv, start, end, step, parallel, unroll: Some(k), body }
                if k >= 2
                    && step > 0
                    && step.checked_mul(k as i32).is_some()
                    && (k as i32 - 1).checked_mul(step).is_some()
                    && !block_has_break(&body)
                    && !block_has_return(&body) =>
            {
                let mut mutated = HashSet::new();
                collect_mutated_slots(&body, &mut mutated);
                if mutated.contains(&iv) {
                    let nb = unroll_block(body, f, stats);
                    out.push(IrOp::For { iv, start, end, step, parallel, unroll: None, body: nb });
                    continue;
                }
                let span = (k as i32 - 1) * step;
                let step_k = step * (k as i32);
                let mut unrolled_body = IrBlock::default();
                let empty = HashMap::new();
                for iter in 0..k {
                    if iter == 0 {
                        unrolled_body.ops.extend(body.ops.clone());
                    } else {
                        // Compute `iv + iter * step` in an SSA value WITHOUT mutating `iv`
                        // so the outer `For` step `step * k` advances `iv` by exact `k * step`!
                        let base_iv = f.fresh_val(Ty::I32);
                        let coff = f.fresh_val(Ty::I32);
                        let iv_iter = f.fresh_val(Ty::I32);
                        unrolled_body.ops.push(IrOp::SlotGet(base_iv, iv));
                        unrolled_body.ops.push(IrOp::ConstI32(coff, (iter as i32) * step));
                        unrolled_body.ops.push(IrOp::Binary(iv_iter, IrBinOp::Add, base_iv, coff));
                        let cloned = clone_block_fresh_vals_with_iv(&body, f, iv, iv_iter);
                        unrolled_body.ops.extend(cloned.ops);
                    }
                }
                // Guard against signed underflow of `end - span` when `end < i32::MIN + span`
                let cmin = f.fresh_val(Ty::I32);
                let safe_cond = f.fresh_val(Ty::I32);
                let rem = f.fresh_val(Ty::I32);
                let main_end = f.fresh_val(Ty::I32);
                out.push(IrOp::ConstI32(cmin, i32::MIN + span));
                out.push(IrOp::Binary(safe_cond, IrBinOp::GeS, end, cmin));
                out.push(IrOp::If {
                    dst: None,
                    cond: safe_cond,
                    then_blk: IrBlock {
                        ops: vec![
                            IrOp::ConstI32(rem, span),
                            IrOp::Binary(main_end, IrBinOp::Sub, end, rem),
                            IrOp::For {
                                iv,
                                start,
                                end: main_end,
                                step: step_k,
                                parallel,
                                unroll: None,
                                body: unrolled_body,
                            },
                        ],
                        result: None,
                    },
                    else_blk: IrBlock {
                        ops: vec![IrOp::SlotSet(iv, start)],
                        result: None,
                    },
                });
                // Scalar tail loop for remaining iterations
                let tail_start = f.fresh_val(Ty::I32);
                out.push(IrOp::SlotGet(tail_start, iv));
                let tail_body = clone_block_fresh_vals(&body, f, &empty);
                out.push(IrOp::For {
                    iv,
                    start: tail_start,
                    end,
                    step,
                    parallel: false,
                    unroll: None,
                    body: tail_body,
                });
                stats.const_folds += 1;
            }
            IrOp::If { dst, cond, then_blk, else_blk } => {
                let tb = unroll_block(then_blk, f, stats);
                let eb = unroll_block(else_blk, f, stats);
                out.push(IrOp::If { dst, cond, then_blk: tb, else_blk: eb });
            }
            IrOp::While { cond_blk, cond_val, body, unroll } => {
                let nb = unroll_block(body, f, stats);
                out.push(IrOp::While { cond_blk, cond_val, body: nb, unroll });
            }
            IrOp::For { iv, start, end, step, parallel, unroll, body } => {
                let nb = unroll_block(body, f, stats);
                out.push(IrOp::For { iv, start, end, step, parallel, unroll, body: nb });
            }
            other => out.push(other),
        }
    }
    IrBlock { ops: out, result: blk.result }
}

fn clone_block_fresh_vals(blk: &IrBlock, f: &mut IrFunc, init_map: &HashMap<ValId, ValId>) -> IrBlock {
    let mut map = init_map.clone();
    let mut out = blk.clone();
    fn go(b: &mut IrBlock, f: &mut IrFunc, map: &mut HashMap<ValId, ValId>) {
        for op in &mut b.ops {
            op.visit_uses_mut(|v| {
                if let Some(&nv) = map.get(v) {
                    *v = nv;
                }
            });
            op.visit_subblocks_mut(|sb| go(sb, f, map));
            if let Some(d) = op.def_val_mut() {
                let old = *d;
                let nv = f.fresh_val(f.val_ty(old));
                map.insert(old, nv);
                *d = nv;
            }
        }
        if let Some(res) = &mut b.result {
            if let Some(&nv) = map.get(res) {
                *res = nv;
            }
        }
    }
    go(&mut out, f, &mut map);
    out
}

// ============================================================================
// Pass 3: Constant Folding, Algebraic/SIMD Peepholes, Interval BCE & DCE
// ============================================================================

fn simplify_func(f: &mut IrFunc, stats: &mut OptStats) {
    let intervals = analyze_intervals(f);
    let mut c32: HashMap<ValId, i32> = HashMap::new();
    let mut c64: HashMap<ValId, i64> = HashMap::new();
    let mut vnot_of: HashMap<ValId, ValId> = HashMap::new();
    let mut repl: HashMap<ValId, ValId> = HashMap::new();
    let mut slot_vals: HashMap<SlotId, ValId> = HashMap::new();
    let mut mutated_slots = HashSet::new();
    collect_mutated_slots(&f.body, &mut mutated_slots);

    let body = std::mem::take(&mut f.body);
    f.body = simplify_block(
        body,
        &intervals,
        &mut c32,
        &mut c64,
        &mut vnot_of,
        &mut repl,
        &mut slot_vals,
        stats,
    );
    if !repl.is_empty() {
        subst_block_vals(&mut f.body, &repl);
    }

    // Dead pure-op & dead write-only-slot elimination
    let mut read_slots = HashSet::new();
    collect_read_slots(&f.body, &mut read_slots);
    let mut used = HashSet::new();
    collect_used_vals(&f.body, &mut used);
    dce_block(&mut f.body, &used, &read_slots, stats);
}

fn collect_read_slots(blk: &IrBlock, out: &mut HashSet<SlotId>) {
    for op in &blk.ops {
        if let IrOp::SlotGet(_, s) = op {
            out.insert(*s);
        }
        op.visit_subblocks(|sb| collect_read_slots(sb, out));
    }
}

#[allow(clippy::too_many_arguments)]
fn simplify_block(
    blk: IrBlock,
    intervals: &HashMap<ValId, Interval>,
    c32: &mut HashMap<ValId, i32>,
    c64: &mut HashMap<ValId, i64>,
    vnot_of: &mut HashMap<ValId, ValId>,
    repl: &mut HashMap<ValId, ValId>,
    slot_vals: &mut HashMap<SlotId, ValId>,
    stats: &mut OptStats,
) -> IrBlock {
    let mut out = Vec::with_capacity(blk.ops.len());
    for op in blk.ops {
        match op {
            IrOp::ConstI32(d, c) => {
                c32.insert(d, c);
                out.push(IrOp::ConstI32(d, c));
            }
            IrOp::ConstI64(d, c) => {
                c64.insert(d, c);
                out.push(IrOp::ConstI64(d, c));
            }
            IrOp::SlotGet(d, s) => {
                if let Some(&v) = slot_vals.get(&s) {
                    let rv = resolve_repl(v, repl);
                    if let Some(&k) = c32.get(&rv) {
                        c32.insert(d, k);
                        out.push(IrOp::ConstI32(d, k));
                        stats.const_folds += 1;
                        continue;
                    }
                    repl.insert(d, rv);
                    stats.const_folds += 1;
                    continue;
                }
                // Cache first read of slot so subsequent reads without intervening SlotSet share the same ValId!
                slot_vals.insert(s, d);
                out.push(IrOp::SlotGet(d, s));
            }
            IrOp::SlotSet(s, v) => {
                let rv = resolve_repl(v, repl);
                slot_vals.insert(s, rv);
                out.push(IrOp::SlotSet(s, rv));
            }
            IrOp::Unary(d, u, a) => {
                let ra = resolve_repl(a, repl);
                if u == UnOp::V128Not {
                    if let Some(&inner) = vnot_of.get(&ra) {
                        repl.insert(d, inner);
                        stats.simd_peepholes += 1;
                        continue;
                    }
                    vnot_of.insert(d, ra);
                }
                if let Some(&ca) = c32.get(&ra) {
                    let folded = match u {
                        UnOp::Neg => Some(ca.wrapping_neg()),
                        UnOp::Abs => Some(ca.wrapping_abs()),
                        UnOp::Clz => Some(ca.leading_zeros() as i32),
                        UnOp::Ctz => Some(ca.trailing_zeros() as i32),
                        UnOp::Popcnt => Some(ca.count_ones() as i32),
                        _ => None,
                    };
                    if let Some(res) = folded {
                        c32.insert(d, res);
                        out.push(IrOp::ConstI32(d, res));
                        stats.const_folds += 1;
                        continue;
                    }
                    if u == UnOp::I64ExtendI32S {
                        c64.insert(d, ca as i64);
                        out.push(IrOp::ConstI64(d, ca as i64));
                        stats.const_folds += 1;
                        continue;
                    }
                    if u == UnOp::I64ExtendI32U {
                        c64.insert(d, ca as u32 as i64);
                        out.push(IrOp::ConstI64(d, ca as u32 as i64));
                        stats.const_folds += 1;
                        continue;
                    }
                }
                if u == UnOp::I32WrapI64 {
                    if let Some(&ca) = c64.get(&ra) {
                        c32.insert(d, ca as i32);
                        out.push(IrOp::ConstI32(d, ca as i32));
                        stats.const_folds += 1;
                        continue;
                    }
                }
                out.push(IrOp::Unary(d, u, ra));
            }
            IrOp::Binary(d, b, a, x) => {
                let ra = resolve_repl(a, repl);
                let rx = resolve_repl(x, repl);

                // SIMD peepholes: v128_and(a, v128_not(b)) -> v128_andnot(a, b)
                if b == IrBinOp::V128And {
                    if let Some(&nb) = vnot_of.get(&rx) {
                        out.push(IrOp::Binary(d, IrBinOp::V128AndNot, ra, nb));
                        stats.simd_peepholes += 1;
                        continue;
                    }
                    if let Some(&na) = vnot_of.get(&ra) {
                        out.push(IrOp::Binary(d, IrBinOp::V128AndNot, rx, na));
                        stats.simd_peepholes += 1;
                        continue;
                    }
                    if ra == rx {
                        repl.insert(d, ra);
                        stats.simd_peepholes += 1;
                        continue;
                    }
                }
                if b == IrBinOp::V128Or && ra == rx {
                    repl.insert(d, ra);
                    stats.simd_peepholes += 1;
                    continue;
                }
                if b == IrBinOp::V128Xor && ra == rx {
                    out.push(IrOp::ConstV128(d, 0));
                    stats.simd_peepholes += 1;
                    continue;
                }

                // Static interval bounds-check folding!
                // If `ge_u(idx, len)` has `idx in [0, len-1]` -> constant 0 (eliminates Trap!)
                if b == IrBinOp::GeU {
                    if let (Some(&iv_a), Some(&clen)) = (intervals.get(&ra), c32.get(&rx)) {
                        if clen > 0 && iv_a.lo >= 0 && iv_a.hi < clen as i64 {
                            c32.insert(d, 0);
                            out.push(IrOp::ConstI32(d, 0));
                            stats.bounds_checks_eliminated += 1;
                            continue;
                        }
                    }
                }

                // Exact i32 constant folding
                if let (Some(&ca), Some(&cb)) = (c32.get(&ra), c32.get(&rx)) {
                    let folded = match b {
                        IrBinOp::Add => Some(ca.wrapping_add(cb)),
                        IrBinOp::Sub => Some(ca.wrapping_sub(cb)),
                        IrBinOp::Mul => Some(ca.wrapping_mul(cb)),
                        IrBinOp::And => Some(ca & cb),
                        IrBinOp::Or => Some(ca | cb),
                        IrBinOp::Xor => Some(ca ^ cb),
                        IrBinOp::Shl => Some(ca.wrapping_shl(cb as u32)),
                        IrBinOp::ShrS => Some(ca.wrapping_shr(cb as u32)),
                        IrBinOp::ShrU => Some(((ca as u32).wrapping_shr(cb as u32)) as i32),
                        IrBinOp::Rotl => Some(ca.rotate_left(cb as u32)),
                        IrBinOp::Rotr => Some(ca.rotate_right(cb as u32)),
                        IrBinOp::Eq => Some((ca == cb) as i32),
                        IrBinOp::Ne => Some((ca != cb) as i32),
                        IrBinOp::LtS => Some((ca < cb) as i32),
                        IrBinOp::LeS => Some((ca <= cb) as i32),
                        IrBinOp::GtS => Some((ca > cb) as i32),
                        IrBinOp::GeS => Some((ca >= cb) as i32),
                        IrBinOp::LtU => Some(((ca as u32) < (cb as u32)) as i32),
                        IrBinOp::LeU => Some(((ca as u32) <= (cb as u32)) as i32),
                        IrBinOp::GtU => Some(((ca as u32) > (cb as u32)) as i32),
                        IrBinOp::GeU => Some(((ca as u32) >= (cb as u32)) as i32),
                        IrBinOp::MinS => Some(ca.min(cb)),
                        IrBinOp::MaxS => Some(ca.max(cb)),
                        IrBinOp::SatAdd => Some(ca.saturating_add(cb)),
                        IrBinOp::SatSub => Some(ca.saturating_sub(cb)),
                        _ => None,
                    };
                    if let Some(res) = folded {
                        c32.insert(d, res);
                        out.push(IrOp::ConstI32(d, res));
                        stats.const_folds += 1;
                        continue;
                    }
                }

                // Algebraic identities
                if let Some(&cb) = c32.get(&rx) {
                    match (b, cb) {
                        (
                            IrBinOp::Add | IrBinOp::Sub | IrBinOp::Or | IrBinOp::Xor | IrBinOp::Shl
                            | IrBinOp::ShrS | IrBinOp::ShrU,
                            0,
                        )
                        | (IrBinOp::Mul, 1) => {
                            repl.insert(d, ra);
                            stats.const_folds += 1;
                            continue;
                        }
                        (IrBinOp::Mul | IrBinOp::And, 0) => {
                            c32.insert(d, 0);
                            out.push(IrOp::ConstI32(d, 0));
                            stats.const_folds += 1;
                            continue;
                        }
                        _ => {}
                    }
                }
                if ra == rx && matches!(b, IrBinOp::Sub | IrBinOp::Xor) {
                    c32.insert(d, 0);
                    out.push(IrOp::ConstI32(d, 0));
                    stats.const_folds += 1;
                    continue;
                }
                out.push(IrOp::Binary(d, b, ra, rx));
            }
            IrOp::QMul { dst, a, b, frac_bits } => {
                let (ra, rb) = (resolve_repl(a, repl), resolve_repl(b, repl));
                if let (Some(&ca), Some(&cb)) = (c32.get(&ra), c32.get(&rb)) {
                    let res = ((ca as i64).wrapping_mul(cb as i64) >> frac_bits) as i32;
                    c32.insert(dst, res);
                    out.push(IrOp::ConstI32(dst, res));
                    stats.const_folds += 1;
                    continue;
                }
                out.push(IrOp::QMul { dst, a: ra, b: rb, frac_bits });
            }
            IrOp::Select { dst, cond, t_val, f_val } => {
                let (rc, rt, rf) = (resolve_repl(cond, repl), resolve_repl(t_val, repl), resolve_repl(f_val, repl));
                if let Some(&cc) = c32.get(&rc) {
                    repl.insert(dst, if cc != 0 { rt } else { rf });
                    stats.const_folds += 1;
                    continue;
                }
                out.push(IrOp::Select { dst, cond: rc, t_val: rt, f_val: rf });
            }
            IrOp::If { dst, cond, then_blk, else_blk } => {
                let rc = resolve_repl(cond, repl);
                if let Some(&cc) = c32.get(&rc) {
                    let chosen = if cc != 0 { then_blk } else { else_blk };
                    let sb = simplify_block(chosen, intervals, c32, c64, vnot_of, repl, slot_vals, stats);
                    out.extend(sb.ops);
                    if let (Some(d), Some(r)) = (dst, sb.result) {
                        repl.insert(d, r);
                    }
                    stats.dead_branches += 1;
                    continue;
                }
                let mut st = slot_vals.clone();
                let mut se = slot_vals.clone();
                let tb = simplify_block(then_blk, intervals, c32, c64, vnot_of, repl, &mut st, stats);
                let eb = simplify_block(else_blk, intervals, c32, c64, vnot_of, repl, &mut se, stats);
                // Keep only slots unchanged identically in both branches
                slot_vals.retain(|k, v| st.get(k) == Some(v) && se.get(k) == Some(v));
                out.push(IrOp::If { dst, cond: rc, then_blk: tb, else_blk: eb });
            }
            IrOp::While { cond_blk, cond_val, body, unroll } => {
                let mut mutated = HashSet::new();
                collect_mutated_slots(&cond_blk, &mut mutated);
                collect_mutated_slots(&body, &mut mutated);
                for s in &mutated {
                    slot_vals.remove(s);
                }
                let mut cb_slots = slot_vals.clone();
                let cb = simplify_block(cond_blk, intervals, c32, c64, vnot_of, repl, &mut cb_slots, stats);
                let cv = resolve_repl(cond_val, repl);
                let mut b_slots = slot_vals.clone();
                let nb = simplify_block(body, intervals, c32, c64, vnot_of, repl, &mut b_slots, stats);
                out.push(IrOp::While { cond_blk: cb, cond_val: cv, body: nb, unroll });
            }
            IrOp::For { iv, start, end, step, parallel, unroll, body } => {
                let mut mutated = HashSet::new();
                mutated.insert(iv);
                collect_mutated_slots(&body, &mut mutated);
                for s in &mutated {
                    slot_vals.remove(s);
                }
                let mut b_slots = slot_vals.clone();
                let nb = simplify_block(body, intervals, c32, c64, vnot_of, repl, &mut b_slots, stats);
                out.push(IrOp::For {
                    iv,
                    start: resolve_repl(start, repl),
                    end: resolve_repl(end, repl),
                    step,
                    parallel,
                    unroll,
                    body: nb,
                });
            }
            other => out.push(other),
        }
    }
    IrBlock { ops: out, result: blk.result.map(|v| resolve_repl(v, repl)) }
}

fn collect_used_vals(blk: &IrBlock, used: &mut HashSet<ValId>) {
    for op in &blk.ops {
        op.visit_uses(|v| { used.insert(v); });
        op.visit_subblocks(|sb| collect_used_vals(sb, used));
    }
    if let Some(r) = blk.result {
        used.insert(r);
    }
}

fn dce_block(blk: &mut IrBlock, used: &HashSet<ValId>, read_slots: &HashSet<SlotId>, stats: &mut OptStats) {
    for op in &mut blk.ops {
        op.visit_subblocks_mut(|sb| dce_block(sb, used, read_slots, stats));
    }
    let before = blk.ops.len();
    blk.ops.retain(|op| match op {
        IrOp::SlotSet(s, _) => read_slots.contains(s),
        _ => !op.is_pure_no_mem() || op.def_val().map_or(true, |d| used.contains(&d)),
    });
    stats.dead_lets += before - blk.ops.len();
}

// ============================================================================
// Pass 4: LICM (Hoist Invariant Pure Ops / V128 Consts / Splats Out of Loops)
// ============================================================================

fn licm_func(f: &mut IrFunc, stats: &mut OptStats) {
    let mut outer_vals = HashSet::new();
    let body = std::mem::take(&mut f.body);
    f.body = licm_block(body, &mut outer_vals, stats);
}

fn is_pure_hoistable(op: &IrOp, invariant_vals: &HashSet<ValId>, mutated_slots: &HashSet<SlotId>) -> bool {
    if !op.is_pure_no_mem() {
        return false;
    }
    if let IrOp::SlotGet(_, s) = op {
        return !mutated_slots.contains(s);
    }
    let mut ok = true;
    op.visit_uses(|v| ok &= invariant_vals.contains(&v));
    ok
}

fn licm_block(blk: IrBlock, outer_vals: &mut HashSet<ValId>, stats: &mut OptStats) -> IrBlock {
    let mut out = Vec::with_capacity(blk.ops.len());
    for op in blk.ops {
        match op {
            IrOp::While { cond_blk, cond_val, body, unroll } => {
                let mut mutated = HashSet::new();
                collect_mutated_slots(&cond_blk, &mut mutated);
                collect_mutated_slots(&body, &mut mutated);
                let mut inv = outer_vals.clone();
                let mut kept = Vec::with_capacity(body.ops.len());
                for bop in body.ops {
                    if is_pure_hoistable(&bop, &inv, &mutated) {
                        if let Some(d) = bop.def_val() {
                            inv.insert(d);
                            outer_vals.insert(d);
                        }
                        out.push(bop);
                        stats.licm_hoists += 1;
                    } else {
                        kept.push(bop);
                    }
                }
                let mut inner_vals = inv;
                let nb = licm_block(IrBlock { ops: kept, result: body.result }, &mut inner_vals, stats);
                out.push(IrOp::While { cond_blk, cond_val, body: nb, unroll });
            }
            IrOp::For { iv, start, end, step, parallel, unroll, body } => {
                let mut mutated = HashSet::new();
                mutated.insert(iv);
                collect_mutated_slots(&body, &mut mutated);
                let mut inv = outer_vals.clone();
                let mut kept = Vec::with_capacity(body.ops.len());
                for bop in body.ops {
                    if is_pure_hoistable(&bop, &inv, &mutated) {
                        if let Some(d) = bop.def_val() {
                            inv.insert(d);
                            outer_vals.insert(d);
                        }
                        out.push(bop);
                        stats.licm_hoists += 1;
                    } else {
                        kept.push(bop);
                    }
                }
                let mut inner_vals = inv;
                let nb = licm_block(IrBlock { ops: kept, result: body.result }, &mut inner_vals, stats);
                out.push(IrOp::For { iv, start, end, step, parallel, unroll, body: nb });
            }
            IrOp::If { dst, cond, then_blk, else_blk } => {
                let mut vt = outer_vals.clone();
                let mut ve = outer_vals.clone();
                let tb = licm_block(then_blk, &mut vt, stats);
                let eb = licm_block(else_blk, &mut ve, stats);
                if let Some(d) = dst {
                    outer_vals.insert(d);
                }
                out.push(IrOp::If { dst, cond, then_blk: tb, else_blk: eb });
            }
            other => {
                if let Some(d) = other.def_val() {
                    outer_vals.insert(d);
                }
                out.push(other);
            }
        }
    }
    IrBlock { ops: out, result: blk.result }
}

// ============================================================================
// Pass 5: `BufId`-Aware Store-to-Load Forwarding & Dead Store Elimination
// ============================================================================

fn mem_opt_func(f: &mut IrFunc, buffers: &[IrBufMeta], stats: &mut OptStats) {
    let mut c32 = HashMap::new();
    let mut repl = HashMap::new();
    let body = std::mem::take(&mut f.body);
    f.body = mem_opt_block(body, buffers, &mut c32, &mut repl, stats);
    if !repl.is_empty() {
        subst_block_vals(&mut f.body, &repl);
    }
}

fn mem_opt_block(
    blk: IrBlock,
    buffers: &[IrBufMeta],
    c32: &mut HashMap<ValId, i32>,
    repl: &mut HashMap<ValId, ValId>,
    stats: &mut OptStats,
) -> IrBlock {
    // Map (BufId, byte_offset, MemKind) -> (ValId, optional index of last Store in `out`)
    let mut known: HashMap<(BufId, u32, MemKind), (ValId, Option<usize>)> = HashMap::new();
    let mut out: Vec<Option<IrOp>> = Vec::with_capacity(blk.ops.len());

    for op in blk.ops {
        match op {
            IrOp::ConstI32(d, c) => {
                c32.insert(d, c);
                out.push(Some(IrOp::ConstI32(d, c)));
            }
            IrOp::Load { dst, buf: Some(bid), kind, addr, offset } => {
                if let Some(&base_a) = c32.get(&addr) {
                    if base_a >= 0 {
                        let ea = (base_a as u32).wrapping_add(offset);
                        if let Some(&(val, _)) = known.get(&(bid, ea, kind)) {
                            repl.insert(dst, val);
                            stats.load_forwards += 1;
                            continue;
                        }
                        known.insert((bid, ea, kind), (dst, None));
                    }
                }
                out.push(Some(IrOp::Load { dst, buf: Some(bid), kind, addr, offset }));
            }
            IrOp::Store { buf: Some(bid), kind, addr, offset, val } => {
                if let Some(&base_a) = c32.get(&addr) {
                    if base_a >= 0 {
                        let ea = (base_a as u32).wrapping_add(offset);
                        let sz = match kind {
                            MemKind::U8 => 1u32,
                            MemKind::U16 => 2,
                            MemKind::I32 => 4,
                            MemKind::I64 => 8,
                            MemKind::V128 => 16,
                            _ => 16,
                        };
                        let prev_store = known.get(&(bid, ea, kind)).and_then(|&(_, si)| si);
                        if let Some(si) = prev_store {
                            out[si] = None;
                            stats.dead_stores += 1;
                        }
                        // Invalidate only entries whose byte intervals overlap `[ea, ea+sz)`
                        known.retain(|&(_, kea, kkind), _| {
                            let ksz = match kkind {
                                MemKind::U8 => 1u32,
                                MemKind::U16 => 2,
                                MemKind::I32 => 4,
                                MemKind::I64 => 8,
                                MemKind::V128 => 16,
                                _ => 16,
                            };
                            ea.saturating_add(sz) <= kea || kea.saturating_add(ksz) <= ea
                        });
                        let idx = out.len();
                        // Only forward raw `val` when `Store` does not truncate bits (I32/I64/V128);
                        // for U8/U16 stores, a subsequent `load8u`/`load16u` must observe the masked value!
                        if !matches!(kind, MemKind::U8 | MemKind::U16) {
                            known.insert((bid, ea, kind), (val, Some(idx)));
                        }
                        out.push(Some(IrOp::Store { buf: Some(bid), kind, addr, offset, val }));
                        continue;
                    }
                }
                // Dynamic-offset store may alias any linear memory address in unchecked mode
                known.clear();
                out.push(Some(IrOp::Store { buf: Some(bid), kind, addr, offset, val }));
            }
            IrOp::Store { buf: None, kind, addr, offset, val } => {
                // Unknown buffer store: invalidate all cached memory entries
                known.clear();
                out.push(Some(IrOp::Store { buf: None, kind, addr, offset, val }));
            }
            IrOp::Call { .. }
            | IrOp::Return(_)
            | IrOp::Break
            | IrOp::Trap
            | IrOp::Fwht8 { checked: true, .. } => {
                known.clear();
                out.push(Some(op));
            }
            IrOp::If { dst, cond, then_blk, else_blk } => {
                known.clear();
                let tb = mem_opt_block(then_blk, buffers, c32, repl, stats);
                let eb = mem_opt_block(else_blk, buffers, c32, repl, stats);
                out.push(Some(IrOp::If { dst, cond, then_blk: tb, else_blk: eb }));
            }
            IrOp::While { cond_blk, cond_val, body, unroll } => {
                known.clear();
                let nb = mem_opt_block(body, buffers, c32, repl, stats);
                out.push(Some(IrOp::While { cond_blk, cond_val, body: nb, unroll }));
            }
            IrOp::For { iv, start, end, step, parallel, unroll, body } => {
                known.clear();
                let nb = mem_opt_block(body, buffers, c32, repl, stats);
                out.push(Some(IrOp::For { iv, start, end, step, parallel, unroll, body: nb }));
            }
            other => out.push(Some(other)),
        }
    }
    IrBlock {
        ops: out.into_iter().flatten().collect(),
        result: blk.result,
    }
}

// ============================================================================
// Pass 6: `par_for` SPMD-on-SIMD128 Auto-Vectorizer (4-wide `i32x4` + Scalar Tail!)
// ============================================================================

fn collect_read_slots_slice(ops: &[IrOp], out: &mut HashSet<SlotId>) {
    for op in ops {
        if let IrOp::SlotGet(_, s) = op {
            out.insert(*s);
        }
        op.visit_subblocks(|sb| collect_read_slots_slice(&sb.ops, out));
    }
}

fn block_writes_any_slot(blk: &IrBlock, forbidden: &HashSet<SlotId>) -> bool {
    for op in &blk.ops {
        if let IrOp::SlotSet(s, _) = op {
            if forbidden.contains(s) {
                return true;
            }
        }
        let mut hit = false;
        op.visit_subblocks(|sb| hit |= block_writes_any_slot(sb, forbidden));
        if hit {
            return true;
        }
    }
    false
}

fn vectorize_par_for_func(f: &mut IrFunc, enable_narrow_i16: bool, stats: &mut OptStats) {
    let abs = if enable_narrow_i16 {
        analyze_tnum_intervals(f)
    } else {
        HashMap::new()
    };
    let mut outer_c32 = HashMap::new();
    fn collect_c32(blk: &IrBlock, out: &mut HashMap<ValId, i32>) {
        for op in &blk.ops {
            if let IrOp::ConstI32(d, c) = op {
                out.insert(*d, *c);
            }
            op.visit_subblocks(|sb| collect_c32(sb, out));
        }
    }
    collect_c32(&f.body, &mut outer_c32);
    let body = std::mem::take(&mut f.body);
    let empty_live = HashSet::new();
    f.body = vectorize_block(body, f, &outer_c32, &abs, &empty_live, enable_narrow_i16, stats);
}

fn vectorize_block(
    blk: IrBlock,
    f: &mut IrFunc,
    outer_c32: &HashMap<ValId, i32>,
    abs: &HashMap<ValId, AbsVal>,
    live_out_slots: &HashSet<SlotId>,
    enable_narrow_i16: bool,
    stats: &mut OptStats,
) -> IrBlock {
    let mut out = Vec::with_capacity(blk.ops.len());
    let total_ops = blk.ops.len();
    let mut ops_iter = blk.ops.into_iter().enumerate().peekable();
    // Precompute suffix read slots for each position so we never drop live-out `SlotSet` writes!
    let mut suffix_reads: Vec<HashSet<SlotId>> = vec![live_out_slots.clone(); total_ops + 1];
    let ops_vec: Vec<IrOp> = ops_iter.by_ref().map(|(_, o)| o).collect();
    for idx in (0..total_ops).rev() {
        let mut s = suffix_reads[idx + 1].clone();
        collect_read_slots_slice(&ops_vec[idx..idx + 1], &mut s);
        suffix_reads[idx] = s;
    }

    for (idx, op) in ops_vec.into_iter().enumerate() {
        let live_after = &suffix_reads[idx + 1];
        match op {
            IrOp::For { iv, start, end, step: 1, parallel: true, unroll: None, body } => {
                let mut forbidden_writes = live_after.clone();
                forbidden_writes.insert(iv);
                if !block_writes_any_slot(&body, &forbidden_writes) {
                    if enable_narrow_i16 {
                        if let Some((vec_loop, tail_loop)) =
                            try_vectorize_par_for_i16x8(iv, start, end, &body, f, outer_c32, abs)
                        {
                            let cmin = f.fresh_val(Ty::I32);
                            let safe = f.fresh_val(Ty::I32);
                            let c7 = f.fresh_val(Ty::I32);
                            let vec_end = f.fresh_val(Ty::I32);
                            out.push(IrOp::ConstI32(cmin, i32::MIN + 7));
                            out.push(IrOp::Binary(safe, IrBinOp::GeS, end, cmin));
                            out.push(IrOp::If {
                                dst: None,
                                cond: safe,
                                then_blk: IrBlock {
                                    ops: vec![
                                        IrOp::ConstI32(c7, 7),
                                        IrOp::Binary(vec_end, IrBinOp::Sub, end, c7),
                                        IrOp::For {
                                            iv,
                                            start,
                                            end: vec_end,
                                            step: 8,
                                            parallel: false,
                                            unroll: None,
                                            body: vec_loop,
                                        },
                                    ],
                                    result: None,
                                },
                                else_blk: IrBlock {
                                    ops: vec![IrOp::SlotSet(iv, start)],
                                    result: None,
                                },
                            });
                            let tail_start = f.fresh_val(Ty::I32);
                            out.push(IrOp::SlotGet(tail_start, iv));
                            out.push(IrOp::For {
                                iv,
                                start: tail_start,
                                end,
                                step: 1,
                                parallel: false,
                                unroll: None,
                                body: tail_loop,
                            });
                            stats.par_for_vectorized += 1;
                            stats.par_for_narrowed_i16x8 += 1;
                            continue;
                        }
                    }
                    if let Some((vec_loop, tail_loop)) = try_vectorize_par_for(iv, start, end, &body, f, outer_c32) {
                        let cmin = f.fresh_val(Ty::I32);
                        let safe = f.fresh_val(Ty::I32);
                        let c3 = f.fresh_val(Ty::I32);
                        let vec_end = f.fresh_val(Ty::I32);
                        out.push(IrOp::ConstI32(cmin, i32::MIN + 3));
                        out.push(IrOp::Binary(safe, IrBinOp::GeS, end, cmin));
                        out.push(IrOp::If {
                            dst: None,
                            cond: safe,
                            then_blk: IrBlock {
                                ops: vec![
                                    IrOp::ConstI32(c3, 3),
                                    IrOp::Binary(vec_end, IrBinOp::Sub, end, c3),
                                    IrOp::For {
                                        iv,
                                        start,
                                        end: vec_end,
                                        step: 4,
                                        parallel: false,
                                        unroll: None,
                                        body: vec_loop,
                                    },
                                ],
                                result: None,
                            },
                            else_blk: IrBlock {
                                ops: vec![IrOp::SlotSet(iv, start)],
                                result: None,
                            },
                        });
                        let tail_start = f.fresh_val(Ty::I32);
                        out.push(IrOp::SlotGet(tail_start, iv));
                        out.push(IrOp::For {
                            iv,
                            start: tail_start,
                            end,
                            step: 1,
                            parallel: false,
                            unroll: None,
                            body: tail_loop,
                        });
                        stats.par_for_vectorized += 1;
                        continue;
                    }
                }
                let nb = vectorize_block(body, f, outer_c32, abs, live_after, enable_narrow_i16, stats);
                out.push(IrOp::For { iv, start, end, step: 1, parallel: true, unroll: None, body: nb });
            }
            IrOp::If { dst, cond, then_blk, else_blk } => {
                let tb = vectorize_block(then_blk, f, outer_c32, abs, live_after, enable_narrow_i16, stats);
                let eb = vectorize_block(else_blk, f, outer_c32, abs, live_after, enable_narrow_i16, stats);
                out.push(IrOp::If { dst, cond, then_blk: tb, else_blk: eb });
            }
            IrOp::While { cond_blk, cond_val, body, unroll } => {
                let mut loop_live = live_after.clone();
                collect_read_slots_slice(&cond_blk.ops, &mut loop_live);
                collect_read_slots_slice(&body.ops, &mut loop_live);
                let nb = vectorize_block(body, f, outer_c32, abs, &loop_live, enable_narrow_i16, stats);
                out.push(IrOp::While { cond_blk, cond_val, body: nb, unroll });
            }
            IrOp::For { iv, start, end, step, parallel, unroll, body } => {
                let mut loop_live = live_after.clone();
                collect_read_slots_slice(&body.ops, &mut loop_live);
                let nb = vectorize_block(body, f, outer_c32, abs, &loop_live, enable_narrow_i16, stats);
                out.push(IrOp::For { iv, start, end, step, parallel, unroll, body: nb });
            }
            other => out.push(other),
        }
    }
    IrBlock { ops: out, result: blk.result }
}

/// Sound 8-wide `i16x8` SIMD narrowing for `par_for iv in start..end`:
///   - On `U16` buffers (`base + (iv << 1)`): loads/stores 8 lanes directly via `v128.load`/`v128.store`.
///   - On `I32` buffers (`base + (iv << 2)`): loads 2×`i32x4` (`addr`, `addr+16`), narrows via
///     `i16x8.narrow_i32x4_s` ONLY when every loaded value is immediately clamped into `[-32768, 32767]`
///     AND every intermediate/stored value is proven inside `[-32768, 32767]` by `analyze_tnum_intervals`,
///     then sign-extends back to 2×`i32x4` on store (`0 LSB` bit-exact!).
fn try_vectorize_par_for_i16x8(
    iv: SlotId,
    _start: ValId,
    _end: ValId,
    body: &IrBlock,
    f: &mut IrFunc,
    outer_c32: &HashMap<ValId, i32>,
    abs: &HashMap<ValId, AbsVal>,
) -> Option<(IrBlock, IrBlock)> {
    if body.ops.is_empty() {
        return None;
    }
    let mut read_before_write = HashSet::new();
    let mut written_in_body = HashSet::new();
    for op in &body.ops {
        match op {
            IrOp::SlotGet(_, s) if !written_in_body.contains(s) => { read_before_write.insert(*s); }
            IrOp::SlotSet(s, _) => { written_in_body.insert(*s); }
            _ => {}
        }
    }
    if written_in_body.iter().any(|s| read_before_write.contains(s)) {
        return None;
    }

    // Track whether each I32 load is strictly clamped into [-32768, 32767] before any other use
    let mut i32_loads: HashSet<ValId> = HashSet::new();
    let mut load_use_counts: HashMap<ValId, usize> = HashMap::new();
    let mut clamped_loads: HashSet<ValId> = HashSet::new();
    for op in &body.ops {
        if let IrOp::Load { dst, kind: MemKind::I32, .. } = op {
            i32_loads.insert(*dst);
        }
        op.visit_uses(|u| {
            *load_use_counts.entry(u).or_insert(0) += 1;
        });
        if let IrOp::Clamp { x, lo, hi, .. } = op {
            if i32_loads.contains(x) {
                let lo_ok = abs.get(lo).map_or(false, |a| a.iv.in_range(-32768, 32767));
                let hi_ok = abs.get(hi).map_or(false, |a| a.iv.in_range(-32768, 32767));
                if lo_ok && hi_ok {
                    clamped_loads.insert(*x);
                }
            }
        }
    }
    for l in &i32_loads {
        if !clamped_loads.contains(l) || load_use_counts.get(l).copied().unwrap_or(0) != 1 {
            return None;
        }
    }

    let fits_i16 = |v: ValId| -> bool {
        if let Some(&c) = outer_c32.get(&v) {
            return (-32768..=32767).contains(&c);
        }
        abs.get(&v).map_or(false, |a| a.iv.in_range(-32768, 32767))
    };

    let mut is_iv: HashSet<ValId> = HashSet::new();
    let mut is_iv_x2: HashSet<ValId> = HashSet::new();
    let mut is_iv_x4: HashSet<ValId> = HashSet::new();
    let mut u16_addr: HashMap<ValId, ValId> = HashMap::new();
    let mut i32_addr: HashMap<ValId, ValId> = HashMap::new();
    let mut defined_in_body: HashSet<ValId> = HashSet::new();
    for op in &body.ops {
        if let Some(d) = op.def_val() {
            defined_in_body.insert(d);
        }
    }
    let mut scalar_val: HashMap<ValId, ValId> = HashMap::new();
    let mut const_i32: HashMap<ValId, i32> = outer_c32.clone();
    let mut vec_map: HashMap<ValId, ValId> = HashMap::new();
    let mut slot_vec: HashMap<SlotId, ValId> = HashMap::new();
    let mut saturated_i32_loads: HashSet<ValId> = HashSet::new();
    let mut raw_u16_loads: HashSet<ValId> = HashSet::new();
    let mut vops: Vec<IrOp> = Vec::new();
    let mut has_mem_store = false;

    let get_v16 = |v: ValId,
                   f: &mut IrFunc,
                   vec_map: &mut HashMap<ValId, ValId>,
                   vops: &mut Vec<IrOp>|
     -> Option<ValId> {
        if let Some(&vv) = vec_map.get(&v) {
            return Some(vv);
        }
        // Only splat strictly loop-invariant values defined OUTSIDE `body`
        if !defined_in_body.contains(&v) && f.val_ty(v) == Ty::I32 && fits_i16(v) {
            let sv = f.fresh_val(Ty::V128);
            vops.push(IrOp::Unary(sv, UnOp::I16x8Splat, v));
            vec_map.insert(v, sv);
            return Some(sv);
        }
        None
    };

    for op in &body.ops {
        match op {
            IrOp::ConstI32(d, c) => {
                const_i32.insert(*d, *c);
                let nd = f.fresh_val(Ty::I32);
                vops.push(IrOp::ConstI32(nd, *c));
                scalar_val.insert(*d, nd);
                if (-32768..=32767).contains(c) {
                    let sv = f.fresh_val(Ty::V128);
                    vops.push(IrOp::Unary(sv, UnOp::I16x8Splat, nd));
                    vec_map.insert(*d, sv);
                }
            }
            IrOp::SlotGet(d, s) if *s == iv => {
                let nd = f.fresh_val(Ty::I32);
                vops.push(IrOp::SlotGet(nd, iv));
                is_iv.insert(*d);
                scalar_val.insert(*d, nd);
                if fits_i16(*d) {
                    let sp = f.fresh_val(Ty::V128);
                    let ramp = f.fresh_val(Ty::V128);
                    let v_iv = f.fresh_val(Ty::V128);
                    vops.push(IrOp::Unary(sp, UnOp::I16x8Splat, nd));
                    let mut rb = [0u8; 16];
                    for lane in 0..8i16 {
                        rb[(lane as usize) * 2..(lane as usize) * 2 + 2].copy_from_slice(&lane.to_le_bytes());
                    }
                    vops.push(IrOp::ConstV128(ramp, i128::from_le_bytes(rb)));
                    vops.push(IrOp::Binary(v_iv, IrBinOp::I16x8Add, sp, ramp));
                    vec_map.insert(*d, v_iv);
                }
            }
            IrOp::SlotGet(d, s) if slot_vec.contains_key(s) => {
                vec_map.insert(*d, slot_vec[s]);
            }
            IrOp::SlotSet(s, v) => {
                let vv = get_v16(*v, f, &mut vec_map, &mut vops)?;
                slot_vec.insert(*s, vv);
            }
            IrOp::SlotGet(d, s) => {
                if f.val_ty(*d) != Ty::I32 {
                    return None;
                }
                let nd = f.fresh_val(Ty::I32);
                vops.push(IrOp::SlotGet(nd, *s));
                scalar_val.insert(*d, nd);
                if fits_i16(*d) {
                    let sv = f.fresh_val(Ty::V128);
                    vops.push(IrOp::Unary(sv, UnOp::I16x8Splat, nd));
                    vec_map.insert(*d, sv);
                }
            }
            IrOp::Binary(d, bop, a, b) => {
                // U16 unit-stride address `base + (iv << 1)` or `base + iv * 2`
                if (matches!(bop, IrBinOp::Shl) && is_iv.contains(a) && const_i32.get(b) == Some(&1))
                    || (matches!(bop, IrBinOp::Mul) && is_iv.contains(a) && const_i32.get(b) == Some(&2))
                {
                    let sa = scalar_val[a];
                    let c1 = f.fresh_val(Ty::I32);
                    let scaled = f.fresh_val(Ty::I32);
                    vops.push(IrOp::ConstI32(c1, 1));
                    vops.push(IrOp::Binary(scaled, IrBinOp::Shl, sa, c1));
                    is_iv_x2.insert(*d);
                    scalar_val.insert(*d, scaled);
                    continue;
                }
                if *bop == IrBinOp::Add && (is_iv_x2.contains(a) || is_iv_x2.contains(b)) {
                    let (iv2, base) = if is_iv_x2.contains(a) { (*a, *b) } else { (*b, *a) };
                    // Base must be loop-invariant (or body-local constant/slot_get) and never iv-dependent
                    if is_iv.contains(&base) || is_iv_x2.contains(&base) || is_iv_x4.contains(&base) {
                        return None;
                    }
                    let s_base = if let Some(&sb) = scalar_val.get(&base) {
                        sb
                    } else if !defined_in_body.contains(&base) {
                        base
                    } else {
                        return None;
                    };
                    let s_iv2 = scalar_val[&iv2];
                    let ea = f.fresh_val(Ty::I32);
                    vops.push(IrOp::Binary(ea, IrBinOp::Add, s_base, s_iv2));
                    u16_addr.insert(*d, ea);
                    continue;
                }
                // I32 unit-stride address `base + (iv << 2)` or `base + iv * 4`
                if (matches!(bop, IrBinOp::Shl) && is_iv.contains(a) && const_i32.get(b) == Some(&2))
                    || (matches!(bop, IrBinOp::Mul) && is_iv.contains(a) && const_i32.get(b) == Some(&4))
                {
                    let sa = scalar_val[a];
                    let c2 = f.fresh_val(Ty::I32);
                    let scaled = f.fresh_val(Ty::I32);
                    vops.push(IrOp::ConstI32(c2, 2));
                    vops.push(IrOp::Binary(scaled, IrBinOp::Shl, sa, c2));
                    is_iv_x4.insert(*d);
                    scalar_val.insert(*d, scaled);
                    continue;
                }
                if *bop == IrBinOp::Add && (is_iv_x4.contains(a) || is_iv_x4.contains(b)) {
                    let (iv4, base) = if is_iv_x4.contains(a) { (*a, *b) } else { (*b, *a) };
                    if is_iv.contains(&base) || is_iv_x2.contains(&base) || is_iv_x4.contains(&base) {
                        return None;
                    }
                    let s_base = if let Some(&sb) = scalar_val.get(&base) {
                        sb
                    } else if !defined_in_body.contains(&base) {
                        base
                    } else {
                        return None;
                    };
                    let s_iv4 = scalar_val[&iv4];
                    let ea = f.fresh_val(Ty::I32);
                    vops.push(IrOp::Binary(ea, IrBinOp::Add, s_base, s_iv4));
                    i32_addr.insert(*d, ea);
                    continue;
                }
                // Soundness guard: saturated I32 loads may ONLY be consumed by Clamp; raw U16 loads cannot enter signed ops!
                if saturated_i32_loads.contains(a) || saturated_i32_loads.contains(b) {
                    return None;
                }
                if !fits_i16(*d) {
                    return None;
                }
                match bop {
                    IrBinOp::Shl | IrBinOp::ShrS | IrBinOp::ShrU => {
                        let &c = const_i32.get(b)?;
                        if !(0..16).contains(&c) || raw_u16_loads.contains(a) || !fits_i16(*a) {
                            return None;
                        }
                        let va = get_v16(*a, f, &mut vec_map, &mut vops)?;
                        let cv = f.fresh_val(Ty::I32);
                        vops.push(IrOp::ConstI32(cv, c));
                        let vbop = match bop {
                            IrBinOp::Shl => IrBinOp::I16x8Shl,
                            IrBinOp::ShrS => IrBinOp::I16x8ShrS,
                            IrBinOp::ShrU => IrBinOp::I16x8ShrU,
                            _ => unreachable!(),
                        };
                        let vd = f.fresh_val(Ty::V128);
                        vops.push(IrOp::Binary(vd, vbop, va, cv));
                        vec_map.insert(*d, vd);
                    }
                    IrBinOp::Add | IrBinOp::Sub | IrBinOp::MinS | IrBinOp::MaxS
                    | IrBinOp::And | IrBinOp::Or | IrBinOp::Xor => {
                        if !fits_i16(*a) || !fits_i16(*b) {
                            return None;
                        }
                        if raw_u16_loads.contains(a) || raw_u16_loads.contains(b) {
                            return None;
                        }
                        let va = get_v16(*a, f, &mut vec_map, &mut vops)?;
                        let vb = get_v16(*b, f, &mut vec_map, &mut vops)?;
                        let vbop = match bop {
                            IrBinOp::Add => IrBinOp::I16x8Add,
                            IrBinOp::Sub => IrBinOp::I16x8Sub,
                            IrBinOp::MinS => IrBinOp::I16x8MinS,
                            IrBinOp::MaxS => IrBinOp::I16x8MaxS,
                            IrBinOp::And => IrBinOp::V128And,
                            IrBinOp::Or => IrBinOp::V128Or,
                            IrBinOp::Xor => IrBinOp::V128Xor,
                            _ => unreachable!(),
                        };
                        let vd = f.fresh_val(Ty::V128);
                        vops.push(IrOp::Binary(vd, vbop, va, vb));
                        vec_map.insert(*d, vd);
                    }
                    _ => return None,
                }
            }
            IrOp::Clamp { dst, x, lo, hi } => {
                // Soundness guard: `x` must either fit in signed i16 OR be a saturating-narrowed I32 load
                // (never an unsaturated raw U16 load whose values in [32768, 65535] look negative in i16!).
                if raw_u16_loads.contains(x) || (!fits_i16(*x) && !saturated_i32_loads.contains(x)) {
                    return None;
                }
                if !fits_i16(*lo) || !fits_i16(*hi) || !fits_i16(*dst) {
                    return None;
                }
                let vx = get_v16(*x, f, &mut vec_map, &mut vops)?;
                let vlo = get_v16(*lo, f, &mut vec_map, &mut vops)?;
                let vhi = get_v16(*hi, f, &mut vec_map, &mut vops)?;
                let t = f.fresh_val(Ty::V128);
                let vd = f.fresh_val(Ty::V128);
                vops.push(IrOp::Binary(t, IrBinOp::I16x8MaxS, vx, vlo));
                vops.push(IrOp::Binary(vd, IrBinOp::I16x8MinS, t, vhi));
                vec_map.insert(*dst, vd);
            }
            IrOp::Load { dst, buf, kind: MemKind::U16, addr, offset } => {
                let &ea = u16_addr.get(addr)?;
                let vd = f.fresh_val(Ty::V128);
                vops.push(IrOp::Load { dst: vd, buf: *buf, kind: MemKind::V128, addr: ea, offset: *offset });
                vec_map.insert(*dst, vd);
                raw_u16_loads.insert(*dst);
            }
            IrOp::Load { dst, buf, kind: MemKind::I32, addr, offset } => {
                let &ea = i32_addr.get(addr)?;
                let lo4 = f.fresh_val(Ty::V128);
                let hi4 = f.fresh_val(Ty::V128);
                let nar = f.fresh_val(Ty::V128);
                vops.push(IrOp::Load { dst: lo4, buf: *buf, kind: MemKind::V128, addr: ea, offset: *offset });
                vops.push(IrOp::Load { dst: hi4, buf: *buf, kind: MemKind::V128, addr: ea, offset: offset + 16 });
                vops.push(IrOp::Binary(nar, IrBinOp::I16x8NarrowI32x4S, lo4, hi4));
                vec_map.insert(*dst, nar);
                saturated_i32_loads.insert(*dst);
            }
            IrOp::Store { buf, kind: MemKind::U16, addr, offset, val } => {
                if saturated_i32_loads.contains(val) {
                    return None;
                }
                let &ea = u16_addr.get(addr)?;
                let vv = get_v16(*val, f, &mut vec_map, &mut vops)?;
                vops.push(IrOp::Store { buf: *buf, kind: MemKind::V128, addr: ea, offset: *offset, val: vv });
                has_mem_store = true;
            }
            IrOp::Store { buf, kind: MemKind::I32, addr, offset, val } => {
                if saturated_i32_loads.contains(val) || raw_u16_loads.contains(val) || !fits_i16(*val) {
                    return None;
                }
                let &ea = i32_addr.get(addr)?;
                if !fits_i16(*val) {
                    return None;
                }
                let vv = get_v16(*val, f, &mut vec_map, &mut vops)?;
                let lo4 = f.fresh_val(Ty::V128);
                let hi4 = f.fresh_val(Ty::V128);
                vops.push(IrOp::Unary(lo4, UnOp::I32x4ExtendLoI16x8S, vv));
                vops.push(IrOp::Unary(hi4, UnOp::I32x4ExtendHiI16x8S, vv));
                vops.push(IrOp::Store { buf: *buf, kind: MemKind::V128, addr: ea, offset: *offset, val: lo4 });
                vops.push(IrOp::Store { buf: *buf, kind: MemKind::V128, addr: ea, offset: offset + 16, val: hi4 });
                has_mem_store = true;
            }
            _ => return None,
        }
    }

    if !has_mem_store {
        return None;
    }
    let tail_body = clone_block_fresh_vals(body, f, &HashMap::new());
    Some((IrBlock { ops: vops, result: None }, tail_body))
}

/// Attempts to SPMD-vectorize a `par_for iv in start..end` body into 4-wide `i32x4` SIMD128 ops.
/// Succeeds when every op in `body` is straight-line lane-independent `I32` math + unit-stride
/// `I32` loads/stores indexed by `base + (iv << 2)` (exact layout of `i32` arrays & `soa` fields!).
fn try_vectorize_par_for(
    iv: SlotId,
    _start: ValId,
    _end: ValId,
    body: &IrBlock,
    f: &mut IrFunc,
    outer_c32: &HashMap<ValId, i32>,
) -> Option<(IrBlock, IrBlock)> {
    if body.ops.is_empty() {
        return None;
    }
    let mut slot_vec: HashMap<SlotId, ValId> = HashMap::new();
    let mut read_before_write = HashSet::new();
    let mut written_in_body = HashSet::new();
    for op in &body.ops {
        match op {
            IrOp::SlotGet(_, s) if !written_in_body.contains(s) => { read_before_write.insert(*s); }
            IrOp::SlotSet(s, _) => { written_in_body.insert(*s); }
            _ => {}
        }
    }
    // Reject if any slot is both read-before-write AND mutated (loop-carried dependency!)
    if written_in_body.iter().any(|s| read_before_write.contains(s)) {
        return None;
    }

    // Track which ValIds represent `iv`, `iv << 2`, `base + (iv << 2)`, constants, or vectorized lanes
    let mut is_iv: HashSet<ValId> = HashSet::new();
    let mut is_iv_x4: HashSet<ValId> = HashSet::new();
    let mut unit_addr: HashMap<ValId, ValId> = HashMap::new(); // addr_val -> scalar base_addr (with iv)
    let mut defined_in_body: HashSet<ValId> = HashSet::new();
    for op in &body.ops {
        if let Some(d) = op.def_val() {
            defined_in_body.insert(d);
        }
    }
    let mut const_i32: HashMap<ValId, i32> = outer_c32.clone();
    let mut scalar_in_body: HashSet<ValId> = HashSet::new();
    let mut vec_map: HashMap<ValId, ValId> = HashMap::new(); // scalar ValId -> V128 ValId
    let mut vops: Vec<IrOp> = Vec::new();
    let mut has_mem_store = false;

    // Helper: get or splat a strictly loop-invariant scalar ValId into V128
    let get_v128 = |v: ValId,
                    f: &mut IrFunc,
                    vec_map: &mut HashMap<ValId, ValId>,
                    vops: &mut Vec<IrOp>|
     -> Option<ValId> {
        if let Some(&vv) = vec_map.get(&v) {
            return Some(vv);
        }
        if !defined_in_body.contains(&v) && f.val_ty(v) == Ty::I32 {
            let sv = f.fresh_val(Ty::V128);
            vops.push(IrOp::Unary(sv, UnOp::I32x4Splat, v));
            vec_map.insert(v, sv);
            return Some(sv);
        }
        None
    };

    for op in &body.ops {
        match op {
            IrOp::ConstI32(d, c) => {
                const_i32.insert(*d, *c);
                scalar_in_body.insert(*d);
                let nd = f.fresh_val(Ty::I32);
                vops.push(IrOp::ConstI32(nd, *c));
                // Keep scalar constant available for address math / shifts
                // Map original d -> nd via unit/const lookup? Even simpler: keep a scalar map!
                let sv = f.fresh_val(Ty::V128);
                vops.push(IrOp::Unary(sv, UnOp::I32x4Splat, nd));
                vec_map.insert(*d, sv);
                unit_addr.insert(*d, nd); // store scalar copy for address bases
            }
            IrOp::SlotGet(d, s) if *s == iv => {
                let nd = f.fresh_val(Ty::I32);
                vops.push(IrOp::SlotGet(nd, iv));
                is_iv.insert(*d);
                unit_addr.insert(*d, nd);
                // Vector lane index = [iv, iv+1, iv+2, iv+3]
                let sp = f.fresh_val(Ty::V128);
                let ramp = f.fresh_val(Ty::V128);
                let v_iv = f.fresh_val(Ty::V128);
                vops.push(IrOp::Unary(sp, UnOp::I32x4Splat, nd));
                let mut rb = [0u8; 16];
                for lane in 0..4i32 {
                    rb[(lane as usize) * 4..(lane as usize) * 4 + 4].copy_from_slice(&lane.to_le_bytes());
                }
                vops.push(IrOp::ConstV128(ramp, i128::from_le_bytes(rb)));
                vops.push(IrOp::Binary(v_iv, IrBinOp::I32x4Add, sp, ramp));
                vec_map.insert(*d, v_iv);
            }
            IrOp::SlotGet(d, s) if slot_vec.contains_key(s) => {
                vec_map.insert(*d, slot_vec[s]);
            }
            IrOp::SlotSet(s, v) => {
                let vv = get_v128(*v, f, &mut vec_map, &mut vops)?;
                slot_vec.insert(*s, vv);
            }
            IrOp::SlotGet(d, s) => {
                let nd = f.fresh_val(f.val_ty(*d));
                if f.val_ty(*d) != Ty::I32 {
                    return None;
                }
                vops.push(IrOp::SlotGet(nd, *s));
                unit_addr.insert(*d, nd);
                let sv = f.fresh_val(Ty::V128);
                vops.push(IrOp::Unary(sv, UnOp::I32x4Splat, nd));
                vec_map.insert(*d, sv);
            }
            IrOp::Unary(d, u, a) => {
                let va = get_v128(*a, f, &mut vec_map, &mut vops)?;
                let vu = match u {
                    UnOp::Neg => UnOp::I32x4Neg,
                    UnOp::Abs => UnOp::I32x4Abs,
                    _ => return None,
                };
                let vd = f.fresh_val(Ty::V128);
                vops.push(IrOp::Unary(vd, vu, va));
                vec_map.insert(*d, vd);
            }
            IrOp::Binary(d, bop, a, b) => {
                // Detect address-index pattern: `iv << 2` or `iv * 4`
                if (matches!(bop, IrBinOp::Shl) && is_iv.contains(a) && const_i32.get(b) == Some(&2))
                    || (matches!(bop, IrBinOp::Mul) && is_iv.contains(a) && const_i32.get(b) == Some(&4))
                {
                    let sa = unit_addr[a];
                    let c2 = f.fresh_val(Ty::I32);
                    let scaled = f.fresh_val(Ty::I32);
                    vops.push(IrOp::ConstI32(c2, 2));
                    vops.push(IrOp::Binary(scaled, IrBinOp::Shl, sa, c2));
                    is_iv_x4.insert(*d);
                    unit_addr.insert(*d, scaled);
                    continue;
                } else if *bop == IrBinOp::Add && (is_iv_x4.contains(a) || is_iv_x4.contains(b)) {
                    let (iv4, base) = if is_iv_x4.contains(a) { (*a, *b) } else { (*b, *a) };
                    if is_iv.contains(&base) || is_iv_x4.contains(&base) {
                        return None;
                    }
                    let s_base = if let Some(&sb) = unit_addr.get(&base) {
                        sb
                    } else if !defined_in_body.contains(&base) {
                        base
                    } else {
                        return None;
                    };
                    let s_iv4 = unit_addr[&iv4];
                    let ea = f.fresh_val(Ty::I32);
                    vops.push(IrOp::Binary(ea, IrBinOp::Add, s_base, s_iv4));
                    unit_addr.insert(*d, ea);
                    // Mark `d` as unit-stride address!
                    scalar_in_body.insert(*d);
                    continue;
                }

                // Vector arithmetic ops
                match bop {
                    IrBinOp::Shl | IrBinOp::ShrS | IrBinOp::ShrU => {
                        // Shift count must be strictly loop-invariant!
                        let s_sh = if let Some(&c) = const_i32.get(b) {
                            let cv = f.fresh_val(Ty::I32);
                            vops.push(IrOp::ConstI32(cv, c));
                            cv
                        } else if !defined_in_body.contains(b) {
                            *b
                        } else {
                            return None;
                        };
                        let va = get_v128(*a, f, &mut vec_map, &mut vops)?;
                        let vbop = match bop {
                            IrBinOp::Shl => IrBinOp::I32x4Shl,
                            IrBinOp::ShrS => IrBinOp::I32x4ShrS,
                            IrBinOp::ShrU => IrBinOp::I32x4ShrU,
                            _ => unreachable!(),
                        };
                        let vd = f.fresh_val(Ty::V128);
                        vops.push(IrOp::Binary(vd, vbop, va, s_sh));
                        vec_map.insert(*d, vd);
                    }
                    _ => {
                        let va = get_v128(*a, f, &mut vec_map, &mut vops)?;
                        let vb = get_v128(*b, f, &mut vec_map, &mut vops)?;
                        let is_cmp = matches!(bop, IrBinOp::LtS | IrBinOp::LeS | IrBinOp::GtS);
                        let vbop = match bop {
                            IrBinOp::Add => IrBinOp::I32x4Add,
                            IrBinOp::Sub => IrBinOp::I32x4Sub,
                            IrBinOp::Mul => IrBinOp::I32x4Mul,
                            IrBinOp::And => IrBinOp::V128And,
                            IrBinOp::Or => IrBinOp::V128Or,
                            IrBinOp::Xor => IrBinOp::V128Xor,
                            IrBinOp::MinS => IrBinOp::I32x4MinS,
                            IrBinOp::MaxS => IrBinOp::I32x4MaxS,
                            IrBinOp::LtS => IrBinOp::I32x4LtS,
                            IrBinOp::LeS => IrBinOp::I32x4LeS,
                            IrBinOp::GtS => IrBinOp::I32x4GtS,
                            _ => return None,
                        };
                        let raw = f.fresh_val(Ty::V128);
                        vops.push(IrOp::Binary(raw, vbop, va, vb));
                        if is_cmp {
                            // WASM SIMD lane compares produce `-1` (`0xFFFF_FFFF`) for true,
                            // whereas scalar `i32` compares produce `+1` -> mask `& 1`!
                            let c1 = f.fresh_val(Ty::I32);
                            let one_v = f.fresh_val(Ty::V128);
                            let vd = f.fresh_val(Ty::V128);
                            vops.push(IrOp::ConstI32(c1, 1));
                            vops.push(IrOp::Unary(one_v, UnOp::I32x4Splat, c1));
                            vops.push(IrOp::Binary(vd, IrBinOp::V128And, raw, one_v));
                            vec_map.insert(*d, vd);
                        } else {
                            vec_map.insert(*d, raw);
                        }
                    }
                }
            }
            IrOp::QMul { dst, a, b, frac_bits } => {
                // Exact 4-wide Q-fixed-point multiply via i64x2.extmul_lo/hi + shr_s + pack64!
                let va = get_v128(*a, f, &mut vec_map, &mut vops)?;
                let vb = get_v128(*b, f, &mut vec_map, &mut vops)?;
                let lo = f.fresh_val(Ty::V128);
                let hi = f.fresh_val(Ty::V128);
                let sh = f.fresh_val(Ty::I32);
                let lo_s = f.fresh_val(Ty::V128);
                let hi_s = f.fresh_val(Ty::V128);
                let packed = f.fresh_val(Ty::V128);
                vops.push(IrOp::Binary(lo, IrBinOp::I64x2ExtMulLo, va, vb));
                vops.push(IrOp::Binary(hi, IrBinOp::I64x2ExtMulHi, va, vb));
                vops.push(IrOp::ConstI32(sh, *frac_bits as i32));
                vops.push(IrOp::Binary(lo_s, IrBinOp::I64x2ShrS, lo, sh));
                vops.push(IrOp::Binary(hi_s, IrBinOp::I64x2ShrS, hi, sh));
                vops.push(IrOp::Binary(packed, IrBinOp::I32x4Pack64, lo_s, hi_s));
                vec_map.insert(*dst, packed);
            }
            IrOp::Clamp { dst, x, lo, hi } => {
                let vx = get_v128(*x, f, &mut vec_map, &mut vops)?;
                let vlo = get_v128(*lo, f, &mut vec_map, &mut vops)?;
                let vhi = get_v128(*hi, f, &mut vec_map, &mut vops)?;
                let t = f.fresh_val(Ty::V128);
                let vd = f.fresh_val(Ty::V128);
                vops.push(IrOp::Binary(t, IrBinOp::I32x4MaxS, vx, vlo));
                vops.push(IrOp::Binary(vd, IrBinOp::I32x4MinS, t, vhi));
                vec_map.insert(*dst, vd);
            }
            IrOp::Load { dst, buf, kind: MemKind::I32, addr, offset } => {
                if !scalar_in_body.contains(addr) {
                    return None; // require unit-stride `base + (iv << 2)`
                }
                let ea = unit_addr[addr];
                let vd = f.fresh_val(Ty::V128);
                vops.push(IrOp::Load { dst: vd, buf: *buf, kind: MemKind::V128, addr: ea, offset: *offset });
                vec_map.insert(*dst, vd);
            }
            IrOp::Store { buf, kind: MemKind::I32, addr, offset, val } => {
                if !scalar_in_body.contains(addr) {
                    return None;
                }
                let ea = unit_addr[addr];
                let vv = get_v128(*val, f, &mut vec_map, &mut vops)?;
                vops.push(IrOp::Store { buf: *buf, kind: MemKind::V128, addr: ea, offset: *offset, val: vv });
                has_mem_store = true;
            }
            _ => return None,
        }
    }

    if !has_mem_store {
        return None;
    }
    let tail_body = clone_block_fresh_vals(body, f, &HashMap::new());
    Some((IrBlock { ops: vops, result: None }, tail_body))
}

// ============================================================================
// Pass 3b: Overflow-Guarded Tropical Distributivity & SatAdd -> Add Narrowing
// ============================================================================

/// Applies sound interval-guarded rewrites backed by `analyze_tnum_intervals`:
///   1. `SatAdd(a, b) -> Add(a, b)` and `SatSub(a, b) -> Sub(a, b)` when proven non-overflowing
///      (unlocking exact ring associativity in `egg`).
///   2. `MinS(Add(a, c), Add(b, c)) -> Add(MinS(a, b), c)` and `MaxS(Add(a, c), Add(b, c)) -> Add(MaxS(a, b), c)`
///      ONLY when `a + c` and `b + c` are proven non-overflowing in signed `i32`!
fn tropical_and_sat_rewrite_func(f: &mut IrFunc, stats: &mut OptStats) {
    let abs = analyze_tnum_intervals(f);
    let mut defs: HashMap<ValId, IrOp> = HashMap::new();
    collect_defs(&f.body, &mut defs);

    let add_no_wrap = |a: ValId, b: ValId| -> bool {
        match (abs.get(&a), abs.get(&b)) {
            (Some(ia), Some(ib)) => {
                let lo = ia.iv.lo.saturating_add(ib.iv.lo);
                let hi = ia.iv.hi.saturating_add(ib.iv.hi);
                lo >= i32::MIN as i64 && hi <= i32::MAX as i64
            }
            _ => false,
        }
    };
    let sub_no_wrap = |a: ValId, b: ValId| -> bool {
        match (abs.get(&a), abs.get(&b)) {
            (Some(ia), Some(ib)) => {
                let lo = ia.iv.lo.saturating_sub(ib.iv.hi);
                let hi = ia.iv.hi.saturating_sub(ib.iv.lo);
                lo >= i32::MIN as i64 && hi <= i32::MAX as i64
            }
            _ => false,
        }
    };

    fn rw_block(
        blk: IrBlock,
        f: &mut IrFunc,
        defs: &HashMap<ValId, IrOp>,
        add_no_wrap: &impl Fn(ValId, ValId) -> bool,
        sub_no_wrap: &impl Fn(ValId, ValId) -> bool,
        stats: &mut OptStats,
    ) -> IrBlock {
        let mut out = Vec::with_capacity(blk.ops.len());
        for op in blk.ops {
            match op {
                IrOp::Binary(d, IrBinOp::SatAdd, a, b) if f.val_ty(d) == Ty::I32 && add_no_wrap(a, b) => {
                    out.push(IrOp::Binary(d, IrBinOp::Add, a, b));
                    stats.tropical_rewrites += 1;
                }
                IrOp::Binary(d, IrBinOp::SatSub, a, b) if f.val_ty(d) == Ty::I32 && sub_no_wrap(a, b) => {
                    out.push(IrOp::Binary(d, IrBinOp::Sub, a, b));
                    stats.tropical_rewrites += 1;
                }
                IrOp::Binary(d, bop @ (IrBinOp::MinS | IrBinOp::MaxS), x, y) if f.val_ty(d) == Ty::I32 => {
                    let mut rewritten = false;
                    if let (Some(IrOp::Binary(_, IrBinOp::Add, a1, a2)), Some(IrOp::Binary(_, IrBinOp::Add, b1, b2))) =
                        (defs.get(&x), defs.get(&y))
                    {
                        let same = |p: ValId, q: ValId| -> bool {
                            if p == q {
                                return true;
                            }
                            match (defs.get(&p), defs.get(&q)) {
                                (Some(IrOp::ConstI32(_, ca)), Some(IrOp::ConstI32(_, cb))) => ca == cb,
                                _ => false,
                            }
                        };
                        let common = if same(*a2, *b2) {
                            Some((*a1, *b1, *a2))
                        } else if same(*a1, *b1) {
                            Some((*a2, *b2, *a1))
                        } else if same(*a1, *b2) {
                            Some((*a2, *b1, *a1))
                        } else if same(*a2, *b1) {
                            Some((*a1, *b2, *a2))
                        } else {
                            None
                        };
                        if let Some((u, v, c)) = common {
                            if add_no_wrap(u, c) && add_no_wrap(v, c) {
                                let m = f.fresh_val(Ty::I32);
                                out.push(IrOp::Binary(m, bop, u, v));
                                out.push(IrOp::Binary(d, IrBinOp::Add, m, c));
                                stats.tropical_rewrites += 1;
                                rewritten = true;
                            }
                        }
                    }
                    if !rewritten {
                        out.push(IrOp::Binary(d, bop, x, y));
                    }
                }
                IrOp::If { dst, cond, then_blk, else_blk } => {
                    let tb = rw_block(then_blk, f, defs, add_no_wrap, sub_no_wrap, stats);
                    let eb = rw_block(else_blk, f, defs, add_no_wrap, sub_no_wrap, stats);
                    out.push(IrOp::If { dst, cond, then_blk: tb, else_blk: eb });
                }
                IrOp::While { cond_blk, cond_val, body, unroll } => {
                    let cb = rw_block(cond_blk, f, defs, add_no_wrap, sub_no_wrap, stats);
                    let bb = rw_block(body, f, defs, add_no_wrap, sub_no_wrap, stats);
                    out.push(IrOp::While { cond_blk: cb, cond_val, body: bb, unroll });
                }
                IrOp::For { iv, start, end, step, parallel, unroll, body } => {
                    let bb = rw_block(body, f, defs, add_no_wrap, sub_no_wrap, stats);
                    out.push(IrOp::For { iv, start, end, step, parallel, unroll, body: bb });
                }
                other => out.push(other),
            }
        }
        IrBlock { ops: out, result: blk.result }
    }

    let body = std::mem::take(&mut f.body);
    f.body = rw_block(body, f, &defs, &add_no_wrap, &sub_no_wrap, stats);
}

// ============================================================================
// Pass 7b: `@lut4` Pure Sub-DAG -> `i8x16.swizzle` Lowering
// ============================================================================

/// Lowers pure `I32` sub-DAGs (>= 2 ops) that depend on a single input `x` with `Tnum`
/// proving `x in 0..=15` (`mask <= 15 && value & !15 == 0`) and whose 16 evaluated outputs
/// fit in `[-128, 127]` or `[0, 255]` into a single `i8x16.swizzle` lookup!
fn lower_lut4_func(f: &mut IrFunc, stats: &mut OptStats) {
    let abs = analyze_tnum_intervals(f);
    let mut defs: HashMap<ValId, IrOp> = HashMap::new();
    collect_defs(&f.body, &mut defs);

    /// Returns the bit width `w in 1..=4` if `a` is proven to lie in `0..(1 << w)`.
    fn narrow_input_bits(a: &AbsVal) -> Option<u32> {
        let hi_bits = a.tnum.mask | a.tnum.value;
        if hi_bits > 15 || a.tnum.unknown_bits() == 0 {
            return None;
        }
        let w = 64 - hi_bits.leading_zeros();
        if (1..=4).contains(&w) { Some(w) } else { None }
    }

    fn collect_dag_inputs(
        v: ValId,
        defs: &HashMap<ValId, IrOp>,
        abs: &HashMap<ValId, AbsVal>,
        inputs: &mut Vec<(ValId, u32)>,
        seen: &mut HashSet<ValId>,
        op_count: &mut usize,
        depth: usize,
    ) -> bool {
        if depth > 16 || *op_count > 32 {
            return false;
        }
        if !seen.insert(v) {
            return true;
        }
        // Only treat `v` as a narrow input leaf when `v` is defined by a boundary op
        // (`And` mask, `Load`, `SlotGet`, `ShrU`) OR is a narrow input with <= 4 bits and
        // we don't want to stop at the root itself (`depth > 0`).
        if depth > 0 {
            if let Some(a) = abs.get(&v) {
                if let Some(w) = narrow_input_bits(a) {
                    if !inputs.iter().any(|&(id, _)| id == v) {
                        inputs.push((v, w));
                    }
                    let total_bits: u32 = inputs.iter().map(|&(_, bw)| bw).sum();
                    return inputs.len() <= 2 && total_bits <= 4;
                }
            }
        }
        match defs.get(&v) {
            Some(IrOp::ConstI32(..)) => true,
            Some(IrOp::Unary(_, u, a)) if matches!(u, UnOp::Neg | UnOp::Abs | UnOp::Clz | UnOp::Ctz | UnOp::Popcnt) => {
                *op_count += 1;
                collect_dag_inputs(*a, defs, abs, inputs, seen, op_count, depth + 1)
            }
            Some(IrOp::Binary(_, b, a, c))
                if matches!(
                    b,
                    IrBinOp::Add
                        | IrBinOp::Sub
                        | IrBinOp::Mul
                        | IrBinOp::And
                        | IrBinOp::Or
                        | IrBinOp::Xor
                        | IrBinOp::Shl
                        | IrBinOp::ShrS
                        | IrBinOp::ShrU
                        | IrBinOp::MinS
                        | IrBinOp::MaxS
                        | IrBinOp::SatAdd
                        | IrBinOp::SatSub
                        | IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::LtS
                        | IrBinOp::LeS
                        | IrBinOp::GtS
                        | IrBinOp::GeS
                ) =>
            {
                *op_count += 1;
                collect_dag_inputs(*a, defs, abs, inputs, seen, op_count, depth + 1)
                    && collect_dag_inputs(*c, defs, abs, inputs, seen, op_count, depth + 1)
            }
            Some(IrOp::QMul { a, b, .. }) => {
                *op_count += 1;
                collect_dag_inputs(*a, defs, abs, inputs, seen, op_count, depth + 1)
                    && collect_dag_inputs(*b, defs, abs, inputs, seen, op_count, depth + 1)
            }
            Some(IrOp::Select { cond, t_val, f_val, .. }) => {
                *op_count += 1;
                collect_dag_inputs(*cond, defs, abs, inputs, seen, op_count, depth + 1)
                    && collect_dag_inputs(*t_val, defs, abs, inputs, seen, op_count, depth + 1)
                    && collect_dag_inputs(*f_val, defs, abs, inputs, seen, op_count, depth + 1)
            }
            Some(IrOp::Clamp { x, lo, hi, .. }) => {
                *op_count += 1;
                collect_dag_inputs(*x, defs, abs, inputs, seen, op_count, depth + 1)
                    && collect_dag_inputs(*lo, defs, abs, inputs, seen, op_count, depth + 1)
                    && collect_dag_inputs(*hi, defs, abs, inputs, seen, op_count, depth + 1)
            }
            _ => false,
        }
    }

    fn eval_pure_dag(
        v: ValId,
        env: &[(ValId, i32)],
        defs: &HashMap<ValId, IrOp>,
        memo: &mut HashMap<ValId, i32>,
    ) -> Option<i32> {
        if let Some(&cached) = memo.get(&v) {
            return Some(cached);
        }
        for &(id, val) in env {
            if v == id {
                memo.insert(v, val);
                return Some(val);
            }
        }
        let res = match defs.get(&v)? {
            IrOp::ConstI32(_, c) => Some(*c),
            IrOp::Unary(_, u, a) => {
                let x = eval_pure_dag(*a, env, defs, memo)?;
                Some(match u {
                    UnOp::Neg => x.wrapping_neg(),
                    UnOp::Abs => x.wrapping_abs(),
                    UnOp::Clz => x.leading_zeros() as i32,
                    UnOp::Ctz => x.trailing_zeros() as i32,
                    UnOp::Popcnt => x.count_ones() as i32,
                    _ => return None,
                })
            }
            IrOp::Binary(_, b, a, c) => {
                let x = eval_pure_dag(*a, env, defs, memo)?;
                let y = eval_pure_dag(*c, env, defs, memo)?;
                Some(match b {
                    IrBinOp::Add => x.wrapping_add(y),
                    IrBinOp::Sub => x.wrapping_sub(y),
                    IrBinOp::Mul => x.wrapping_mul(y),
                    IrBinOp::And => x & y,
                    IrBinOp::Or => x | y,
                    IrBinOp::Xor => x ^ y,
                    IrBinOp::Shl => x.wrapping_shl((y as u32) & 31),
                    IrBinOp::ShrS => x.wrapping_shr((y as u32) & 31),
                    IrBinOp::ShrU => ((x as u32).wrapping_shr((y as u32) & 31)) as i32,
                    IrBinOp::MinS => x.min(y),
                    IrBinOp::MaxS => x.max(y),
                    IrBinOp::SatAdd => x.saturating_add(y),
                    IrBinOp::SatSub => x.saturating_sub(y),
                    IrBinOp::Eq => (x == y) as i32,
                    IrBinOp::Ne => (x != y) as i32,
                    IrBinOp::LtS => (x < y) as i32,
                    IrBinOp::LeS => (x <= y) as i32,
                    IrBinOp::GtS => (x > y) as i32,
                    IrBinOp::GeS => (x >= y) as i32,
                    _ => return None,
                })
            }
            IrOp::QMul { a, b, frac_bits, .. } => {
                let x = eval_pure_dag(*a, env, defs, memo)? as i64;
                let y = eval_pure_dag(*b, env, defs, memo)? as i64;
                Some((x.wrapping_mul(y) >> *frac_bits) as i32)
            }
            IrOp::Select { cond, t_val, f_val, .. } => {
                let c = eval_pure_dag(*cond, env, defs, memo)?;
                let t = eval_pure_dag(*t_val, env, defs, memo)?;
                let fv = eval_pure_dag(*f_val, env, defs, memo)?;
                Some(if c != 0 { t } else { fv })
            }
            IrOp::Clamp { x, lo, hi, .. } => {
                let xv = eval_pure_dag(*x, env, defs, memo)?;
                let lv = eval_pure_dag(*lo, env, defs, memo)?;
                let hv = eval_pure_dag(*hi, env, defs, memo)?;
                Some(xv.max(lv).min(hv))
            }
            _ => None,
        }?;
        memo.insert(v, res);
        Some(res)
    }

    let is_lut4_fn = f.caps.lut4;
    let min_ops = if is_lut4_fn { 2 } else { 3 };

    fn try_lower_root(
        root: ValId,
        f: &mut IrFunc,
        defs: &HashMap<ValId, IrOp>,
        abs: &HashMap<ValId, AbsVal>,
        min_ops: usize,
        out: &mut Vec<IrOp>,
        stats: &mut OptStats,
    ) -> Option<ValId> {
        if f.val_ty(root) != Ty::I32 {
            return None;
        }
        let mut inputs: Vec<(ValId, u32)> = Vec::new();
        let mut seen = HashSet::new();
        let mut op_count = 0usize;
        if !collect_dag_inputs(root, defs, abs, &mut inputs, &mut seen, &mut op_count, 0) {
            return None;
        }
        if inputs.is_empty() || inputs.len() > 2 || op_count < min_ops {
            return None;
        }
        let total_bits: u32 = inputs.iter().map(|&(_, w)| w).sum();
        if total_bits > 4 {
            return None;
        }

        let mut table_vals = [0i32; 16];
        let mut all_i8 = true;
        let mut all_u8 = true;
        if inputs.len() == 1 {
            let (inp, w0) = inputs[0];
            let lim = 1usize << w0;
            for i in 0..lim {
                let mut memo = HashMap::new();
                let v = eval_pure_dag(root, &[(inp, i as i32)], defs, &mut memo)?;
                table_vals[i] = v;
                if v < -128 || v > 127 { all_i8 = false; }
                if v < 0 || v > 255 { all_u8 = false; }
            }
        } else {
            let (inp0, w0) = inputs[0];
            let (inp1, w1) = inputs[1];
            let mask1 = (1usize << w1) - 1;
            let lim0 = 1usize << w0;
            let lim1 = 1usize << w1;
            for a_i in 0..lim0 {
                for b_i in 0..lim1 {
                    let idx = (a_i << w1) | (b_i & mask1);
                    let mut memo = HashMap::new();
                    let v = eval_pure_dag(root, &[(inp0, a_i as i32), (inp1, b_i as i32)], defs, &mut memo)?;
                    table_vals[idx] = v;
                    if v < -128 || v > 127 { all_i8 = false; }
                    if v < 0 || v > 255 { all_u8 = false; }
                }
            }
        }
        if !all_i8 && !all_u8 {
            return None;
        }

        let packed_inp = if inputs.len() == 1 {
            inputs[0].0
        } else {
            let (inp0, _) = inputs[0];
            let (inp1, w1) = inputs[1];
            let c_sh = f.fresh_val(Ty::I32);
            let hi = f.fresh_val(Ty::I32);
            let packed = f.fresh_val(Ty::I32);
            out.push(IrOp::ConstI32(c_sh, w1 as i32));
            out.push(IrOp::Binary(hi, IrBinOp::Shl, inp0, c_sh));
            out.push(IrOp::Binary(packed, IrBinOp::Or, hi, inp1));
            packed
        };

        let mut bytes = [0u8; 16];
        for i in 0..16 {
            bytes[i] = table_vals[i] as u8;
        }
        let tbl = f.fresh_val(Ty::V128);
        let idx = f.fresh_val(Ty::V128);
        let swz = f.fresh_val(Ty::V128);
        let res = f.fresh_val(Ty::I32);
        out.push(IrOp::ConstV128(tbl, i128::from_le_bytes(bytes)));
        out.push(IrOp::Unary(idx, UnOp::I8x16Splat, packed_inp));
        out.push(IrOp::Binary(swz, IrBinOp::I8x16Swizzle, tbl, idx));
        let lane_op = if all_i8 { LaneOp::I8x16ExtractS } else { LaneOp::I8x16ExtractU };
        out.push(IrOp::SimdLane { dst: res, op: lane_op, vec: swz, lane: 0, val: None });
        stats.lut4_lowered += 1;
        Some(res)
    }

    fn lower_lut4_block(
        blk: IrBlock,
        f: &mut IrFunc,
        defs: &HashMap<ValId, IrOp>,
        abs: &HashMap<ValId, AbsVal>,
        min_ops: usize,
        stats: &mut OptStats,
    ) -> IrBlock {
        let mut new_ops = Vec::with_capacity(blk.ops.len());
        for op in blk.ops {
            match op {
                IrOp::Store { buf, kind, addr, offset, val } => {
                    if let Some(nv) = try_lower_root(val, f, defs, abs, min_ops, &mut new_ops, stats) {
                        new_ops.push(IrOp::Store { buf, kind, addr, offset, val: nv });
                    } else {
                        new_ops.push(IrOp::Store { buf, kind, addr, offset, val });
                    }
                }
                IrOp::SlotSet(s, val) => {
                    if let Some(nv) = try_lower_root(val, f, defs, abs, min_ops, &mut new_ops, stats) {
                        new_ops.push(IrOp::SlotSet(s, nv));
                    } else {
                        new_ops.push(IrOp::SlotSet(s, val));
                    }
                }
                IrOp::Return(Some(val)) => {
                    if let Some(nv) = try_lower_root(val, f, defs, abs, min_ops, &mut new_ops, stats) {
                        new_ops.push(IrOp::Return(Some(nv)));
                    } else {
                        new_ops.push(IrOp::Return(Some(val)));
                    }
                }
                IrOp::If { dst, cond, then_blk, else_blk } => {
                    let tb = lower_lut4_block(then_blk, f, defs, abs, min_ops, stats);
                    let eb = lower_lut4_block(else_blk, f, defs, abs, min_ops, stats);
                    new_ops.push(IrOp::If { dst, cond, then_blk: tb, else_blk: eb });
                }
                IrOp::For { iv, start, end, step, parallel, unroll, body } => {
                    let bb = lower_lut4_block(body, f, defs, abs, min_ops, stats);
                    new_ops.push(IrOp::For { iv, start, end, step, parallel, unroll, body: bb });
                }
                IrOp::While { cond_blk, cond_val, body, unroll } => {
                    let cb = lower_lut4_block(cond_blk, f, defs, abs, min_ops, stats);
                    let bb = lower_lut4_block(body, f, defs, abs, min_ops, stats);
                    new_ops.push(IrOp::While { cond_blk: cb, cond_val, body: bb, unroll });
                }
                other => new_ops.push(other),
            }
        }
        let mut result = blk.result;
        if let Some(res) = result {
            if let Some(nv) = try_lower_root(res, f, defs, abs, min_ops, &mut new_ops, stats) {
                result = Some(nv);
            }
        }
        IrBlock { ops: new_ops, result }
    }

    let body = std::mem::take(&mut f.body);
    f.body = lower_lut4_block(body, f, &defs, &abs, min_ops, stats);
}

// ============================================================================
// Pass 7: Whole-DAG `egg` Equality Saturation on Pure `I32` & `V128` Subgraphs
// ============================================================================

fn egraph_opt_func(f: &mut IrFunc, profile: Profile, enable_tropical: bool, stats: &mut OptStats) {
    let mut def_map: HashMap<ValId, IrOp> = HashMap::new();
    collect_defs(&f.body, &mut def_map);

    let body = std::mem::take(&mut f.body);
    f.body = egraph_opt_block(body, f, &def_map, profile, enable_tropical, stats);
    let mut read_slots = HashSet::new();
    collect_read_slots(&f.body, &mut read_slots);
    let mut used = HashSet::new();
    collect_used_vals(&f.body, &mut used);
    dce_block(&mut f.body, &used, &read_slots, stats);
}

fn collect_defs(blk: &IrBlock, out: &mut HashMap<ValId, IrOp>) {
    for op in &blk.ops {
        if let Some(d) = op.def_val() {
            out.insert(d, op.clone());
        }
        op.visit_subblocks(|sb| collect_defs(sb, out));
    }
}

fn lift_i32_dag(
    v: ValId,
    defs: &HashMap<ValId, IrOp>,
    leaves: &mut Vec<ValId>,
    leaf_idx: &mut HashMap<ValId, usize>,
    enable_tropical: bool,
    depth: usize,
) -> Option<IrExpr> {
    if depth > 24 {
        let id = *leaf_idx.entry(v).or_insert_with(|| {
            let i = leaves.len();
            leaves.push(v);
            i
        });
        return Some(IrExpr::Var(id));
    }
    match defs.get(&v) {
        Some(IrOp::ConstI32(_, c)) => Some(IrExpr::Const(*c)),
        Some(IrOp::Unary(_, UnOp::Neg, a)) => Some(IrExpr::Sub(
            Box::new(IrExpr::Const(0)),
            Box::new(lift_i32_dag(*a, defs, leaves, leaf_idx, enable_tropical, depth + 1)?),
        )),
        Some(IrOp::Unary(_, UnOp::Abs, a)) if enable_tropical => Some(IrExpr::Abs(Box::new(
            lift_i32_dag(*a, defs, leaves, leaf_idx, enable_tropical, depth + 1)?,
        ))),
        Some(IrOp::Binary(_, b, x, y))
            if matches!(
                b,
                IrBinOp::Add
                    | IrBinOp::Sub
                    | IrBinOp::Mul
                    | IrBinOp::And
                    | IrBinOp::Or
                    | IrBinOp::Xor
                    | IrBinOp::Shl
                    | IrBinOp::ShrS
                    | IrBinOp::ShrU
            ) || (enable_tropical && matches!(b, IrBinOp::MinS | IrBinOp::MaxS)) =>
        {
            let lx = lift_i32_dag(*x, defs, leaves, leaf_idx, enable_tropical, depth + 1)?;
            let ly = lift_i32_dag(*y, defs, leaves, leaf_idx, enable_tropical, depth + 1)?;
            match b {
                IrBinOp::Add => Some(IrExpr::Add(Box::new(lx), Box::new(ly))),
                IrBinOp::Sub => Some(IrExpr::Sub(Box::new(lx), Box::new(ly))),
                IrBinOp::Mul => Some(IrExpr::Mul(Box::new(lx), Box::new(ly))),
                IrBinOp::And => Some(IrExpr::BitAnd(Box::new(lx), Box::new(ly))),
                IrBinOp::Or => Some(IrExpr::BitOr(Box::new(lx), Box::new(ly))),
                IrBinOp::Xor => Some(IrExpr::BitXor(Box::new(lx), Box::new(ly))),
                IrBinOp::MinS => Some(IrExpr::MinS(Box::new(lx), Box::new(ly))),
                IrBinOp::MaxS => Some(IrExpr::MaxS(Box::new(lx), Box::new(ly))),
                IrBinOp::Shl => match ly {
                    IrExpr::Const(k) => Some(IrExpr::Shl(Box::new(lx), (k as u32) & 31)),
                    _ => None,
                },
                IrBinOp::ShrS => match ly {
                    IrExpr::Const(k) => Some(IrExpr::ShrS(Box::new(lx), (k as u32) & 31)),
                    _ => None,
                },
                IrBinOp::ShrU => match ly {
                    IrExpr::Const(k) => Some(IrExpr::ShrU(Box::new(lx), (k as u32) & 31)),
                    _ => None,
                },
                _ => None,
            }
        }
        Some(IrOp::QMul { a, b, frac_bits: 16, .. }) if enable_tropical => {
            let la = lift_i32_dag(*a, defs, leaves, leaf_idx, enable_tropical, depth + 1)?;
            let lb = lift_i32_dag(*b, defs, leaves, leaf_idx, enable_tropical, depth + 1)?;
            Some(IrExpr::Q16Mul(Box::new(la), Box::new(lb)))
        }
        Some(IrOp::Clamp { x, lo, hi, .. }) if enable_tropical => {
            let lx = lift_i32_dag(*x, defs, leaves, leaf_idx, enable_tropical, depth + 1)?;
            let ll = lift_i32_dag(*lo, defs, leaves, leaf_idx, enable_tropical, depth + 1)?;
            let lh = lift_i32_dag(*hi, defs, leaves, leaf_idx, enable_tropical, depth + 1)?;
            Some(IrExpr::Clamp(Box::new(lx), Box::new(ll), Box::new(lh)))
        }
        Some(IrOp::Select { cond, t_val, f_val, .. }) if enable_tropical => {
            let lc = lift_i32_dag(*cond, defs, leaves, leaf_idx, enable_tropical, depth + 1)?;
            let lt = lift_i32_dag(*t_val, defs, leaves, leaf_idx, enable_tropical, depth + 1)?;
            let lf = lift_i32_dag(*f_val, defs, leaves, leaf_idx, enable_tropical, depth + 1)?;
            Some(IrExpr::Select(Box::new(lc), Box::new(lt), Box::new(lf)))
        }
        _ => {
            let id = *leaf_idx.entry(v).or_insert_with(|| {
                let i = leaves.len();
                leaves.push(v);
                i
            });
            Some(IrExpr::Var(id))
        }
    }
}

fn emit_i32_ir(
    e: &IrExpr,
    leaves: &[ValId],
    f: &mut IrFunc,
    out: &mut Vec<IrOp>,
    memo: &mut HashMap<IrExpr, ValId>,
) -> ValId {
    if let Some(&id) = memo.get(e) {
        return id;
    }
    let val = match e {
        IrExpr::Var(i) => return leaves[*i],
        IrExpr::Const(c) => {
            let d = f.fresh_val(Ty::I32);
            out.push(IrOp::ConstI32(d, *c));
            d
        }
        IrExpr::Add(a, b) | IrExpr::Sub(a, b) | IrExpr::Mul(a, b)
        | IrExpr::BitAnd(a, b) | IrExpr::BitOr(a, b) | IrExpr::BitXor(a, b) => {
            let va = emit_i32_ir(a, leaves, f, out, memo);
            let vb = emit_i32_ir(b, leaves, f, out, memo);
            let bop = match e {
                IrExpr::Add(..) => IrBinOp::Add,
                IrExpr::Sub(..) => IrBinOp::Sub,
                IrExpr::Mul(..) => IrBinOp::Mul,
                IrExpr::BitAnd(..) => IrBinOp::And,
                IrExpr::BitOr(..) => IrBinOp::Or,
                IrExpr::BitXor(..) => IrBinOp::Xor,
                _ => unreachable!(),
            };
            let d = f.fresh_val(Ty::I32);
            out.push(IrOp::Binary(d, bop, va, vb));
            d
        }
        IrExpr::Shl(a, k) | IrExpr::ShrS(a, k) | IrExpr::ShrU(a, k) => {
            let va = emit_i32_ir(a, leaves, f, out, memo);
            let ck = f.fresh_val(Ty::I32);
            out.push(IrOp::ConstI32(ck, (*k & 31) as i32));
            let bop = match e {
                IrExpr::Shl(..) => IrBinOp::Shl,
                IrExpr::ShrS(..) => IrBinOp::ShrS,
                IrExpr::ShrU(..) => IrBinOp::ShrU,
                _ => unreachable!(),
            };
            let d = f.fresh_val(Ty::I32);
            out.push(IrOp::Binary(d, bop, va, ck));
            d
        }
        IrExpr::MinS(a, b) | IrExpr::MaxS(a, b) => {
            let va = emit_i32_ir(a, leaves, f, out, memo);
            let vb = emit_i32_ir(b, leaves, f, out, memo);
            let bop = if matches!(e, IrExpr::MinS(..)) { IrBinOp::MinS } else { IrBinOp::MaxS };
            let d = f.fresh_val(Ty::I32);
            out.push(IrOp::Binary(d, bop, va, vb));
            d
        }
        IrExpr::Abs(a) => {
            let va = emit_i32_ir(a, leaves, f, out, memo);
            let d = f.fresh_val(Ty::I32);
            out.push(IrOp::Unary(d, UnOp::Abs, va));
            d
        }
        IrExpr::Clamp(x, lo, hi) => {
            let vx = emit_i32_ir(x, leaves, f, out, memo);
            let vl = emit_i32_ir(lo, leaves, f, out, memo);
            let vh = emit_i32_ir(hi, leaves, f, out, memo);
            let d = f.fresh_val(Ty::I32);
            out.push(IrOp::Clamp { dst: d, x: vx, lo: vl, hi: vh });
            d
        }
        IrExpr::Select(c, t, fv) => {
            let vc = emit_i32_ir(c, leaves, f, out, memo);
            let vt = emit_i32_ir(t, leaves, f, out, memo);
            let vf = emit_i32_ir(fv, leaves, f, out, memo);
            let d = f.fresh_val(Ty::I32);
            out.push(IrOp::Select { dst: d, cond: vc, t_val: vt, f_val: vf });
            d
        }
        IrExpr::Q16Mul(a, b) => {
            let va = emit_i32_ir(a, leaves, f, out, memo);
            let vb = emit_i32_ir(b, leaves, f, out, memo);
            let d = f.fresh_val(Ty::I32);
            out.push(IrOp::QMul { dst: d, a: va, b: vb, frac_bits: 16 });
            d
        }
    };
    memo.insert(e.clone(), val);
    val
}

fn lift_v128_dag(
    v: ValId,
    defs: &HashMap<ValId, IrOp>,
    leaves: &mut Vec<ValId>,
    leaf_idx: &mut HashMap<ValId, usize>,
    depth: usize,
) -> Option<V128Expr> {
    if depth > 16 {
        let id = *leaf_idx.entry(v).or_insert_with(|| {
            let i = leaves.len();
            leaves.push(v);
            i
        });
        return Some(V128Expr::Var(id));
    }
    match defs.get(&v) {
        Some(IrOp::Unary(_, UnOp::I32x4Splat, a)) => match defs.get(a) {
            Some(IrOp::ConstI32(_, c)) => Some(V128Expr::Splat32(*c)),
            _ => {
                let id = *leaf_idx.entry(v).or_insert_with(|| {
                    let i = leaves.len();
                    leaves.push(v);
                    i
                });
                Some(V128Expr::Var(id))
            }
        },
        Some(IrOp::Unary(_, UnOp::I16x8Splat, a)) => match defs.get(a) {
            Some(IrOp::ConstI32(_, c)) => Some(V128Expr::Splat16(*c)),
            _ => {
                let id = *leaf_idx.entry(v).or_insert_with(|| {
                    let i = leaves.len();
                    leaves.push(v);
                    i
                });
                Some(V128Expr::Var(id))
            }
        },
        Some(IrOp::Unary(_, UnOp::V128Not, a)) => {
            Some(V128Expr::Not(Box::new(lift_v128_dag(*a, defs, leaves, leaf_idx, depth + 1)?)))
        }
        Some(IrOp::Binary(_, b, x, y)) => match b {
            IrBinOp::V128And => Some(V128Expr::And(Box::new(lift_v128_dag(*x, defs, leaves, leaf_idx, depth + 1)?), Box::new(lift_v128_dag(*y, defs, leaves, leaf_idx, depth + 1)?))),
            IrBinOp::V128AndNot => Some(V128Expr::AndNot(Box::new(lift_v128_dag(*x, defs, leaves, leaf_idx, depth + 1)?), Box::new(lift_v128_dag(*y, defs, leaves, leaf_idx, depth + 1)?))),
            IrBinOp::V128Or => Some(V128Expr::Or(Box::new(lift_v128_dag(*x, defs, leaves, leaf_idx, depth + 1)?), Box::new(lift_v128_dag(*y, defs, leaves, leaf_idx, depth + 1)?))),
            IrBinOp::V128Xor => Some(V128Expr::Xor(Box::new(lift_v128_dag(*x, defs, leaves, leaf_idx, depth + 1)?), Box::new(lift_v128_dag(*y, defs, leaves, leaf_idx, depth + 1)?))),
            IrBinOp::I32x4Add => Some(V128Expr::Add32(Box::new(lift_v128_dag(*x, defs, leaves, leaf_idx, depth + 1)?), Box::new(lift_v128_dag(*y, defs, leaves, leaf_idx, depth + 1)?))),
            IrBinOp::I32x4Sub => Some(V128Expr::Sub32(Box::new(lift_v128_dag(*x, defs, leaves, leaf_idx, depth + 1)?), Box::new(lift_v128_dag(*y, defs, leaves, leaf_idx, depth + 1)?))),
            IrBinOp::I32x4Mul => Some(V128Expr::Mul32(Box::new(lift_v128_dag(*x, defs, leaves, leaf_idx, depth + 1)?), Box::new(lift_v128_dag(*y, defs, leaves, leaf_idx, depth + 1)?))),
            IrBinOp::I16x8Add => Some(V128Expr::Add16(Box::new(lift_v128_dag(*x, defs, leaves, leaf_idx, depth + 1)?), Box::new(lift_v128_dag(*y, defs, leaves, leaf_idx, depth + 1)?))),
            IrBinOp::I16x8Sub => Some(V128Expr::Sub16(Box::new(lift_v128_dag(*x, defs, leaves, leaf_idx, depth + 1)?), Box::new(lift_v128_dag(*y, defs, leaves, leaf_idx, depth + 1)?))),
            IrBinOp::I32x4Shl | IrBinOp::I32x4ShrS | IrBinOp::I32x4ShrU => {
                if let Some(IrOp::ConstI32(_, k)) = defs.get(y) {
                    let lx = Box::new(lift_v128_dag(*x, defs, leaves, leaf_idx, depth + 1)?);
                    let sh = (*k as u32) & 31;
                    Some(match b {
                        IrBinOp::I32x4Shl => V128Expr::Shl32(lx, sh),
                        IrBinOp::I32x4ShrS => V128Expr::ShrS32(lx, sh),
                        IrBinOp::I32x4ShrU => V128Expr::ShrU32(lx, sh),
                        _ => unreachable!(),
                    })
                } else {
                    None
                }
            }
            _ => {
                let id = *leaf_idx.entry(v).or_insert_with(|| {
                    let i = leaves.len();
                    leaves.push(v);
                    i
                });
                Some(V128Expr::Var(id))
            }
        },
        _ => {
            let id = *leaf_idx.entry(v).or_insert_with(|| {
                let i = leaves.len();
                leaves.push(v);
                i
            });
            Some(V128Expr::Var(id))
        }
    }
}

fn emit_v128_ir(
    e: &V128Expr,
    leaves: &[ValId],
    f: &mut IrFunc,
    out: &mut Vec<IrOp>,
    memo: &mut HashMap<V128Expr, ValId>,
) -> ValId {
    if let Some(&id) = memo.get(e) {
        return id;
    }
    let val = match e {
        V128Expr::Var(i) => return leaves[*i],
        V128Expr::Splat32(c) => {
            let k = f.fresh_val(Ty::I32);
            let d = f.fresh_val(Ty::V128);
            out.push(IrOp::ConstI32(k, *c));
            out.push(IrOp::Unary(d, UnOp::I32x4Splat, k));
            d
        }
        V128Expr::Splat16(c) => {
            let k = f.fresh_val(Ty::I32);
            let d = f.fresh_val(Ty::V128);
            out.push(IrOp::ConstI32(k, *c));
            out.push(IrOp::Unary(d, UnOp::I16x8Splat, k));
            d
        }
        V128Expr::Not(a) => {
            let va = emit_v128_ir(a, leaves, f, out, memo);
            let d = f.fresh_val(Ty::V128);
            out.push(IrOp::Unary(d, UnOp::V128Not, va));
            d
        }
        V128Expr::Shl32(a, k) | V128Expr::ShrS32(a, k) | V128Expr::ShrU32(a, k) => {
            let va = emit_v128_ir(a, leaves, f, out, memo);
            let ck = f.fresh_val(Ty::I32);
            out.push(IrOp::ConstI32(ck, (*k & 31) as i32));
            let bop = match e {
                V128Expr::Shl32(..) => IrBinOp::I32x4Shl,
                V128Expr::ShrS32(..) => IrBinOp::I32x4ShrS,
                V128Expr::ShrU32(..) => IrBinOp::I32x4ShrU,
                _ => unreachable!(),
            };
            let d = f.fresh_val(Ty::V128);
            out.push(IrOp::Binary(d, bop, va, ck));
            d
        }
        V128Expr::And(a, b) | V128Expr::AndNot(a, b) | V128Expr::Or(a, b) | V128Expr::Xor(a, b)
        | V128Expr::Add32(a, b) | V128Expr::Sub32(a, b) | V128Expr::Mul32(a, b)
        | V128Expr::Add16(a, b) | V128Expr::Sub16(a, b) => {
            let va = emit_v128_ir(a, leaves, f, out, memo);
            let vb = emit_v128_ir(b, leaves, f, out, memo);
            let bop = match e {
                V128Expr::And(..) => IrBinOp::V128And,
                V128Expr::AndNot(..) => IrBinOp::V128AndNot,
                V128Expr::Or(..) => IrBinOp::V128Or,
                V128Expr::Xor(..) => IrBinOp::V128Xor,
                V128Expr::Add32(..) => IrBinOp::I32x4Add,
                V128Expr::Sub32(..) => IrBinOp::I32x4Sub,
                V128Expr::Mul32(..) => IrBinOp::I32x4Mul,
                V128Expr::Add16(..) => IrBinOp::I16x8Add,
                V128Expr::Sub16(..) => IrBinOp::I16x8Sub,
                _ => unreachable!(),
            };
            let d = f.fresh_val(Ty::V128);
            out.push(IrOp::Binary(d, bop, va, vb));
            d
        }
    };
    memo.insert(e.clone(), val);
    val
}

fn try_egraph_val(
    v: ValId,
    f: &mut IrFunc,
    defs: &HashMap<ValId, IrOp>,
    profile: Profile,
    enable_tropical: bool,
    out: &mut Vec<IrOp>,
    stats: &mut OptStats,
) -> Option<ValId> {
    match f.val_ty(v) {
        Ty::I32 => {
            let mut leaves = Vec::new();
            let mut lidx = HashMap::new();
            let dag = lift_i32_dag(v, defs, &mut leaves, &mut lidx, enable_tropical, 0)?;
            let (b_ops, b_muls, _) = expr_dag_stats(&dag);
            if b_ops < 2 && b_muls == 0 {
                return None;
            }
            let b_cost = expr_dag_profile_cost(&dag, profile);
            let res = optimize_kernel_bounded(&dag, profile, 8, 12_000).ok()?;
            let (_, o_muls, _) = expr_dag_stats(&res.opt_expr);
            let o_cost = expr_dag_profile_cost(&res.opt_expr, profile);
            if o_cost < b_cost {
                stats.egraph_hits += 1;
                stats.egraph_muls_saved += b_muls.saturating_sub(o_muls);
                let mut memo = HashMap::new();
                return Some(emit_i32_ir(&res.opt_expr, &leaves, f, out, &mut memo));
            }
            None
        }
        Ty::V128 => {
            let mut leaves = Vec::new();
            let mut lidx = HashMap::new();
            let dag = lift_v128_dag(v, defs, &mut leaves, &mut lidx, 0)?;
            let (b_ops, b_muls, b_cost) = v128_dag_stats(&dag, profile);
            if b_ops < 2 && b_muls == 0 {
                return None;
            }
            let opt = optimize_v128(&dag, profile).ok()?;
            let (_, o_muls, o_cost) = v128_dag_stats(&opt, profile);
            if o_cost < b_cost {
                stats.egraph_hits += 1;
                stats.egraph_muls_saved += b_muls.saturating_sub(o_muls);
                let mut memo = HashMap::new();
                return Some(emit_v128_ir(&opt, &leaves, f, out, &mut memo));
            }
            None
        }
        _ => None,
    }
}

fn egraph_opt_block(
    blk: IrBlock,
    f: &mut IrFunc,
    defs: &HashMap<ValId, IrOp>,
    profile: Profile,
    enable_tropical: bool,
    stats: &mut OptStats,
) -> IrBlock {
    let mut out = Vec::with_capacity(blk.ops.len());
    for op in blk.ops {
        match op {
            IrOp::SlotSet(s, v) => {
                let nv = try_egraph_val(v, f, defs, profile, enable_tropical, &mut out, stats).unwrap_or(v);
                out.push(IrOp::SlotSet(s, nv));
            }
            IrOp::Store { buf, kind, addr, offset, val } => {
                let nv = try_egraph_val(val, f, defs, profile, enable_tropical, &mut out, stats).unwrap_or(val);
                out.push(IrOp::Store { buf, kind, addr, offset, val: nv });
            }
            IrOp::Return(Some(v)) => {
                let nv = try_egraph_val(v, f, defs, profile, enable_tropical, &mut out, stats).unwrap_or(v);
                out.push(IrOp::Return(Some(nv)));
            }
            IrOp::If { dst, cond, then_blk, else_blk } => {
                let tb = egraph_opt_block(then_blk, f, defs, profile, enable_tropical, stats);
                let eb = egraph_opt_block(else_blk, f, defs, profile, enable_tropical, stats);
                out.push(IrOp::If { dst, cond, then_blk: tb, else_blk: eb });
            }
            IrOp::While { cond_blk, cond_val, body, unroll } => {
                let nb = egraph_opt_block(body, f, defs, profile, enable_tropical, stats);
                out.push(IrOp::While { cond_blk, cond_val, body: nb, unroll });
            }
            IrOp::For { iv, start, end, step, parallel, unroll, body } => {
                let nb = egraph_opt_block(body, f, defs, profile, enable_tropical, stats);
                out.push(IrOp::For { iv, start, end, step, parallel, unroll, body: nb });
            }
            other => out.push(other),
        }
    }
    let result = blk.result.map(|r| {
        try_egraph_val(r, f, defs, profile, enable_tropical, &mut out, stats).unwrap_or(r)
    });
    IrBlock { ops: out, result }
}

// ============================================================================
// Pass 8: Dead Non-Exported Function Elimination (LTO-style Binary Trimming)
// ============================================================================

fn collect_callees(blk: &IrBlock, out: &mut HashSet<FnId>) {
    for op in &blk.ops {
        if let IrOp::Call { callee, .. } = op {
            out.insert(*callee);
        }
        op.visit_subblocks(|sb| collect_callees(sb, out));
    }
}

fn remap_callees(blk: &mut IrBlock, map: &[Option<FnId>]) {
    for op in &mut blk.ops {
        if let IrOp::Call { callee, .. } = op {
            *callee = map[callee.0 as usize].expect("reachable callee remapped");
        }
        op.visit_subblocks_mut(|sb| remap_callees(sb, map));
    }
}

/// Post-comptime cleanup: after Stage-2 inline IR queries (`__wrela_ir_q__*`) are baked into
/// `ConstI32`, runs `simplify_func` (constant-folding & dead-branch-eliminating `if @is_reversible(...)`)
/// and prunes the now-dead `__wrela_ir_q__*` stub functions.
pub fn post_comptime_cleanup(m: &mut IrModule, optimize: bool) {
    let mut stats = OptStats::default();
    if optimize {
        for f in &mut m.funcs {
            simplify_func(f, &mut stats);
        }
    }
    dce_funcs_inner(m, false, &mut stats);
}

fn dce_funcs(m: &mut IrModule, stats: &mut OptStats) {
    dce_funcs_inner(m, true, stats);
}

fn dce_funcs_inner(m: &mut IrModule, keep_ir_query_targets: bool, stats: &mut OptStats) {
    let mut live = HashSet::new();
    let mut query_target_names: HashSet<String> = HashSet::new();
    if keep_ir_query_targets {
        for f in &m.funcs {
            if let Some(rest) = f.name.strip_prefix("__wrela_ir_q__") {
                if let Some((_, target)) = rest.split_once("__") {
                    if !target.is_empty() {
                        query_target_names.insert(target.to_string());
                    }
                }
            }
        }
    }
    let mut work: Vec<FnId> = m
        .funcs
        .iter()
        .enumerate()
        .filter(|(_, f)| f.exported || query_target_names.contains(&f.name))
        .map(|(i, _)| FnId(i as u32))
        .collect();
    for &id in &work {
        live.insert(id);
    }
    while let Some(fid) = work.pop() {
        let mut callees = HashSet::new();
        collect_callees(&m.funcs[fid.0 as usize].body, &mut callees);
        for c in callees {
            if live.insert(c) {
                work.push(c);
            }
        }
    }
    if live.len() == m.funcs.len() {
        return;
    }
    let mut map: Vec<Option<FnId>> = vec![None; m.funcs.len()];
    let mut kept = Vec::with_capacity(live.len());
    for (i, f) in m.funcs.drain(..).enumerate() {
        if live.contains(&FnId(i as u32)) {
            map[i] = Some(FnId(kept.len() as u32));
            kept.push(f);
        } else {
            stats.funcs_pruned += 1;
        }
    }
    for f in &mut kept {
        remap_callees(&mut f.body, &map);
    }
    m.funcs = kept;
}
