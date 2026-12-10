//! Whole-Program Structural Circuit Reductions (`wrelac/src/slice.rs`).
//!
//! Hardened, fail-closed whole-program passes enabled by Wrela's closed, zero-alias,
//! fixed-memory pure-circuit IR:
//!   1. **Cone-of-Influence (COI) Output Slicing (`@slice(out1, ...)`):**
//!      Inter-tick backward dependence fixpoint (capped at `MAX_FIXPOINT_ITERS = 64`)
//!      emitting an opt-in specialized query function `slice_<name>` while leaving the
//!      default cartridge entry points and `state_hash()` untouched.
//!   2. **Zero-Alias `scratch` Buffer Fusion (`fuse_scratch_buffers`):**
//!      Eliminates dead-on-exit intermediate `scratch` buffers between adjacent matching
//!      static `for` loops with proven pointwise `i -> i` indexing (`MAX_FUSED_NODES = 4096`).
//!   3. **Multi-Tick Temporal Fusion (`@fuse_ticks(K)`):**
//!      Unrolls `K` (`2 <= K <= 8`) consecutive substeps into `fused_<name>` under
//!      `MAX_FUSED_NODES = 4096` so SSA store-to-load forwarding and `egg` collapse
//!      intermediate state traffic across time (respecting dynamic-alias flush barriers).

use std::collections::{HashMap, HashSet};

use crate::ast::{BufferSegment, FnKind};
use crate::ir::*;
use crate::ir_opt::OptStats;

pub const MAX_FIXPOINT_ITERS: usize = 64;
pub const MAX_FUSED_NODES: usize = 4096;

pub fn count_block_ops(blk: &IrBlock) -> usize {
    let mut n = 0usize;
    for op in &blk.ops {
        n += 1;
        op.visit_subblocks(|sb| n += count_block_ops(sb));
    }
    n
}

// ============================================================================
// 1. Cone-of-Influence (COI) Output Slicing (`@slice`)
// ============================================================================

/// Synthesizes `slice_<name>` exported query functions for every function annotated with
/// `@slice(out1, out2, ...)`. Leaves original functions untouched so `state_hash()` is preserved.
pub fn synthesize_coi_slices(
    m: &mut IrModule,
    bounds_checked: bool,
    stats: &mut OptStats,
) -> Result<(), String> {
    let targets: Vec<(usize, Vec<String>)> = m
        .funcs
        .iter()
        .enumerate()
        .filter(|(_, f)| !f.caps.slice_outputs.is_empty())
        .map(|(i, f)| (i, f.caps.slice_outputs.clone()))
        .collect();

    for (fi, outs) in targets {
        let out_refs: Vec<&str> = outs.iter().map(|s| s.as_str()).collect();
        let (sliced_fn, removed) = slice_func_for_outputs(m, fi, &out_refs, bounds_checked)?;
        stats.coi_ops_removed += removed;
        m.funcs.push(sliced_fn);
    }
    Ok(())
}

#[derive(Debug, Clone, Default)]
struct FnBufSummary {
    reads: HashSet<BufId>,
    writes: HashSet<BufId>,
    has_unknown_read: bool,
    has_unknown_write: bool,
    has_trap: bool,
}

fn compute_fn_buf_summaries(m: &IrModule) -> (Vec<FnBufSummary>, bool) {
    fn scan_blk(blk: &IrBlock, s: &mut FnBufSummary, callees: &mut Vec<FnId>) {
        for op in &blk.ops {
            match op {
                IrOp::Load { buf: Some(b), .. } => { s.reads.insert(*b); }
                IrOp::Load { buf: None, .. } => { s.has_unknown_read = true; }
                IrOp::Store { buf: Some(b), .. } => { s.writes.insert(*b); }
                IrOp::Store { buf: None, .. } => { s.has_unknown_write = true; }
                IrOp::Trap | IrOp::Fwht8 { checked: true, .. } => { s.has_trap = true; }
                IrOp::Call { callee, .. } => { callees.push(*callee); }
                _ => {}
            }
            op.visit_subblocks(|sb| scan_blk(sb, s, callees));
        }
    }
    let n = m.funcs.len();
    let mut sums = vec![FnBufSummary::default(); n];
    let mut edges: Vec<Vec<FnId>> = vec![Vec::new(); n];
    for (i, f) in m.funcs.iter().enumerate() {
        scan_blk(&f.body, &mut sums[i], &mut edges[i]);
    }
    let mut converged = false;
    for _ in 0..MAX_FIXPOINT_ITERS {
        let mut changed = false;
        for i in 0..n {
            let mut add_r = Vec::new();
            let mut add_w = Vec::new();
            let mut ur = sums[i].has_unknown_read;
            let mut uw = sums[i].has_unknown_write;
            let mut tr = sums[i].has_trap;
            for &c in &edges[i] {
                let cs = &sums[c.0 as usize];
                for &b in &cs.reads { if !sums[i].reads.contains(&b) { add_r.push(b); } }
                for &b in &cs.writes { if !sums[i].writes.contains(&b) { add_w.push(b); } }
                ur |= cs.has_unknown_read;
                uw |= cs.has_unknown_write;
                tr |= cs.has_trap;
            }
            if !add_r.is_empty() || !add_w.is_empty()
                || ur != sums[i].has_unknown_read
                || uw != sums[i].has_unknown_write
                || tr != sums[i].has_trap
            {
                changed = true;
                for b in add_r { sums[i].reads.insert(b); }
                for b in add_w { sums[i].writes.insert(b); }
                sums[i].has_unknown_read = ur;
                sums[i].has_unknown_write = uw;
                sums[i].has_trap = tr;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    (sums, converged)
}

/// Computes the exact backward inter-tick Cone-of-Influence slice of `m.funcs[fi]` for the
/// requested `output_names`, including interprocedural dead-call elimination via transitive
/// callee read/write summaries. Fail-closed on unknown pointer aliases or fixpoint cap.
pub fn slice_func_for_outputs(
    m: &IrModule,
    fi: usize,
    output_names: &[&str],
    bounds_checked: bool,
) -> Result<(IrFunc, usize), String> {
    let f = &m.funcs[fi];
    let slice_name = format!("slice_{}", f.name);
    if m.fn_by_name(&slice_name).is_some() {
        return Err(format!("@slice on fn '{}': synthesized name '{slice_name}' already exists", f.name));
    }
    let (summaries, sum_converged) = compute_fn_buf_summaries(m);
    let mut root_bufs: HashSet<BufId> = HashSet::new();
    for &nm in output_names {
        let mut matched = false;
        let soa_prefix = format!("{nm}__");
        for (bi, b) in m.buffers.iter().enumerate() {
            if b.name == nm || b.name.starts_with(&soa_prefix) {
                root_bufs.insert(BufId(bi as u32));
                matched = true;
            }
        }
        if !matched {
            return Err(format!(
                "@slice on fn '{}': unknown output buffer '{}'",
                f.name, nm
            ));
        }
    }

    let before_ops = count_block_ops(&f.body);
    let mut sliced = f.clone();
    sliced.name = slice_name;
    sliced.exported = true;
    sliced.caps.slice_outputs.clear();
    sliced.caps.fuse_ticks = None;

    if !sum_converged {
        return Ok((sliced, 0));
    }

    // Inter-tick backward fixpoint over live BufIds + live Slots + live ValIds.
    let num_bufs = m.buffers.len();
    let mut live_bufs = root_bufs;
    let mut live_slots: HashSet<SlotId> = HashSet::new();
    let mut live_vals: HashSet<ValId> = HashSet::new();
    if let Some(rv) = f.body.result {
        live_vals.insert(rv);
    }

    let mut converged = false;
    for _iter in 0..MAX_FIXPOINT_ITERS {
        let prev_counts = (live_bufs.len(), live_slots.len(), live_vals.len());
        mark_live_block(
            &f.body,
            &summaries,
            num_bufs,
            bounds_checked,
            &mut live_bufs,
            &mut live_slots,
            &mut live_vals,
        );
        if (live_bufs.len(), live_slots.len(), live_vals.len()) == prev_counts {
            converged = true;
            break;
        }
    }

    if !converged {
        return Ok((sliced, 0));
    }

    sliced.body = filter_live_block(&f.body, &summaries, bounds_checked, &live_bufs, &live_slots, &live_vals);
    let after_ops = count_block_ops(&sliced.body);
    Ok((sliced, before_ops.saturating_sub(after_ops)))
}

fn block_has_live_effect(
    blk: &IrBlock,
    summaries: &[FnBufSummary],
    bounds_checked: bool,
    live_bufs: &HashSet<BufId>,
    live_slots: &HashSet<SlotId>,
    live_vals: &HashSet<ValId>,
) -> bool {
    for op in &blk.ops {
        if op_is_live(op, summaries, bounds_checked, live_bufs, live_slots, live_vals) {
            return true;
        }
    }
    false
}

fn call_is_live(
    dst: Option<ValId>,
    callee: FnId,
    summaries: &[FnBufSummary],
    bounds_checked: bool,
    live_bufs: &HashSet<BufId>,
    live_vals: &HashSet<ValId>,
) -> bool {
    if dst.map_or(false, |d| live_vals.contains(&d)) {
        return true;
    }
    let Some(sum) = summaries.get(callee.0 as usize) else {
        return true;
    };
    if sum.has_unknown_write || (bounds_checked && sum.has_trap) {
        return true;
    }
    sum.writes.iter().any(|b| live_bufs.contains(b))
}

fn op_is_live(
    op: &IrOp,
    summaries: &[FnBufSummary],
    bounds_checked: bool,
    live_bufs: &HashSet<BufId>,
    live_slots: &HashSet<SlotId>,
    live_vals: &HashSet<ValId>,
) -> bool {
    match op {
        IrOp::Store { buf: Some(b), .. } => live_bufs.contains(b),
        IrOp::Store { buf: None, .. } => !live_bufs.is_empty(), // conservative unknown-pointer alias
        IrOp::SlotSet(s, _) => live_slots.contains(s),
        IrOp::Call { dst, callee, .. } => {
            call_is_live(*dst, *callee, summaries, bounds_checked, live_bufs, live_vals)
        }
        IrOp::Return(_) | IrOp::Break => true,
        IrOp::Trap | IrOp::Fwht8 { checked: true, .. } => {
            bounds_checked || op.def_val().map_or(false, |d| live_vals.contains(&d))
        }
        IrOp::If { dst, then_blk, else_blk, .. } => {
            dst.map_or(false, |d| live_vals.contains(&d))
                || block_has_live_effect(then_blk, summaries, bounds_checked, live_bufs, live_slots, live_vals)
                || block_has_live_effect(else_blk, summaries, bounds_checked, live_bufs, live_slots, live_vals)
        }
        IrOp::For { body, .. } => {
            block_has_live_effect(body, summaries, bounds_checked, live_bufs, live_slots, live_vals)
        }
        IrOp::While { cond_blk, body, .. } => {
            block_has_live_effect(cond_blk, summaries, bounds_checked, live_bufs, live_slots, live_vals)
                || block_has_live_effect(body, summaries, bounds_checked, live_bufs, live_slots, live_vals)
        }
        _ => op.def_val().map_or(false, |d| live_vals.contains(&d)),
    }
}

fn mark_live_block(
    blk: &IrBlock,
    summaries: &[FnBufSummary],
    num_bufs: usize,
    bounds_checked: bool,
    live_bufs: &mut HashSet<BufId>,
    live_slots: &mut HashSet<SlotId>,
    live_vals: &mut HashSet<ValId>,
) {
    for op in blk.ops.iter().rev() {
        if !op_is_live(op, summaries, bounds_checked, live_bufs, live_slots, live_vals) {
            continue;
        }
        op.visit_uses(|u| {
            live_vals.insert(u);
        });
        match op {
            IrOp::SlotGet(_, s) => {
                live_slots.insert(*s);
            }
            IrOp::Load { buf: Some(b), .. } => {
                live_bufs.insert(*b);
            }
            IrOp::Load { buf: None, .. } => {
                // Unknown pointer read: fail closed by marking ALL buffers live!
                for bi in 0..num_bufs {
                    live_bufs.insert(BufId(bi as u32));
                }
            }
            IrOp::Call { callee, .. } => {
                if let Some(sum) = summaries.get(callee.0 as usize) {
                    for &rb in &sum.reads {
                        live_bufs.insert(rb);
                    }
                    if sum.has_unknown_read {
                        for bi in 0..num_bufs {
                            live_bufs.insert(BufId(bi as u32));
                        }
                    }
                }
            }
            IrOp::If { dst, cond, then_blk, else_blk } => {
                live_vals.insert(*cond);
                if let Some(d) = dst {
                    if live_vals.contains(d) {
                        if let Some(r) = then_blk.result { live_vals.insert(r); }
                        if let Some(r) = else_blk.result { live_vals.insert(r); }
                    }
                }
                mark_live_block(then_blk, summaries, num_bufs, bounds_checked, live_bufs, live_slots, live_vals);
                mark_live_block(else_blk, summaries, num_bufs, bounds_checked, live_bufs, live_slots, live_vals);
            }
            IrOp::For { iv, start, end, body, .. } => {
                live_vals.insert(*start);
                live_vals.insert(*end);
                live_slots.insert(*iv);
                mark_live_block(body, summaries, num_bufs, bounds_checked, live_bufs, live_slots, live_vals);
            }
            IrOp::While { cond_blk, cond_val, body, .. } => {
                live_vals.insert(*cond_val);
                mark_live_block(body, summaries, num_bufs, bounds_checked, live_bufs, live_slots, live_vals);
                mark_live_block(cond_blk, summaries, num_bufs, bounds_checked, live_bufs, live_slots, live_vals);
            }
            _ => {}
        }
    }
}

fn filter_live_block(
    blk: &IrBlock,
    summaries: &[FnBufSummary],
    bounds_checked: bool,
    live_bufs: &HashSet<BufId>,
    live_slots: &HashSet<SlotId>,
    live_vals: &HashSet<ValId>,
) -> IrBlock {
    let mut ops = Vec::with_capacity(blk.ops.len());
    for op in &blk.ops {
        if !op_is_live(op, summaries, bounds_checked, live_bufs, live_slots, live_vals) {
            continue;
        }
        match op {
            IrOp::If { dst, cond, then_blk, else_blk } => {
                let keep_dst = dst.filter(|d| live_vals.contains(d));
                let mut tb = filter_live_block(then_blk, summaries, bounds_checked, live_bufs, live_slots, live_vals);
                let mut eb = filter_live_block(else_blk, summaries, bounds_checked, live_bufs, live_slots, live_vals);
                if keep_dst.is_none() {
                    tb.result = None;
                    eb.result = None;
                }
                ops.push(IrOp::If { dst: keep_dst, cond: *cond, then_blk: tb, else_blk: eb });
            }
            IrOp::For { iv, start, end, step, parallel, unroll, body } => {
                let bb = filter_live_block(body, summaries, bounds_checked, live_bufs, live_slots, live_vals);
                ops.push(IrOp::For {
                    iv: *iv,
                    start: *start,
                    end: *end,
                    step: *step,
                    parallel: *parallel,
                    unroll: *unroll,
                    body: bb,
                });
            }
            IrOp::While { cond_blk, cond_val, body, unroll } => {
                let cb = filter_live_block(cond_blk, summaries, bounds_checked, live_bufs, live_slots, live_vals);
                let bb = filter_live_block(body, summaries, bounds_checked, live_bufs, live_slots, live_vals);
                ops.push(IrOp::While {
                    cond_blk: cb,
                    cond_val: *cond_val,
                    body: bb,
                    unroll: *unroll,
                });
            }
            other => ops.push(other.clone()),
        }
    }
    let result = blk.result.filter(|r| live_vals.contains(r));
    IrBlock { ops, result }
}

// ============================================================================
// 2. Zero-Alias Cross-Subsystem `scratch` Buffer Fusion
// ============================================================================

/// Fuses adjacent matching `for` loops that communicate exclusively through a dead-on-exit
/// `scratch` buffer, handling BOTH:
///   1. Pointwise `i -> i` (`0..N` -> `0..N`) register forwarding.
///   2. Bounded-halo 1D stencils (`0..N` -> `1..(N-1)` reading `tmp[i-1]`, `tmp[i]`, `tmp[i+1]`)
///      via a 3-register shift-register pipeline `(prev, cur, next)` with zero `scratch` traffic!
pub fn fuse_scratch_buffers_func(f: &mut IrFunc, buffers: &[IrBufMeta], stats: &mut OptStats) {
    let mut const_i32 = HashMap::new();
    collect_const_i32_map(&f.body, &mut const_i32);
    let body = std::mem::take(&mut f.body);
    let empty_live = HashSet::new();
    f.body = fuse_scratch_block(f, body, buffers, &const_i32, &empty_live, stats);
}

fn collect_const_i32_map(blk: &IrBlock, out: &mut HashMap<ValId, i32>) {
    for op in &blk.ops {
        if let IrOp::ConstI32(d, c) = op {
            out.insert(*d, *c);
        }
        op.visit_subblocks(|sb| collect_const_i32_map(sb, out));
    }
}

fn same_const_or_val(a: ValId, b: ValId, c32: &HashMap<ValId, i32>) -> bool {
    a == b || (c32.get(&a).is_some() && c32.get(&a) == c32.get(&b))
}

/// Returns `Some(val)` if `blk` has a single pointwise `I32` store to `buf` at `base + (iv << 2)`
/// (or `base + iv * 4`) and zero other accesses to `buf`.
fn find_pointwise_store(
    blk: &IrBlock,
    iv: SlotId,
    target_buf: BufId,
    buf_base: i32,
    c32: &HashMap<ValId, i32>,
) -> Option<(usize, ValId)> {
    let pw_addrs = collect_pointwise_i32_addrs(blk, iv, buf_base, c32);
    let mut found: Option<(usize, ValId)> = None;
    for (idx, op) in blk.ops.iter().enumerate() {
        match op {
            IrOp::Store { buf: Some(b), kind: MemKind::I32, addr, offset: 0, val } if *b == target_buf => {
                if !pw_addrs.contains(addr) || found.is_some() {
                    return None;
                }
                found = Some((idx, *val));
            }
            IrOp::Store { buf: Some(b), .. } if *b == target_buf => return None,
            IrOp::Store { buf: None, .. } => return None,
            IrOp::Load { buf: Some(b), .. } if *b == target_buf => return None,
            IrOp::Load { buf: None, .. } | IrOp::Call { .. } => return None,
            IrOp::If { .. } | IrOp::For { .. } | IrOp::While { .. } => return None,
            _ => {}
        }
    }
    found
}

/// Returns `Some(load_dsts)` if every read of `target_buf` in `blk` is a pointwise `I32` load
/// at `base + (iv << 2)` and `blk` never writes `target_buf` or calls/aliases.
fn find_pointwise_loads(
    blk: &IrBlock,
    iv: SlotId,
    target_buf: BufId,
    buf_base: i32,
    c32: &HashMap<ValId, i32>,
) -> Option<Vec<ValId>> {
    let pw_addrs = collect_pointwise_i32_addrs(blk, iv, buf_base, c32);
    let mut dsts = Vec::new();
    for op in &blk.ops {
        match op {
            IrOp::Load { dst, buf: Some(b), kind: MemKind::I32, addr, offset: 0 } if *b == target_buf => {
                if !pw_addrs.contains(addr) {
                    return None;
                }
                dsts.push(*dst);
            }
            IrOp::Load { buf: Some(b), .. } if *b == target_buf => return None,
            IrOp::Load { buf: None, .. } => return None,
            IrOp::Store { buf: Some(b), .. } if *b == target_buf => return None,
            IrOp::Store { buf: None, .. } | IrOp::Call { .. } => return None,
            IrOp::If { .. } | IrOp::For { .. } | IrOp::While { .. } => return None,
            _ => {}
        }
    }
    if dsts.is_empty() { None } else { Some(dsts) }
}

fn collect_pointwise_i32_addrs(
    blk: &IrBlock,
    iv: SlotId,
    buf_base: i32,
    outer_c32: &HashMap<ValId, i32>,
) -> HashSet<ValId> {
    let mut c32 = outer_c32.clone();
    let mut is_iv = HashSet::new();
    let mut is_iv_x4 = HashSet::new();
    let mut addrs = HashSet::new();
    for op in &blk.ops {
        match op {
            IrOp::ConstI32(d, c) => { c32.insert(*d, *c); }
            IrOp::SlotGet(d, s) if *s == iv => { is_iv.insert(*d); }
            IrOp::Binary(d, IrBinOp::Shl, a, b) if is_iv.contains(a) && c32.get(b) == Some(&2) => {
                is_iv_x4.insert(*d);
            }
            IrOp::Binary(d, IrBinOp::Mul, a, b)
                if (is_iv.contains(a) && c32.get(b) == Some(&4))
                    || (is_iv.contains(b) && c32.get(a) == Some(&4)) =>
            {
                is_iv_x4.insert(*d);
            }
            IrOp::Binary(d, IrBinOp::Add, a, b)
                if (is_iv_x4.contains(a) && c32.get(b) == Some(&buf_base))
                    || (is_iv_x4.contains(b) && c32.get(a) == Some(&buf_base)) =>
            {
                addrs.insert(*d);
            }
            _ => {}
        }
    }
    addrs
}

fn block_mentions_buf_or_call(ops: &[IrOp], target: BufId) -> bool {
    for op in ops {
        match op {
            IrOp::Load { buf: Some(b), .. } | IrOp::Store { buf: Some(b), .. } if *b == target => return true,
            IrOp::Load { buf: None, .. } | IrOp::Store { buf: None, .. } | IrOp::Call { .. } => return true,
            _ => {
                let mut hit = false;
                op.visit_subblocks(|sb| hit |= block_mentions_buf_or_call(&sb.ops, target));
                if hit {
                    return true;
                }
            }
        }
    }
    false
}

/// Recognizes 1D bounded-halo stencil loads `buf[iv + delta]` (`delta in {-1, 0, +1}`)
/// inside `blk`. Returns `Some(Vec<(load_dst, delta)>)` if EVERY access to `target_buf` is
/// an `I32` load at `buf_base + ((iv + delta) << 2)` (or `buf_base + (iv << 2) + 4*delta`).
fn find_stencil_halo_loads(
    blk: &IrBlock,
    iv: SlotId,
    target_buf: BufId,
    buf_base: i32,
    outer_c32: &HashMap<ValId, i32>,
) -> Option<Vec<(ValId, i32)>> {
    let mut c32 = outer_c32.clone();
    // Map ValId -> offset `d` if value represents `iv + d`
    let mut iv_off: HashMap<ValId, i32> = HashMap::new();
    // Map ValId -> byte offset `4*d` if value represents `(iv + d) * 4`
    let mut iv_x4_off: HashMap<ValId, i32> = HashMap::new();
    // Map ValId -> element delta `d` (`-1`, `0`, `+1`) if value is `buf_base + (iv + d) * 4`
    let mut addr_delta: HashMap<ValId, i32> = HashMap::new();

    for op in &blk.ops {
        match op {
            IrOp::ConstI32(d, c) => { c32.insert(*d, *c); }
            IrOp::SlotGet(d, s) if *s == iv => { iv_off.insert(*d, 0); }
            IrOp::Binary(d, IrBinOp::Add, a, b) => {
                if let (Some(&o), Some(&c)) = (iv_off.get(a), c32.get(b)) {
                    iv_off.insert(*d, o.wrapping_add(c));
                } else if let (Some(&o), Some(&c)) = (iv_off.get(b), c32.get(a)) {
                    iv_off.insert(*d, o.wrapping_add(c));
                } else if let (Some(&bo), Some(&c)) = (iv_x4_off.get(a), c32.get(b)) {
                    if c == buf_base {
                        addr_delta.insert(*d, bo / 4);
                    } else if let Some(diff) = c.checked_sub(buf_base) {
                        if diff % 4 == 0 {
                            if let Some(sum) = bo.checked_add(diff) {
                                addr_delta.insert(*d, sum / 4);
                            }
                        }
                    }
                } else if let (Some(&bo), Some(&c)) = (iv_x4_off.get(b), c32.get(a)) {
                    if c == buf_base {
                        addr_delta.insert(*d, bo / 4);
                    } else if let Some(diff) = c.checked_sub(buf_base) {
                        if diff % 4 == 0 {
                            if let Some(sum) = bo.checked_add(diff) {
                                addr_delta.insert(*d, sum / 4);
                            }
                        }
                    }
                } else if let (Some(&del), Some(&c)) = (addr_delta.get(a), c32.get(b)) {
                    if c % 4 == 0 {
                        if let Some(nd) = del.checked_add(c / 4) {
                            addr_delta.insert(*d, nd);
                        }
                    }
                } else if let (Some(&del), Some(&c)) = (addr_delta.get(b), c32.get(a)) {
                    if c % 4 == 0 {
                        if let Some(nd) = del.checked_add(c / 4) {
                            addr_delta.insert(*d, nd);
                        }
                    }
                }
            }
            IrOp::Binary(d, IrBinOp::Sub, a, b) => {
                if let (Some(&o), Some(&c)) = (iv_off.get(a), c32.get(b)) {
                    if let Some(no) = o.checked_sub(c) {
                        iv_off.insert(*d, no);
                    }
                } else if let (Some(&del), Some(&c)) = (addr_delta.get(a), c32.get(b)) {
                    if c % 4 == 0 {
                        if let Some(nd) = del.checked_sub(c / 4) {
                            addr_delta.insert(*d, nd);
                        }
                    }
                }
            }
            IrOp::Binary(d, IrBinOp::Shl, a, b) => {
                if let (Some(&o), Some(&2)) = (iv_off.get(a), c32.get(b)) {
                    iv_x4_off.insert(*d, o.wrapping_mul(4));
                }
            }
            IrOp::Binary(d, IrBinOp::Mul, a, b) => {
                if let (Some(&o), Some(&4)) = (iv_off.get(a), c32.get(b)) {
                    iv_x4_off.insert(*d, o.wrapping_mul(4));
                } else if let (Some(&o), Some(&4)) = (iv_off.get(b), c32.get(a)) {
                    iv_x4_off.insert(*d, o.wrapping_mul(4));
                }
            }
            _ => {}
        }
    }

    let mut loads = Vec::new();
    for op in &blk.ops {
        match op {
            IrOp::Load { dst, buf: Some(b), kind: MemKind::I32, addr, offset } if *b == target_buf => {
                if offset % 4 != 0 {
                    return None;
                }
                let &base_del = addr_delta.get(addr)?;
                let del = base_del.checked_add((*offset / 4) as i32)?;
                if !(-1..=1).contains(&del) {
                    return None;
                }
                loads.push((*dst, del));
            }
            IrOp::Load { buf: Some(b), .. } if *b == target_buf => return None,
            IrOp::Load { buf: None, .. } => return None,
            IrOp::Store { buf: Some(b), .. } if *b == target_buf => return None,
            IrOp::Store { buf: None, .. } | IrOp::Call { .. } => return None,
            IrOp::If { .. } | IrOp::For { .. } | IrOp::While { .. } => return None,
            _ => {}
        }
    }
    if loads.is_empty() { None } else { Some(loads) }
}

/// Clones `src_ops` with fresh `ValId`s in `f`, substituting any `SlotGet(iv)` with `iv_val`,
/// and returns `(cloned_ops, remapped_target_val)`.
fn clone_producer_with_iv(
    f: &mut IrFunc,
    src_ops: &[IrOp],
    iv: SlotId,
    iv_val: ValId,
    target_val: ValId,
) -> (Vec<IrOp>, ValId) {
    let mut vmap: HashMap<ValId, ValId> = HashMap::new();
    let mut out = Vec::with_capacity(src_ops.len());
    for op in src_ops {
        if let IrOp::SlotGet(d, s) = op {
            if *s == iv {
                vmap.insert(*d, iv_val);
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
            let ty = f.vals[old.0 as usize];
            let nv = f.fresh_val(ty);
            vmap.insert(old, nv);
            *d = nv;
        }
        out.push(c);
    }
    let remapped = vmap.get(&target_val).copied().unwrap_or(target_val);
    (out, remapped)
}

struct LoopEffects {
    reads_buf: HashSet<BufId>,
    writes_buf: HashSet<BufId>,
    reads_slot: HashSet<SlotId>,
    writes_slot: HashSet<SlotId>,
    has_side_control: bool,
}

fn analyze_loop_effects(blk: &IrBlock, skip_buf: BufId, iv: SlotId) -> LoopEffects {
    let mut eff = LoopEffects {
        reads_buf: HashSet::new(),
        writes_buf: HashSet::new(),
        reads_slot: HashSet::new(),
        writes_slot: HashSet::new(),
        has_side_control: false,
    };
    for op in &blk.ops {
        match op {
            IrOp::Load { buf: Some(b), .. } if *b != skip_buf => { eff.reads_buf.insert(*b); }
            IrOp::Load { buf: None, .. } | IrOp::Store { buf: None, .. } | IrOp::Call { .. } => {
                eff.has_side_control = true;
            }
            IrOp::Store { buf: Some(b), .. } if *b != skip_buf => { eff.writes_buf.insert(*b); }
            IrOp::SlotGet(_, s) if *s != iv => { eff.reads_slot.insert(*s); }
            IrOp::SlotSet(s, _) => {
                if *s == iv {
                    eff.has_side_control = true;
                } else {
                    eff.writes_slot.insert(*s);
                }
            }
            IrOp::Break
            | IrOp::Return(_)
            | IrOp::Trap
            | IrOp::Fwht8 { checked: true, .. }
            | IrOp::If { .. }
            | IrOp::For { .. }
            | IrOp::While { .. } => {
                eff.has_side_control = true;
            }
            _ => {}
        }
    }
    eff
}

/// Strict dependence check before fusing adjacent loops `b1 ; b2` across `scratch` buffer `bid`:
/// forbids control-flow exits/traps, iv mutations, cross-buffer WAR/RAW/WAW hazards, and
/// cross-slot data hazards. For 1D halo stencil fusion (`require_pure_prod`), additionally
/// requires `b1` to have zero side effects outside writing `bid` (so prologue evaluations are exact).
fn loops_safe_to_fuse(
    b1: &IrBlock,
    iv1: SlotId,
    b2: &IrBlock,
    iv2: SlotId,
    bid: BufId,
    require_pure_prod: bool,
) -> bool {
    let e1 = analyze_loop_effects(b1, bid, iv1);
    let e2 = analyze_loop_effects(b2, bid, iv2);
    if e1.has_side_control || e2.has_side_control {
        return false;
    }
    if require_pure_prod && (!e1.writes_buf.is_empty() || !e1.writes_slot.is_empty()) {
        return false;
    }
    // Cross-buffer RAW / WAR / WAW hazard checks
    if e1.writes_buf.iter().any(|b| e2.reads_buf.contains(b) || e2.writes_buf.contains(b)) {
        return false;
    }
    if e2.writes_buf.iter().any(|b| e1.reads_buf.contains(b)) {
        return false;
    }
    // Cross-slot RAW / WAR / WAW hazard checks
    if e1.writes_slot.iter().any(|s| e2.reads_slot.contains(s) || e2.writes_slot.contains(s)) {
        return false;
    }
    if e2.writes_slot.iter().any(|s| e1.reads_slot.contains(s)) {
        return false;
    }
    true
}

fn collect_all_mentioned_bufs(ops: &[IrOp], out: &mut HashSet<BufId>, num_bufs: usize) {
    for op in ops {
        match op {
            IrOp::Load { buf: Some(b), .. } | IrOp::Store { buf: Some(b), .. } => {
                out.insert(*b);
            }
            IrOp::Load { buf: None, .. } | IrOp::Store { buf: None, .. } | IrOp::Call { .. } => {
                for bi in 0..num_bufs {
                    out.insert(BufId(bi as u32));
                }
            }
            _ => {}
        }
        op.visit_subblocks(|sb| collect_all_mentioned_bufs(&sb.ops, out, num_bufs));
    }
}

fn fuse_scratch_block(
    f: &mut IrFunc,
    blk: IrBlock,
    buffers: &[IrBufMeta],
    c32: &HashMap<ValId, i32>,
    outer_live_bufs: &HashSet<BufId>,
    stats: &mut OptStats,
) -> IrBlock {
    let mut ops = blk.ops;
    let mut i = 0;
    while i < ops.len() {
        if !matches!(ops[i], IrOp::For { step: 1, .. }) {
            i += 1;
            continue;
        }
        // Skip side-effect-free constant defs emitted right before the next `For` loop
        let mut j = i + 1;
        while j < ops.len() && matches!(ops[j], IrOp::ConstI32(..) | IrOp::ConstI64(..) | IrOp::ConstV128(..)) {
            j += 1;
        }
        if j >= ops.len() {
            i += 1;
            continue;
        }
        let can_fuse_pw = match (&ops[i], &ops[j]) {
            (
                IrOp::For { iv: iv1, start: s1, end: e1, step: 1, body: b1, .. },
                IrOp::For { iv: iv2, start: s2, end: e2, step: 1, body: b2, .. },
            ) if same_const_or_val(*s1, *s2, c32)
                && same_const_or_val(*e1, *e2, c32)
                && count_block_ops(b1) + count_block_ops(b2) <= MAX_FUSED_NODES =>
            {
                let mut candidate: Option<(BufId, usize, ValId, Vec<ValId>)> = None;
                for (bi, bm) in buffers.iter().enumerate() {
                    if bm.segment != BufferSegment::Scratch || bm.elem_size != 4 {
                        continue;
                    }
                    let bid = BufId(bi as u32);
                    if outer_live_bufs.contains(&bid) || block_mentions_buf_or_call(&ops[j + 1..], bid) {
                        continue;
                    }
                    if !loops_safe_to_fuse(b1, *iv1, b2, *iv2, bid, false) {
                        continue;
                    }
                    if let Some((store_idx, stored_val)) =
                        find_pointwise_store(b1, *iv1, bid, bm.base as i32, c32)
                    {
                        if let Some(load_dsts) =
                            find_pointwise_loads(b2, *iv2, bid, bm.base as i32, c32)
                        {
                            candidate = Some((bid, store_idx, stored_val, load_dsts));
                            break;
                        }
                    }
                }
                candidate
            }
            _ => None,
        };

        if let Some((bid, store_idx, stored_val, load_dsts)) = can_fuse_pw {
            let l2 = ops.remove(j);
            let l1 = ops.remove(i);
            let (
                IrOp::For { iv: iv1, start: s1, end: e1, parallel: p1, unroll: u1, body: mut b1, .. },
                IrOp::For { iv: iv2, parallel: p2, body: mut b2, .. },
            ) = (l1, l2)
            else {
                unreachable!();
            };
            b1.ops.remove(store_idx);
            let load_set: HashSet<ValId> = load_dsts.into_iter().collect();
            let mut fused_ops = b1.ops;
            for mut op in b2.ops.drain(..) {
                if let IrOp::Load { dst, buf: Some(b), .. } = op {
                    if b == bid && load_set.contains(&dst) {
                        continue;
                    }
                }
                op.visit_slots_mut(|s| {
                    if *s == iv2 {
                        *s = iv1;
                    }
                });
                op.visit_uses_mut(|v| {
                    if load_set.contains(v) {
                        *v = stored_val;
                    }
                });
                fused_ops.push(op);
            }
            let insert_pos = j - 1;
            ops.insert(
                insert_pos,
                IrOp::For {
                    iv: iv1,
                    start: s1,
                    end: e1,
                    step: 1,
                    parallel: p1 && p2,
                    unroll: u1,
                    body: IrBlock { ops: fused_ops, result: None },
                },
            );
            stats.bufs_fused += 1;
            i = insert_pos;
            continue;
        }

        // Pattern 2: Bounded-halo 1D stencil fusion via 3-register shift-register pipeline!
        //   Producer: `for i in 0..N { tmp[i] = f(i); }`  (N >= 3 constant)
        //   Consumer: `for i in 1..(N-1) { out[i] = g(tmp[i-1], tmp[i], tmp[i+1]); }`
        let can_fuse_halo = match (&ops[i], &ops[j]) {
            (
                IrOp::For { iv: iv1, start: s1, end: e1, step: 1, body: b1, .. },
                IrOp::For { iv: iv2, start: s2, end: e2, step: 1, body: b2, .. },
            ) if c32.get(s1) == Some(&0)
                && c32.get(s2) == Some(&1)
                && c32.get(e1).is_some()
                && c32.get(e2).is_some()
                && c32[e1] >= 3
                && c32[e2] == c32[e1] - 1
                && (count_block_ops(b1) * 3 + count_block_ops(b2)) <= MAX_FUSED_NODES =>
            {
                let mut candidate: Option<(BufId, usize, ValId, Vec<(ValId, i32)>)> = None;
                for (bi, bm) in buffers.iter().enumerate() {
                    if bm.segment != BufferSegment::Scratch || bm.elem_size != 4 {
                        continue;
                    }
                    let bid = BufId(bi as u32);
                    if outer_live_bufs.contains(&bid) || block_mentions_buf_or_call(&ops[j + 1..], bid) {
                        continue;
                    }
                    if !loops_safe_to_fuse(b1, *iv1, b2, *iv2, bid, true) {
                        continue;
                    }
                    if let Some((store_idx, stored_val)) =
                        find_pointwise_store(b1, *iv1, bid, bm.base as i32, c32)
                    {
                        if let Some(halo_loads) =
                            find_stencil_halo_loads(b2, *iv2, bid, bm.base as i32, c32)
                        {
                            candidate = Some((bid, store_idx, stored_val, halo_loads));
                            break;
                        }
                    }
                }
                candidate
            }
            _ => None,
        };

        if let Some((bid, store_idx, stored_val, halo_loads)) = can_fuse_halo {
            let l2 = ops.remove(j);
            let l1 = ops.remove(i);
            let (
                IrOp::For { iv: iv1, body: mut b1, .. },
                IrOp::For { iv: iv2, start: s2, end: e2, unroll: u2, body: mut b2, .. },
            ) = (l1, l2)
            else {
                unreachable!();
            };
            // Drop the scratch store from producer body
            b1.ops.remove(store_idx);
            let prod_ops = b1.ops;

            // Allocate 2 persistent shift-register slots: `s_prev` (tmp[i-1]) and `s_cur` (tmp[i])
            let s_prev = f.fresh_slot(Ty::I32);
            let s_cur = f.fresh_slot(Ty::I32);

            // Prologue: compute `s_prev = f(0)` and `s_cur = f(1)` in registers!
            let mut prologue_ops = Vec::new();
            let c0 = f.fresh_val(Ty::I32);
            prologue_ops.push(IrOp::ConstI32(c0, 0));
            let (p0_ops, v0) = clone_producer_with_iv(f, &prod_ops, iv1, c0, stored_val);
            prologue_ops.extend(p0_ops);
            prologue_ops.push(IrOp::SlotSet(s_prev, v0));

            let c1 = f.fresh_val(Ty::I32);
            prologue_ops.push(IrOp::ConstI32(c1, 1));
            let (p1_ops, v1) = clone_producer_with_iv(f, &prod_ops, iv1, c1, stored_val);
            prologue_ops.extend(p1_ops);
            prologue_ops.push(IrOp::SlotSet(s_cur, v1));

            // Fused loop body for `iv2 in 1..(N-1)`:
            //   1. Compute `v_next = f(iv2 + 1)`
            //   2. Load `v_prev = s_prev`, `v_cur = s_cur`
            //   3. Run consumer `b2`, replacing halo loads `(-1, 0, +1)` with `(v_prev, v_cur, v_next)`
            //   4. Shift: `s_prev = v_cur; s_cur = v_next;`
            let mut fused_body_ops = Vec::new();
            let iv_now = f.fresh_val(Ty::I32);
            let one_v = f.fresh_val(Ty::I32);
            let iv_p1 = f.fresh_val(Ty::I32);
            fused_body_ops.push(IrOp::SlotGet(iv_now, iv2));
            fused_body_ops.push(IrOp::ConstI32(one_v, 1));
            fused_body_ops.push(IrOp::Binary(iv_p1, IrBinOp::Add, iv_now, one_v));
            let (pn_ops, v_next) = clone_producer_with_iv(f, &prod_ops, iv1, iv_p1, stored_val);
            fused_body_ops.extend(pn_ops);

            let v_prev = f.fresh_val(Ty::I32);
            let v_cur = f.fresh_val(Ty::I32);
            fused_body_ops.push(IrOp::SlotGet(v_prev, s_prev));
            fused_body_ops.push(IrOp::SlotGet(v_cur, s_cur));

            let load_map: HashMap<ValId, ValId> = halo_loads
                .into_iter()
                .map(|(dst, del)| {
                    let repl = match del {
                        -1 => v_prev,
                        0 => v_cur,
                        1 => v_next,
                        _ => unreachable!(),
                    };
                    (dst, repl)
                })
                .collect();

            for mut op in b2.ops.drain(..) {
                if let IrOp::Load { dst, buf: Some(b), .. } = op {
                    if b == bid && load_map.contains_key(&dst) {
                        continue;
                    }
                }
                op.visit_uses_mut(|u| {
                    if let Some(&repl) = load_map.get(u) {
                        *u = repl;
                    }
                });
                fused_body_ops.push(op);
            }
            fused_body_ops.push(IrOp::SlotSet(s_prev, v_cur));
            fused_body_ops.push(IrOp::SlotSet(s_cur, v_next));

            let insert_pos = j - 1;
            let fused_for = IrOp::For {
                iv: iv2,
                start: s2,
                end: e2,
                step: 1,
                parallel: false, // shift-register loop carries register state across iterations
                unroll: u2,
                body: IrBlock { ops: fused_body_ops, result: None },
            };
            let n_pro = prologue_ops.len();
            for (k, pop) in prologue_ops.into_iter().enumerate() {
                ops.insert(insert_pos + k, pop);
            }
            ops.insert(insert_pos + n_pro, fused_for);
            stats.bufs_fused += 1;
            i = insert_pos + n_pro;
            continue;
        }

        i += 1;
    }

    // Recurse into child blocks, propagating outer buffer liveness so inner fusion
    // NEVER deletes a `scratch` store still read after the enclosing If/For/While!
    let n_ops = ops.len();
    for idx in 0..n_ops {
        let mut child_live = outer_live_bufs.clone();
        collect_all_mentioned_bufs(&ops[idx + 1..], &mut child_live, buffers.len());
        match &mut ops[idx] {
            IrOp::If { then_blk, else_blk, .. } => {
                let tb = std::mem::take(then_blk);
                let eb = std::mem::take(else_blk);
                *then_blk = fuse_scratch_block(f, tb, buffers, c32, &child_live, stats);
                *else_blk = fuse_scratch_block(f, eb, buffers, c32, &child_live, stats);
            }
            IrOp::For { body, .. } => {
                collect_all_mentioned_bufs(&body.ops, &mut child_live, buffers.len());
                let bb = std::mem::take(body);
                *body = fuse_scratch_block(f, bb, buffers, c32, &child_live, stats);
            }
            IrOp::While { cond_blk, body, .. } => {
                collect_all_mentioned_bufs(&cond_blk.ops, &mut child_live, buffers.len());
                collect_all_mentioned_bufs(&body.ops, &mut child_live, buffers.len());
                let bb = std::mem::take(body);
                *body = fuse_scratch_block(f, bb, buffers, c32, &child_live, stats);
            }
            _ => {}
        }
    }
    IrBlock { ops, result: blk.result }
}

fn block_has_early_return(blk: &IrBlock) -> bool {
    for op in &blk.ops {
        if matches!(op, IrOp::Return(_)) {
            return true;
        }
        let mut hit = false;
        op.visit_subblocks(|sb| hit |= block_has_early_return(sb));
        if hit {
            return true;
        }
    }
    false
}

fn block_mutates_param(blk: &IrBlock, n_params: u32) -> bool {
    for op in &blk.ops {
        if let IrOp::SlotSet(s, _) = op {
            if s.0 < n_params {
                return true;
            }
        }
        let mut hit = false;
        op.visit_subblocks(|sb| hit |= block_mutates_param(sb, n_params));
        if hit {
            return true;
        }
    }
    false
}

// ============================================================================
// 3. Multi-Tick Temporal Fusion (`@fuse_ticks(K)`)
// ============================================================================

/// Synthesizes `fused_<name>` (and counted `fused_<name>_n(n: i32)` driver when `params` is empty
/// and `ret == Void`) for every function annotated with `@fuse_ticks(K)` (`2 <= K <= 8`),
/// unrolling `K` consecutive ticks into one SSA region under `MAX_FUSED_NODES = 4096`.
pub fn synthesize_fused_ticks(m: &mut IrModule, stats: &mut OptStats) -> Result<(), String> {
    let targets: Vec<(usize, u32)> = m
        .funcs
        .iter()
        .enumerate()
        .filter_map(|(i, f)| f.caps.fuse_ticks.map(|k| (i, k)))
        .collect();

    for (fi, k) in targets {
        let f = &m.funcs[fi];
        if !(2..=8).contains(&k) {
            return Err(format!("@fuse_ticks on fn '{}': K={} outside 2..=8", f.name, k));
        }
        let n_ops = count_block_ops(&f.body);
        if (n_ops.saturating_mul(k as usize)) > MAX_FUSED_NODES {
            // Fail closed: skip temporal fusion if unrolled size exceeds node budget
            continue;
        }
        let orig_name = f.name.clone();
        let fused_name = format!("fused_{}", orig_name);
        if m.fn_by_name(&fused_name).is_some() {
            return Err(format!("@fuse_ticks on fn '{}': synthesized name '{fused_name}' already exists", orig_name));
        }
        // Fail closed with a clear diagnostic if `f` has early `return` or mutates a parameter slot across ticks
        if block_has_early_return(&f.body) {
            return Err(format!(
                "@fuse_ticks on fn '{}': early `return` cannot be fused across {k} ticks",
                orig_name
            ));
        }
        if block_mutates_param(&f.body, f.params.len() as u32) {
            return Err(format!(
                "@fuse_ticks on fn '{}': mutating a parameter slot cannot be fused across {k} ticks",
                orig_name
            ));
        }
        let can_build_driver = f.params.is_empty() && f.ret == Ty::Void;
        let mut fused = IrFunc::new(
            fused_name,
            true,
            false,
            f.kind,
            f.params.clone(),
            f.ret,
        );
        let n_params = f.params.len() as u32;
        let mut all_ops = Vec::with_capacity(f.body.ops.len() * k as usize);
        let mut last_res = None;
        for _tick in 0..k {
            let vo = fused.vals.len() as u32;
            for &vt in &f.vals {
                fused.vals.push(vt);
            }
            let local_slot_base = fused.slots.len() as u32;
            for &st in &f.slots[f.params.len()..] {
                fused.slots.push(st);
            }
            let mut copy = f.body.clone();
            remap_tick_block(&mut copy, vo, n_params, local_slot_base);
            all_ops.extend(copy.ops);
            last_res = copy.result;
        }
        fused.body = IrBlock { ops: all_ops, result: last_res };
        let fused_fid = FnId(m.funcs.len() as u32);
        let orig_fid = FnId(fi as u32);
        m.funcs.push(fused);
        stats.ticks_fused += 1;

        // Synthesize counted `fused_<name>_n(n: i32)` driver:
        //   while rem >= K { fused_<name>(); rem -= K; }
        //   while rem >  0 { <name>();       rem -= 1; }
        if can_build_driver {
            let mut drv = IrFunc::new(
                format!("fused_{}_n", orig_name),
                true,
                false,
                FnKind::Normal,
                vec![Ty::I32],
                Ty::Void,
            );
            let rem_slot = SlotId(0); // param 0 (`n: i32`)
            // Loop 1: `while rem >= K`
            let r1 = drv.fresh_val(Ty::I32);
            let ck1 = drv.fresh_val(Ty::I32);
            let cond1 = drv.fresh_val(Ty::I32);
            let cond_blk1 = IrBlock {
                ops: vec![
                    IrOp::SlotGet(r1, rem_slot),
                    IrOp::ConstI32(ck1, k as i32),
                    IrOp::Binary(cond1, IrBinOp::GeS, r1, ck1),
                ],
                result: Some(cond1),
            };
            let r1b = drv.fresh_val(Ty::I32);
            let ck1b = drv.fresh_val(Ty::I32);
            let r1_next = drv.fresh_val(Ty::I32);
            let body1 = IrBlock {
                ops: vec![
                    IrOp::Call { dst: None, callee: fused_fid, args: vec![] },
                    IrOp::SlotGet(r1b, rem_slot),
                    IrOp::ConstI32(ck1b, k as i32),
                    IrOp::Binary(r1_next, IrBinOp::Sub, r1b, ck1b),
                    IrOp::SlotSet(rem_slot, r1_next),
                ],
                result: None,
            };

            // Loop 2: scalar remainder tail `while rem > 0`
            let r2 = drv.fresh_val(Ty::I32);
            let c0 = drv.fresh_val(Ty::I32);
            let cond2 = drv.fresh_val(Ty::I32);
            let cond_blk2 = IrBlock {
                ops: vec![
                    IrOp::SlotGet(r2, rem_slot),
                    IrOp::ConstI32(c0, 0),
                    IrOp::Binary(cond2, IrBinOp::GtS, r2, c0),
                ],
                result: Some(cond2),
            };
            let r2b = drv.fresh_val(Ty::I32);
            let c1 = drv.fresh_val(Ty::I32);
            let r2_next = drv.fresh_val(Ty::I32);
            let body2 = IrBlock {
                ops: vec![
                    IrOp::Call { dst: None, callee: orig_fid, args: vec![] },
                    IrOp::SlotGet(r2b, rem_slot),
                    IrOp::ConstI32(c1, 1),
                    IrOp::Binary(r2_next, IrBinOp::Sub, r2b, c1),
                    IrOp::SlotSet(rem_slot, r2_next),
                ],
                result: None,
            };

            drv.body = IrBlock {
                ops: vec![
                    IrOp::While { cond_blk: cond_blk1, cond_val: cond1, body: body1, unroll: None },
                    IrOp::While { cond_blk: cond_blk2, cond_val: cond2, body: body2, unroll: None },
                ],
                result: None,
            };
            m.funcs.push(drv);
        }
    }
    Ok(())
}

fn remap_tick_block(blk: &mut IrBlock, vo: u32, n_params: u32, local_slot_base: u32) {
    let map_slot = |s: &mut SlotId| {
        if s.0 >= n_params {
            s.0 = local_slot_base + (s.0 - n_params);
        }
    };
    for op in &mut blk.ops {
        if let Some(d) = op.def_val_mut() {
            d.0 += vo;
        }
        op.visit_uses_mut(|v| v.0 += vo);
        op.visit_slots_mut(map_slot);
        op.visit_subblocks_mut(|sb| remap_tick_block(sb, vo, n_params, local_slot_base));
    }
    if let Some(r) = &mut blk.result {
        r.0 += vo;
    }
}
