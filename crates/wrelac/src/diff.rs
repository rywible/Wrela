//! Forward-Mode Integer Dual-Number Automatic Differentiation (`wrelac/src/diff.rs`).
//!
//! For any function annotated with `@diff`, synthesizes `diff_<name>` directly on
//! `ir::IrModule` using exact integer / fixed-point dual arithmetic (`0 FP, 0 DIV, 0 imports`):
//!   - Parameters `(p0, p1, ...)` expand to `(p0, dp0, p1, dp1, ...)`
//!   - Returns the exact directional derivative `d_ret` (e.g. set `dp_k = 65536` for Q16 `∂f/∂p_k`,
//!     or `dp_k = 1` for integer polynomials)
//!   - Propagates primal + tangent pairs through `Add`, `Sub`, `Mul`, `QMul`, shifts, `Abs`,
//!     `MinS`, `MaxS`, `Clamp`, `Select`, `If`, `While`, and `For` loops!

use std::collections::HashMap;

use crate::ast::FnKind;
use crate::ir::*;

/// Synthesizes `diff_<name>` for every function listed in `diff_fn_names`.
pub fn synthesize_diff_funcs(m: &mut IrModule, diff_fn_names: &[String]) -> Result<(), String> {
    let mut new_funcs = Vec::new();
    for name in diff_fn_names {
        let Some(fid) = m.fn_by_name(name) else {
            continue;
        };
        let src = m.funcs[fid.0 as usize].clone();
        let df = synthesize_one_diff(&src)?;
        new_funcs.push(df);
    }
    m.funcs.extend(new_funcs);
    Ok(())
}

fn synthesize_one_diff(src: &IrFunc) -> Result<IrFunc, String> {
    if src.ret != Ty::I32 {
        return Err(format!("@diff function '{}' must return i32/fix16/q15/q12", src.name));
    }
    if src.params.iter().any(|&t| t != Ty::I32) {
        return Err(format!("@diff function '{}' parameters must be scalar i32/fixed-point", src.name));
    }

    let mut dparams = Vec::with_capacity(src.params.len() * 2);
    for _ in &src.params {
        dparams.push(Ty::I32); // primal
        dparams.push(Ty::I32); // tangent
    }
    let mut out = IrFunc::new(
        format!("diff_{}", src.name),
        src.exported,
        src.inline_hint,
        FnKind::Pure,
        dparams,
        Ty::I32,
    );

    // Map each source SlotId -> (primal SlotId, tangent SlotId)
    let mut slot_map: HashMap<SlotId, (SlotId, SlotId)> = HashMap::new();
    for pi in 0..src.params.len() {
        slot_map.insert(
            SlotId(pi as u32),
            (SlotId((pi * 2) as u32), SlotId((pi * 2 + 1) as u32)),
        );
    }
    for si in src.params.len()..src.slots.len() {
        let sty = src.slots[si];
        let p = out.fresh_slot(sty);
        let d = out.fresh_slot(sty);
        slot_map.insert(SlotId(si as u32), (p, d));
    }

    let mut val_map: HashMap<ValId, (ValId, ValId)> = HashMap::new();
    let body = diff_block(src, &src.body, &mut out, &slot_map, &mut val_map)?;
    out.body = body;
    Ok(out)
}

fn zero_i32(out: &mut IrFunc, ops: &mut Vec<IrOp>) -> ValId {
    let z = out.fresh_val(Ty::I32);
    ops.push(IrOp::ConstI32(z, 0));
    z
}

fn diff_block(
    src: &IrFunc,
    blk: &IrBlock,
    out: &mut IrFunc,
    slot_map: &HashMap<SlotId, (SlotId, SlotId)>,
    val_map: &mut HashMap<ValId, (ValId, ValId)>,
) -> Result<IrBlock, String> {
    let mut ops = Vec::new();
    for op in &blk.ops {
        match op {
            IrOp::ConstI32(d, c) => {
                let p = out.fresh_val(Ty::I32);
                let t = zero_i32(out, &mut ops);
                ops.push(IrOp::ConstI32(p, *c));
                val_map.insert(*d, (p, t));
            }
            IrOp::SlotGet(d, s) => {
                let &(ps, ds) = &slot_map[s];
                let vty = src.val_ty(*d);
                let p = out.fresh_val(vty);
                let t = out.fresh_val(vty);
                ops.push(IrOp::SlotGet(p, ps));
                ops.push(IrOp::SlotGet(t, ds));
                val_map.insert(*d, (p, t));
            }
            IrOp::SlotSet(s, v) => {
                let &(ps, ds) = &slot_map[s];
                let &(pv, dv) = &val_map[v];
                ops.push(IrOp::SlotSet(ps, pv));
                ops.push(IrOp::SlotSet(ds, dv));
            }
            IrOp::Unary(d, u, a) => {
                let &(pa, da) = &val_map[a];
                match u {
                    UnOp::Neg => {
                        let p = out.fresh_val(Ty::I32);
                        let t = out.fresh_val(Ty::I32);
                        ops.push(IrOp::Unary(p, UnOp::Neg, pa));
                        ops.push(IrOp::Unary(t, UnOp::Neg, da));
                        val_map.insert(*d, (p, t));
                    }
                    UnOp::Abs => {
                        let p = out.fresh_val(Ty::I32);
                        let z = zero_i32(out, &mut ops);
                        let cond = out.fresh_val(Ty::I32);
                        let nda = out.fresh_val(Ty::I32);
                        let t = out.fresh_val(Ty::I32);
                        ops.push(IrOp::Unary(p, UnOp::Abs, pa));
                        ops.push(IrOp::Binary(cond, IrBinOp::GeS, pa, z));
                        ops.push(IrOp::Unary(nda, UnOp::Neg, da));
                        ops.push(IrOp::Select { dst: t, cond, t_val: da, f_val: nda });
                        val_map.insert(*d, (p, t));
                    }
                    _ => return Err(format!("@diff: unsupported unary op {:?}", u)),
                }
            }
            IrOp::Binary(d, b, a, x) => {
                let &(pa, da) = &val_map[a];
                let &(pb, db) = &val_map[x];
                match b {
                    IrBinOp::Add | IrBinOp::Sub => {
                        let p = out.fresh_val(Ty::I32);
                        let t = out.fresh_val(Ty::I32);
                        ops.push(IrOp::Binary(p, *b, pa, pb));
                        ops.push(IrOp::Binary(t, *b, da, db));
                        val_map.insert(*d, (p, t));
                    }
                    IrBinOp::Mul => {
                        let p = out.fresh_val(Ty::I32);
                        let t1 = out.fresh_val(Ty::I32);
                        let t2 = out.fresh_val(Ty::I32);
                        let t = out.fresh_val(Ty::I32);
                        ops.push(IrOp::Binary(p, IrBinOp::Mul, pa, pb));
                        ops.push(IrOp::Binary(t1, IrBinOp::Mul, pa, db));
                        ops.push(IrOp::Binary(t2, IrBinOp::Mul, da, pb));
                        ops.push(IrOp::Binary(t, IrBinOp::Add, t1, t2));
                        val_map.insert(*d, (p, t));
                    }
                    IrBinOp::Shl | IrBinOp::ShrS => {
                        // Linear scaling by shift amount `pb`: d(a >> k) = da >> k
                        let p = out.fresh_val(Ty::I32);
                        let t = out.fresh_val(Ty::I32);
                        ops.push(IrOp::Binary(p, *b, pa, pb));
                        ops.push(IrOp::Binary(t, *b, da, pb));
                        val_map.insert(*d, (p, t));
                    }
                    IrBinOp::MinS => {
                        let p = out.fresh_val(Ty::I32);
                        let c = out.fresh_val(Ty::I32);
                        let t = out.fresh_val(Ty::I32);
                        ops.push(IrOp::Binary(p, IrBinOp::MinS, pa, pb));
                        ops.push(IrOp::Binary(c, IrBinOp::LeS, pa, pb));
                        ops.push(IrOp::Select { dst: t, cond: c, t_val: da, f_val: db });
                        val_map.insert(*d, (p, t));
                    }
                    IrBinOp::MaxS => {
                        let p = out.fresh_val(Ty::I32);
                        let c = out.fresh_val(Ty::I32);
                        let t = out.fresh_val(Ty::I32);
                        ops.push(IrOp::Binary(p, IrBinOp::MaxS, pa, pb));
                        ops.push(IrOp::Binary(c, IrBinOp::GeS, pa, pb));
                        ops.push(IrOp::Select { dst: t, cond: c, t_val: da, f_val: db });
                        val_map.insert(*d, (p, t));
                    }
                    IrBinOp::Eq | IrBinOp::Ne | IrBinOp::LtS | IrBinOp::LeS
                    | IrBinOp::GtS | IrBinOp::GeS => {
                        let p = out.fresh_val(Ty::I32);
                        let t = zero_i32(out, &mut ops);
                        ops.push(IrOp::Binary(p, *b, pa, pb));
                        val_map.insert(*d, (p, t));
                    }
                    _ => return Err(format!("@diff: unsupported binary op {:?}", b)),
                }
            }
            IrOp::QMul { dst, a, b, frac_bits } => {
                // Exact Q-fixed-point product rule: d(qmul(a, b, sh)) = qmul(a, db, sh) + qmul(da, b, sh)
                let &(pa, da) = &val_map[a];
                let &(pb, db) = &val_map[b];
                let p = out.fresh_val(Ty::I32);
                let t1 = out.fresh_val(Ty::I32);
                let t2 = out.fresh_val(Ty::I32);
                let t = out.fresh_val(Ty::I32);
                ops.push(IrOp::QMul { dst: p, a: pa, b: pb, frac_bits: *frac_bits });
                ops.push(IrOp::QMul { dst: t1, a: pa, b: db, frac_bits: *frac_bits });
                ops.push(IrOp::QMul { dst: t2, a: da, b: pb, frac_bits: *frac_bits });
                ops.push(IrOp::Binary(t, IrBinOp::Add, t1, t2));
                val_map.insert(*dst, (p, t));
            }
            IrOp::Fwht8 { dst, src, checked } => {
                let &(ps, ds) = &val_map[src];
                let p = out.fresh_val(Ty::V128);
                let t = out.fresh_val(Ty::V128);
                ops.push(IrOp::Fwht8 { dst: p, src: ps, checked: *checked });
                ops.push(IrOp::Fwht8 { dst: t, src: ds, checked: false });
                val_map.insert(*dst, (p, t));
            }
            IrOp::Select { dst, cond, t_val, f_val } => {
                let &(pc, _) = &val_map[cond];
                let &(pt, dt) = &val_map[t_val];
                let &(pf, df) = &val_map[f_val];
                let p = out.fresh_val(Ty::I32);
                let t = out.fresh_val(Ty::I32);
                ops.push(IrOp::Select { dst: p, cond: pc, t_val: pt, f_val: pf });
                ops.push(IrOp::Select { dst: t, cond: pc, t_val: dt, f_val: df });
                val_map.insert(*dst, (p, t));
            }
            IrOp::Clamp { dst, x, lo, hi } => {
                // Exact 2-step derivative of `min(max(x, lo), hi)` (sound even when `lo > hi`):
                let &(px, dx) = &val_map[x];
                let &(plo, dlo) = &val_map[lo];
                let &(phi, dhi) = &val_map[hi];
                let p = out.fresh_val(Ty::I32);
                let m = out.fresh_val(Ty::I32);
                let ge_lo = out.fresh_val(Ty::I32);
                let dm = out.fresh_val(Ty::I32);
                let le_hi = out.fresh_val(Ty::I32);
                let t = out.fresh_val(Ty::I32);
                ops.push(IrOp::Clamp { dst: p, x: px, lo: plo, hi: phi });
                ops.push(IrOp::Binary(m, IrBinOp::MaxS, px, plo));
                ops.push(IrOp::Binary(ge_lo, IrBinOp::GeS, px, plo));
                ops.push(IrOp::Select { dst: dm, cond: ge_lo, t_val: dx, f_val: dlo });
                ops.push(IrOp::Binary(le_hi, IrBinOp::LeS, m, phi));
                ops.push(IrOp::Select { dst: t, cond: le_hi, t_val: dm, f_val: dhi });
                val_map.insert(*dst, (p, t));
            }
            IrOp::If { dst, cond, then_blk, else_blk } => {
                let &(pc, _) = &val_map[cond];
                if let Some(d) = dst {
                    let ps = out.fresh_slot(Ty::I32);
                    let ds = out.fresh_slot(Ty::I32);
                    let mut vt = val_map.clone();
                    let mut tb = diff_block(src, then_blk, out, slot_map, &mut vt)?;
                    if let Some(tr) = then_blk.result {
                        let &(ptr, dtr) = &vt[&tr];
                        tb.ops.push(IrOp::SlotSet(ps, ptr));
                        tb.ops.push(IrOp::SlotSet(ds, dtr));
                    }
                    tb.result = None;
                    let mut ve = val_map.clone();
                    let mut eb = diff_block(src, else_blk, out, slot_map, &mut ve)?;
                    if let Some(er) = else_blk.result {
                        let &(per, der) = &ve[&er];
                        eb.ops.push(IrOp::SlotSet(ps, per));
                        eb.ops.push(IrOp::SlotSet(ds, der));
                    }
                    eb.result = None;
                    ops.push(IrOp::If { dst: None, cond: pc, then_blk: tb, else_blk: eb });
                    let pv = out.fresh_val(Ty::I32);
                    let dv = out.fresh_val(Ty::I32);
                    ops.push(IrOp::SlotGet(pv, ps));
                    ops.push(IrOp::SlotGet(dv, ds));
                    val_map.insert(*d, (pv, dv));
                } else {
                    let mut vt = val_map.clone();
                    let tb = diff_block(src, then_blk, out, slot_map, &mut vt)?;
                    let mut ve = val_map.clone();
                    let eb = diff_block(src, else_blk, out, slot_map, &mut ve)?;
                    ops.push(IrOp::If { dst: None, cond: pc, then_blk: tb, else_blk: eb });
                }
            }
            IrOp::For { iv, start, end, step, parallel, unroll, body } => {
                let &(piv, div) = &slot_map[iv];
                let &(pstart, _) = &val_map[start];
                let &(pend, _) = &val_map[end];
                let z = zero_i32(out, &mut ops);
                ops.push(IrOp::SlotSet(div, z));
                let mut vb = val_map.clone();
                let nb = diff_block(src, body, out, slot_map, &mut vb)?;
                ops.push(IrOp::For {
                    iv: piv,
                    start: pstart,
                    end: pend,
                    step: *step,
                    parallel: *parallel,
                    unroll: *unroll,
                    body: nb,
                });
            }
            IrOp::While { cond_blk, cond_val, body, unroll } => {
                let mut vc = val_map.clone();
                let cb = diff_block(src, cond_blk, out, slot_map, &mut vc)?;
                let &(pcv, _) = &vc[cond_val];
                let mut vb = vc;
                let nb = diff_block(src, body, out, slot_map, &mut vb)?;
                ops.push(IrOp::While { cond_blk: cb, cond_val: pcv, body: nb, unroll: *unroll });
            }
            IrOp::Break => ops.push(IrOp::Break),
            IrOp::Return(opt) => {
                let dv = opt.map(|v| val_map[&v].1);
                ops.push(IrOp::Return(dv));
            }
            IrOp::Trap => ops.push(IrOp::Trap),
            other => return Err(format!("@diff: unsupported IR op {:?}", other)),
        }
    }
    let result = blk.result.map(|v| val_map[&v].1);
    Ok(IrBlock { ops, result })
}

// ============================================================================
// Single-Step Interval Kernel Synthesis (`@bounds_fn` -> `bounds_<name>`)
// ============================================================================

/// Synthesizes `export fn bounds_<name>(lo0: i32, hi0: i32, ...) -> i64` for pure scalar
/// functions annotated `@bounds_fn` (supports straight-line ops, `select`, `if` hull joins,
/// and constant-bound `for` loops up to 64 steps).
/// Returns `(lo, hi)` packed into an `i64` (low 32 bits = conservative `lo`, high 32 bits = `hi`)
/// for 1-step CCD and 4-ray frustum pruning with zero RAM allocation.
pub fn synthesize_bounds_funcs(m: &mut IrModule) -> Result<(), String> {
    /// Converts exact `i64` interval `[lo64, hi64]` to sound `i32` interval:
    /// if `lo64 < i32::MIN || hi64 > i32::MAX` (wrapping overflow possible), widens to `[i32::MIN, i32::MAX]`.
    fn emit_i64_interval_to_i32(
        lo64: ValId,
        hi64: ValId,
        out: &mut IrFunc,
        ops: &mut Vec<IrOp>,
    ) -> (ValId, ValId) {
        let c_min64 = out.fresh_val(Ty::I64);
        let c_max64 = out.fresh_val(Ty::I64);
        let under = out.fresh_val(Ty::I32);
        let over = out.fresh_val(Ty::I32);
        let ovf = out.fresh_val(Ty::I32);
        let w_lo = out.fresh_val(Ty::I32);
        let w_hi = out.fresh_val(Ty::I32);
        let c_min32 = out.fresh_val(Ty::I32);
        let c_max32 = out.fresh_val(Ty::I32);
        let rl = out.fresh_val(Ty::I32);
        let rh = out.fresh_val(Ty::I32);
        ops.push(IrOp::ConstI64(c_min64, i32::MIN as i64));
        ops.push(IrOp::ConstI64(c_max64, i32::MAX as i64));
        ops.push(IrOp::Binary(under, IrBinOp::LtS, lo64, c_min64));
        ops.push(IrOp::Binary(over, IrBinOp::GtS, hi64, c_max64));
        ops.push(IrOp::Binary(ovf, IrBinOp::Or, under, over));
        ops.push(IrOp::Unary(w_lo, UnOp::I32WrapI64, lo64));
        ops.push(IrOp::Unary(w_hi, UnOp::I32WrapI64, hi64));
        ops.push(IrOp::ConstI32(c_min32, i32::MIN));
        ops.push(IrOp::ConstI32(c_max32, i32::MAX));
        ops.push(IrOp::Select { dst: rl, cond: ovf, t_val: c_min32, f_val: w_lo });
        ops.push(IrOp::Select { dst: rh, cond: ovf, t_val: c_max32, f_val: w_hi });
        (rl, rh)
    }

    fn emit_min_max_4_i64(
        c1: ValId,
        c2: ValId,
        c3: ValId,
        c4: ValId,
        out: &mut IrFunc,
        ops: &mut Vec<IrOp>,
    ) -> (ValId, ValId) {
        let m1 = out.fresh_val(Ty::I64);
        let m2 = out.fresh_val(Ty::I64);
        let lo = out.fresh_val(Ty::I64);
        let x1 = out.fresh_val(Ty::I64);
        let x2 = out.fresh_val(Ty::I64);
        let hi = out.fresh_val(Ty::I64);
        ops.push(IrOp::Binary(m1, IrBinOp::MinS, c1, c2));
        ops.push(IrOp::Binary(m2, IrBinOp::MinS, c3, c4));
        ops.push(IrOp::Binary(lo, IrBinOp::MinS, m1, m2));
        ops.push(IrOp::Binary(x1, IrBinOp::MaxS, c1, c2));
        ops.push(IrOp::Binary(x2, IrBinOp::MaxS, c3, c4));
        ops.push(IrOp::Binary(hi, IrBinOp::MaxS, x1, x2));
        (lo, hi)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_bounds_block(
        src_name: &str,
        blk: &IrBlock,
        out: &mut IrFunc,
        slot_iv: &mut HashMap<SlotId, (SlotId, SlotId)>,
        val_iv: &mut HashMap<ValId, (ValId, ValId)>,
        c32_map: &mut HashMap<ValId, i32>,
        ops: &mut Vec<IrOp>,
    ) -> Result<Option<(ValId, ValId)>, String> {
        for op in &blk.ops {
            match op {
                IrOp::ConstI32(d, c) => {
                    c32_map.insert(*d, *c);
                    let v = out.fresh_val(Ty::I32);
                    ops.push(IrOp::ConstI32(v, *c));
                    val_iv.insert(*d, (v, v));
                }
                IrOp::SlotGet(d, s) => {
                    let &(sl, sh) = &slot_iv[s];
                    let vl = out.fresh_val(Ty::I32);
                    let vh = out.fresh_val(Ty::I32);
                    ops.push(IrOp::SlotGet(vl, sl));
                    ops.push(IrOp::SlotGet(vh, sh));
                    val_iv.insert(*d, (vl, vh));
                }
                IrOp::SlotSet(s, v) => {
                    let &(sl, sh) = &slot_iv[s];
                    let &(vl, vh) = &val_iv[v];
                    ops.push(IrOp::SlotSet(sl, vl));
                    ops.push(IrOp::SlotSet(sh, vh));
                }
                IrOp::Unary(d, UnOp::Neg, a) => {
                    let &(al, ah) = &val_iv[a];
                    let al64 = out.fresh_val(Ty::I64);
                    let ah64 = out.fresh_val(Ty::I64);
                    let l64 = out.fresh_val(Ty::I64);
                    let h64 = out.fresh_val(Ty::I64);
                    ops.push(IrOp::Unary(al64, UnOp::I64ExtendI32S, al));
                    ops.push(IrOp::Unary(ah64, UnOp::I64ExtendI32S, ah));
                    ops.push(IrOp::Unary(l64, UnOp::Neg, ah64));
                    ops.push(IrOp::Unary(h64, UnOp::Neg, al64));
                    let (rl, rh) = emit_i64_interval_to_i32(l64, h64, out, ops);
                    val_iv.insert(*d, (rl, rh));
                }
                IrOp::Unary(d, UnOp::Abs, a) => {
                    let &(al, ah) = &val_iv[a];
                    let al64 = out.fresh_val(Ty::I64);
                    let ah64 = out.fresh_val(Ty::I64);
                    let z64 = out.fresh_val(Ty::I64);
                    let a1 = out.fresh_val(Ty::I64);
                    let a2 = out.fresh_val(Ty::I64);
                    let h64 = out.fresh_val(Ty::I64);
                    let nah64 = out.fresh_val(Ty::I64);
                    let neg_hi = out.fresh_val(Ty::I32);
                    let pos_lo = out.fresh_val(Ty::I32);
                    let t1 = out.fresh_val(Ty::I64);
                    let l64 = out.fresh_val(Ty::I64);
                    ops.push(IrOp::Unary(al64, UnOp::I64ExtendI32S, al));
                    ops.push(IrOp::Unary(ah64, UnOp::I64ExtendI32S, ah));
                    ops.push(IrOp::ConstI64(z64, 0));
                    ops.push(IrOp::Unary(a1, UnOp::Abs, al64));
                    ops.push(IrOp::Unary(a2, UnOp::Abs, ah64));
                    ops.push(IrOp::Binary(h64, IrBinOp::MaxS, a1, a2));
                    ops.push(IrOp::Unary(nah64, UnOp::Neg, ah64));
                    ops.push(IrOp::Binary(neg_hi, IrBinOp::LeS, ah64, z64));
                    ops.push(IrOp::Select { dst: t1, cond: neg_hi, t_val: nah64, f_val: z64 });
                    ops.push(IrOp::Binary(pos_lo, IrBinOp::GeS, al64, z64));
                    ops.push(IrOp::Select { dst: l64, cond: pos_lo, t_val: al64, f_val: t1 });
                    let (rl, rh) = emit_i64_interval_to_i32(l64, h64, out, ops);
                    val_iv.insert(*d, (rl, rh));
                }
                IrOp::Binary(d, bop, a, b) => {
                    let &(al, ah) = &val_iv[a];
                    let &(bl, bh) = &val_iv[b];
                    let (rl, rh) = match bop {
                        IrBinOp::Add => {
                            let al64 = out.fresh_val(Ty::I64);
                            let ah64 = out.fresh_val(Ty::I64);
                            let bl64 = out.fresh_val(Ty::I64);
                            let bh64 = out.fresh_val(Ty::I64);
                            let l64 = out.fresh_val(Ty::I64);
                            let h64 = out.fresh_val(Ty::I64);
                            ops.push(IrOp::Unary(al64, UnOp::I64ExtendI32S, al));
                            ops.push(IrOp::Unary(ah64, UnOp::I64ExtendI32S, ah));
                            ops.push(IrOp::Unary(bl64, UnOp::I64ExtendI32S, bl));
                            ops.push(IrOp::Unary(bh64, UnOp::I64ExtendI32S, bh));
                            ops.push(IrOp::Binary(l64, IrBinOp::Add, al64, bl64));
                            ops.push(IrOp::Binary(h64, IrBinOp::Add, ah64, bh64));
                            emit_i64_interval_to_i32(l64, h64, out, ops)
                        }
                        IrBinOp::SatAdd => {
                            let l = out.fresh_val(Ty::I32);
                            let h = out.fresh_val(Ty::I32);
                            ops.push(IrOp::Binary(l, IrBinOp::SatAdd, al, bl));
                            ops.push(IrOp::Binary(h, IrBinOp::SatAdd, ah, bh));
                            (l, h)
                        }
                        IrBinOp::Sub => {
                            let al64 = out.fresh_val(Ty::I64);
                            let ah64 = out.fresh_val(Ty::I64);
                            let bl64 = out.fresh_val(Ty::I64);
                            let bh64 = out.fresh_val(Ty::I64);
                            let l64 = out.fresh_val(Ty::I64);
                            let h64 = out.fresh_val(Ty::I64);
                            ops.push(IrOp::Unary(al64, UnOp::I64ExtendI32S, al));
                            ops.push(IrOp::Unary(ah64, UnOp::I64ExtendI32S, ah));
                            ops.push(IrOp::Unary(bl64, UnOp::I64ExtendI32S, bl));
                            ops.push(IrOp::Unary(bh64, UnOp::I64ExtendI32S, bh));
                            ops.push(IrOp::Binary(l64, IrBinOp::Sub, al64, bh64));
                            ops.push(IrOp::Binary(h64, IrBinOp::Sub, ah64, bl64));
                            emit_i64_interval_to_i32(l64, h64, out, ops)
                        }
                        IrBinOp::SatSub => {
                            let l = out.fresh_val(Ty::I32);
                            let h = out.fresh_val(Ty::I32);
                            ops.push(IrOp::Binary(l, IrBinOp::SatSub, al, bh));
                            ops.push(IrOp::Binary(h, IrBinOp::SatSub, ah, bl));
                            (l, h)
                        }
                        IrBinOp::MinS => {
                            let l = out.fresh_val(Ty::I32);
                            let h = out.fresh_val(Ty::I32);
                            ops.push(IrOp::Binary(l, IrBinOp::MinS, al, bl));
                            ops.push(IrOp::Binary(h, IrBinOp::MinS, ah, bh));
                            (l, h)
                        }
                        IrBinOp::MaxS => {
                            let l = out.fresh_val(Ty::I32);
                            let h = out.fresh_val(Ty::I32);
                            ops.push(IrOp::Binary(l, IrBinOp::MaxS, al, bl));
                            ops.push(IrOp::Binary(h, IrBinOp::MaxS, ah, bh));
                            (l, h)
                        }
                        IrBinOp::ShrS if c32_map.contains_key(b) => {
                            let l = out.fresh_val(Ty::I32);
                            let h = out.fresh_val(Ty::I32);
                            ops.push(IrOp::Binary(l, IrBinOp::ShrS, al, bl));
                            ops.push(IrOp::Binary(h, IrBinOp::ShrS, ah, bl));
                            (l, h)
                        }
                        IrBinOp::Shl if c32_map.contains_key(b) => {
                            let k = (c32_map[b] & 31) as i64;
                            let al64 = out.fresh_val(Ty::I64);
                            let ah64 = out.fresh_val(Ty::I64);
                            let ck = out.fresh_val(Ty::I64);
                            let l64 = out.fresh_val(Ty::I64);
                            let h64 = out.fresh_val(Ty::I64);
                            ops.push(IrOp::Unary(al64, UnOp::I64ExtendI32S, al));
                            ops.push(IrOp::Unary(ah64, UnOp::I64ExtendI32S, ah));
                            ops.push(IrOp::ConstI64(ck, k));
                            ops.push(IrOp::Binary(l64, IrBinOp::Shl, al64, ck));
                            ops.push(IrOp::Binary(h64, IrBinOp::Shl, ah64, ck));
                            emit_i64_interval_to_i32(l64, h64, out, ops)
                        }
                        IrBinOp::Mul => {
                            let al64 = out.fresh_val(Ty::I64);
                            let ah64 = out.fresh_val(Ty::I64);
                            let bl64 = out.fresh_val(Ty::I64);
                            let bh64 = out.fresh_val(Ty::I64);
                            let c1 = out.fresh_val(Ty::I64);
                            let c2 = out.fresh_val(Ty::I64);
                            let c3 = out.fresh_val(Ty::I64);
                            let c4 = out.fresh_val(Ty::I64);
                            ops.push(IrOp::Unary(al64, UnOp::I64ExtendI32S, al));
                            ops.push(IrOp::Unary(ah64, UnOp::I64ExtendI32S, ah));
                            ops.push(IrOp::Unary(bl64, UnOp::I64ExtendI32S, bl));
                            ops.push(IrOp::Unary(bh64, UnOp::I64ExtendI32S, bh));
                            ops.push(IrOp::Binary(c1, IrBinOp::Mul, al64, bl64));
                            ops.push(IrOp::Binary(c2, IrBinOp::Mul, al64, bh64));
                            ops.push(IrOp::Binary(c3, IrBinOp::Mul, ah64, bl64));
                            ops.push(IrOp::Binary(c4, IrBinOp::Mul, ah64, bh64));
                            let (l64, h64) = emit_min_max_4_i64(c1, c2, c3, c4, out, ops);
                            emit_i64_interval_to_i32(l64, h64, out, ops)
                        }
                        IrBinOp::Eq | IrBinOp::Ne | IrBinOp::LtS | IrBinOp::LeS | IrBinOp::GtS | IrBinOp::GeS => {
                            // Boolean interval conservatively lies in [0, 1]
                            let l = out.fresh_val(Ty::I32);
                            let h = out.fresh_val(Ty::I32);
                            ops.push(IrOp::ConstI32(l, 0));
                            ops.push(IrOp::ConstI32(h, 1));
                            (l, h)
                        }
                        other => return Err(format!("@bounds_fn '{src_name}': unsupported op {other:?}")),
                    };
                    val_iv.insert(*d, (rl, rh));
                }
                IrOp::QMul { dst, a, b, frac_bits } => {
                    let &(al, ah) = &val_iv[a];
                    let &(bl, bh) = &val_iv[b];
                    let al64 = out.fresh_val(Ty::I64);
                    let ah64 = out.fresh_val(Ty::I64);
                    let bl64 = out.fresh_val(Ty::I64);
                    let bh64 = out.fresh_val(Ty::I64);
                    let csh = out.fresh_val(Ty::I64);
                    let p1 = out.fresh_val(Ty::I64);
                    let p2 = out.fresh_val(Ty::I64);
                    let p3 = out.fresh_val(Ty::I64);
                    let p4 = out.fresh_val(Ty::I64);
                    let c1 = out.fresh_val(Ty::I64);
                    let c2 = out.fresh_val(Ty::I64);
                    let c3 = out.fresh_val(Ty::I64);
                    let c4 = out.fresh_val(Ty::I64);
                    ops.push(IrOp::Unary(al64, UnOp::I64ExtendI32S, al));
                    ops.push(IrOp::Unary(ah64, UnOp::I64ExtendI32S, ah));
                    ops.push(IrOp::Unary(bl64, UnOp::I64ExtendI32S, bl));
                    ops.push(IrOp::Unary(bh64, UnOp::I64ExtendI32S, bh));
                    ops.push(IrOp::ConstI64(csh, *frac_bits as i64));
                    ops.push(IrOp::Binary(p1, IrBinOp::Mul, al64, bl64));
                    ops.push(IrOp::Binary(p2, IrBinOp::Mul, al64, bh64));
                    ops.push(IrOp::Binary(p3, IrBinOp::Mul, ah64, bl64));
                    ops.push(IrOp::Binary(p4, IrBinOp::Mul, ah64, bh64));
                    ops.push(IrOp::Binary(c1, IrBinOp::ShrS, p1, csh));
                    ops.push(IrOp::Binary(c2, IrBinOp::ShrS, p2, csh));
                    ops.push(IrOp::Binary(c3, IrBinOp::ShrS, p3, csh));
                    ops.push(IrOp::Binary(c4, IrBinOp::ShrS, p4, csh));
                    let (l64, h64) = emit_min_max_4_i64(c1, c2, c3, c4, out, ops);
                    let (l, h) = emit_i64_interval_to_i32(l64, h64, out, ops);
                    val_iv.insert(*dst, (l, h));
                }
                IrOp::Select { dst, t_val, f_val, .. } => {
                    // Conservative hull over both branches: [min(tl, fl), max(th, fh)]
                    let &(tl, th) = &val_iv[t_val];
                    let &(fl, fh) = &val_iv[f_val];
                    let l = out.fresh_val(Ty::I32);
                    let h = out.fresh_val(Ty::I32);
                    ops.push(IrOp::Binary(l, IrBinOp::MinS, tl, fl));
                    ops.push(IrOp::Binary(h, IrBinOp::MaxS, th, fh));
                    val_iv.insert(*dst, (l, h));
                }
                IrOp::Clamp { dst, x, lo, hi } => {
                    // `clamp(x, lo, hi) = min(max(x, lo), hi)` is monotone in all 3 arguments:
                    //   l = clamp(xl, ll, hl),  h = clamp(xh, lh, hh)
                    let &(xl, xh) = &val_iv[x];
                    let &(ll, lh) = &val_iv[lo];
                    let &(hl, hh) = &val_iv[hi];
                    let l = out.fresh_val(Ty::I32);
                    let h = out.fresh_val(Ty::I32);
                    ops.push(IrOp::Clamp { dst: l, x: xl, lo: ll, hi: hl });
                    ops.push(IrOp::Clamp { dst: h, x: xh, lo: lh, hi: hh });
                    val_iv.insert(*dst, (l, h));
                }
                IrOp::If { dst, then_blk, else_blk, .. } => {
                    // Sound conservative interval join across both branches:
                    // snapshot all slots, evaluate `then_blk` into shadow slots, evaluate `else_blk`
                    // into shadow slots, and merge every slot via [min(t_lo, e_lo), max(t_hi, e_hi)]!
                    let slot_keys: Vec<SlotId> = slot_iv.keys().copied().collect();
                    let mut then_slots = HashMap::new();
                    let mut else_slots = HashMap::new();
                    for &sk in &slot_keys {
                        let &(ol, oh) = &slot_iv[&sk];
                        let (tl, th) = (out.fresh_slot(Ty::I32), out.fresh_slot(Ty::I32));
                        let (el, eh) = (out.fresh_slot(Ty::I32), out.fresh_slot(Ty::I32));
                        let vl = out.fresh_val(Ty::I32);
                        let vh = out.fresh_val(Ty::I32);
                        ops.push(IrOp::SlotGet(vl, ol));
                        ops.push(IrOp::SlotGet(vh, oh));
                        ops.push(IrOp::SlotSet(tl, vl));
                        ops.push(IrOp::SlotSet(th, vh));
                        ops.push(IrOp::SlotSet(el, vl));
                        ops.push(IrOp::SlotSet(eh, vh));
                        then_slots.insert(sk, (tl, th));
                        else_slots.insert(sk, (el, eh));
                    }
                    let t_res = lower_bounds_block(src_name, then_blk, out, &mut then_slots, val_iv, c32_map, ops)?;
                    let e_res = lower_bounds_block(src_name, else_blk, out, &mut else_slots, val_iv, c32_map, ops)?;
                    for &sk in &slot_keys {
                        let &(ol, oh) = &slot_iv[&sk];
                        let &(tl, th) = &then_slots[&sk];
                        let &(el, eh) = &else_slots[&sk];
                        let vtl = out.fresh_val(Ty::I32);
                        let vth = out.fresh_val(Ty::I32);
                        let vel = out.fresh_val(Ty::I32);
                        let veh = out.fresh_val(Ty::I32);
                        let jl = out.fresh_val(Ty::I32);
                        let jh = out.fresh_val(Ty::I32);
                        ops.push(IrOp::SlotGet(vtl, tl));
                        ops.push(IrOp::SlotGet(vth, th));
                        ops.push(IrOp::SlotGet(vel, el));
                        ops.push(IrOp::SlotGet(veh, eh));
                        ops.push(IrOp::Binary(jl, IrBinOp::MinS, vtl, vel));
                        ops.push(IrOp::Binary(jh, IrBinOp::MaxS, vth, veh));
                        ops.push(IrOp::SlotSet(ol, jl));
                        ops.push(IrOp::SlotSet(oh, jh));
                    }
                    if let Some(d) = dst {
                        let (Some((tl, th)), Some((el, eh))) = (t_res, e_res) else {
                            return Err(format!("@bounds_fn '{src_name}': value-producing `if` missing branch result"));
                        };
                        let jl = out.fresh_val(Ty::I32);
                        let jh = out.fresh_val(Ty::I32);
                        ops.push(IrOp::Binary(jl, IrBinOp::MinS, tl, el));
                        ops.push(IrOp::Binary(jh, IrBinOp::MaxS, th, eh));
                        val_iv.insert(*d, (jl, jh));
                    }
                }
                IrOp::For { iv, start, end, step, body, .. } => {
                    let (Some(&s_c), Some(&e_c)) = (c32_map.get(start), c32_map.get(end)) else {
                        return Err(format!("@bounds_fn '{src_name}': `for` loop bounds must be constant"));
                    };
                    if *step <= 0 {
                        return Err(format!("@bounds_fn '{src_name}': non-positive `for` step"));
                    }
                    let mut cur = s_c;
                    let mut iters = 0usize;
                    while cur < e_c {
                        iters += 1;
                        if iters > 64 {
                            return Err(format!("@bounds_fn '{src_name}': `for` loop exceeds 64-step unroll limit"));
                        }
                        let &(ivl, ivh) = &slot_iv[iv];
                        let cv = out.fresh_val(Ty::I32);
                        ops.push(IrOp::ConstI32(cv, cur));
                        ops.push(IrOp::SlotSet(ivl, cv));
                        ops.push(IrOp::SlotSet(ivh, cv));
                        lower_bounds_block(src_name, body, out, slot_iv, val_iv, c32_map, ops)?;
                        match cur.checked_add(*step) {
                            Some(nxt) => cur = nxt,
                            None => break,
                        }
                    }
                }
                other => return Err(format!("@bounds_fn '{src_name}': unsupported IR op {other:?}")),
            }
        }
        Ok(blk.result.and_then(|r| val_iv.get(&r).copied()))
    }

    let targets: Vec<usize> = m
        .funcs
        .iter()
        .enumerate()
        .filter(|(_, f)| f.caps.bounds_fn)
        .map(|(i, _)| i)
        .collect();
    for fi in targets {
        let src = m.funcs[fi].clone();
        if src.ret != Ty::I32 || src.params.iter().any(|&t| t != Ty::I32) {
            return Err(format!("@bounds_fn '{}': requires scalar i32 params and i32 return", src.name));
        }
        let n_params = src.params.len();
        let mut out = IrFunc::new(
            format!("bounds_{}", src.name),
            true,
            false,
            FnKind::Pure,
            vec![Ty::I32; n_params * 2],
            Ty::I64,
        );
        let mut slot_iv: HashMap<SlotId, (SlotId, SlotId)> = HashMap::new();
        for i in 0..n_params {
            slot_iv.insert(SlotId(i as u32), (SlotId((2 * i) as u32), SlotId((2 * i + 1) as u32)));
        }
        for i in n_params..src.slots.len() {
            let sl = out.fresh_slot(Ty::I32);
            let sh = out.fresh_slot(Ty::I32);
            slot_iv.insert(SlotId(i as u32), (sl, sh));
        }
        let mut val_iv: HashMap<ValId, (ValId, ValId)> = HashMap::new();
        let mut ops = Vec::new();
        let mut c32_map: HashMap<ValId, i32> = HashMap::new();

        let res_iv = lower_bounds_block(&src.name, &src.body, &mut out, &mut slot_iv, &mut val_iv, &mut c32_map, &mut ops)?
            .ok_or_else(|| format!("@bounds_fn '{}': missing return value", src.name))?;
        let (rl, rh) = res_iv;
        // Pack `(rl, rh)` into i64: `(i64(u32(rl)) | (i64(rh) << 32))`
        let lo64 = out.fresh_val(Ty::I64);
        let hi64 = out.fresh_val(Ty::I64);
        let c32 = out.fresh_val(Ty::I64);
        let hi_sh = out.fresh_val(Ty::I64);
        let packed = out.fresh_val(Ty::I64);
        ops.push(IrOp::Unary(lo64, UnOp::I64ExtendI32U, rl));
        ops.push(IrOp::Unary(hi64, UnOp::I64ExtendI32S, rh));
        ops.push(IrOp::ConstI64(c32, 32));
        ops.push(IrOp::Binary(hi_sh, IrBinOp::Shl, hi64, c32));
        ops.push(IrOp::Binary(packed, IrBinOp::Or, lo64, hi_sh));
        out.body = IrBlock { ops, result: Some(packed) };
        m.funcs.push(out);
    }
    Ok(())
}

// ============================================================================
// Reverse-Mode `i64` (Q32) Adjoint Synthesis (`@adjoint` -> `adjoint_<name>`)
// ============================================================================

/// Synthesizes `export fn adjoint_<name>(p0: i32, ..., p_{n-1}: i32, param_idx: i32) -> i32`
/// for pure scalar Q16 functions annotated `@adjoint` (supports straight-line ops, `select`,
/// `if` branches via branch-predicated reverse propagation, and constant-bound `for` loops
/// unrolled up to 64 steps).
/// Accumulates all backward adjoints in **`i64` (`Q32`)** with exact split-word `QMul`
/// arithmetic `((adj >> k) * x) + (((adj & mask) * x) >> k)` so even tiny gradients
/// `< 65536` suffer **zero underflow**, shifting down once (`>> 16`) at return.
pub fn synthesize_adjoint_funcs(m: &mut IrModule) -> Result<(), String> {
    enum AdjTrace {
        Op(IrOp),
        Branch {
            cond: ValId,
            dst: Option<ValId>,
            then_res: Option<ValId>,
            else_res: Option<ValId>,
            then_trace: Vec<AdjTrace>,
            else_trace: Vec<AdjTrace>,
        },
    }

    #[allow(clippy::too_many_arguments)]
    fn build_fwd_block(
        src: &IrFunc,
        blk: &IrBlock,
        in_branch: bool,
        out: &mut IrFunc,
        slot_remap: &HashMap<SlotId, SlotId>,
        val_remap: &mut HashMap<ValId, ValId>,
        c32_map: &mut HashMap<ValId, i32>,
        all_primal_vals: &mut Vec<ValId>,
        primal_slots: &mut HashMap<ValId, SlotId>,
        ops: &mut Vec<IrOp>,
    ) -> Result<(Vec<AdjTrace>, Option<ValId>), String> {
        let mut trace = Vec::new();
        for op in &blk.ops {
            match op {
                IrOp::If { dst, cond, then_blk, else_blk } => {
                    let n_cond = val_remap[cond];
                    let mut t_ops = Vec::new();
                    let mut e_ops = Vec::new();
                    let mut t_val_remap = val_remap.clone();
                    let mut e_val_remap = val_remap.clone();
                    let mut t_c32 = c32_map.clone();
                    let mut e_c32 = c32_map.clone();
                    let (t_trace, t_res) = build_fwd_block(
                        src, then_blk, true, out, slot_remap, &mut t_val_remap, &mut t_c32, all_primal_vals, primal_slots, &mut t_ops,
                    )?;
                    let (e_trace, e_res) = build_fwd_block(
                        src, else_blk, true, out, slot_remap, &mut e_val_remap, &mut e_c32, all_primal_vals, primal_slots, &mut e_ops,
                    )?;
                    let n_dst = dst.map(|d| {
                        let nd = out.fresh_val(src.val_ty(d));
                        val_remap.insert(d, nd);
                        all_primal_vals.push(nd);
                        nd
                    });
                    ops.push(IrOp::If {
                        dst: n_dst,
                        cond: n_cond,
                        then_blk: IrBlock { ops: t_ops, result: t_res },
                        else_blk: IrBlock { ops: e_ops, result: e_res },
                    });
                    if in_branch {
                        if let Some(nd) = n_dst {
                            let ps = out.fresh_slot(out.val_ty(nd));
                            ops.push(IrOp::SlotSet(ps, nd));
                            primal_slots.insert(nd, ps);
                        }
                    }
                    trace.push(AdjTrace::Branch {
                        cond: n_cond,
                        dst: n_dst,
                        then_res: t_res,
                        else_res: e_res,
                        then_trace: t_trace,
                        else_trace: e_trace,
                    });
                }
                IrOp::For { iv, start, end, step, body, .. } => {
                    let (Some(&s_c), Some(&e_c)) = (c32_map.get(start), c32_map.get(end)) else {
                        return Err(format!("@adjoint '{}': `for` loop bounds must be constant", src.name));
                    };
                    if *step <= 0 {
                        return Err(format!("@adjoint '{}': non-positive `for` step", src.name));
                    }
                    let mut cur = s_c;
                    let mut iters = 0usize;
                    while cur < e_c {
                        iters += 1;
                        if iters > 64 {
                            return Err(format!("@adjoint '{}': `for` loop exceeds 64-step unroll limit", src.name));
                        }
                        let cv = out.fresh_val(Ty::I32);
                        all_primal_vals.push(cv);
                        let set_iv = IrOp::SlotSet(slot_remap[iv], cv);
                        ops.push(IrOp::ConstI32(cv, cur));
                        if in_branch {
                            let ps = out.fresh_slot(Ty::I32);
                            ops.push(IrOp::SlotSet(ps, cv));
                            primal_slots.insert(cv, ps);
                        }
                        ops.push(set_iv.clone());
                        trace.push(AdjTrace::Op(IrOp::ConstI32(cv, cur)));
                        trace.push(AdjTrace::Op(set_iv));
                        let (bt, _) = build_fwd_block(
                            src, body, in_branch, out, slot_remap, val_remap, c32_map, all_primal_vals, primal_slots, ops,
                        )?;
                        trace.extend(bt);
                        match cur.checked_add(*step) {
                            Some(nxt) => cur = nxt,
                            None => break,
                        }
                    }
                }
                IrOp::While { .. } | IrOp::Return(_) | IrOp::Break | IrOp::Trap => {
                    return Err(format!("@adjoint '{}': unsupported control-flow op {:?}", src.name, op));
                }
                other => {
                    if let IrOp::ConstI32(d, c) = other {
                        c32_map.insert(*d, *c);
                    }
                    let mut cloned = other.clone();
                    cloned.visit_uses_mut(|u| *u = val_remap[u]);
                    cloned.visit_slots_mut(|s| *s = slot_remap[s]);
                    let mut def_nd = None;
                    if let Some(d) = other.def_val() {
                        let nd = out.fresh_val(src.val_ty(d));
                        *cloned.def_val_mut().unwrap() = nd;
                        val_remap.insert(d, nd);
                        all_primal_vals.push(nd);
                        def_nd = Some(nd);
                    }
                    ops.push(cloned.clone());
                    if in_branch {
                        if let Some(nd) = def_nd {
                            let ps = out.fresh_slot(out.val_ty(nd));
                            ops.push(IrOp::SlotSet(ps, nd));
                            primal_slots.insert(nd, ps);
                        }
                    }
                    trace.push(AdjTrace::Op(cloned));
                }
            }
        }
        let res = blk.result.map(|r| val_remap[&r]);
        Ok((trace, res))
    }

    fn read_primal(v: ValId, primal_slots: &HashMap<ValId, SlotId>, out: &mut IrFunc, ops: &mut Vec<IrOp>) -> ValId {
        if let Some(&ps) = primal_slots.get(&v) {
            let tmp = out.fresh_val(out.val_ty(v));
            ops.push(IrOp::SlotGet(tmp, ps));
            tmp
        } else {
            v
        }
    }

    fn emit_add_adj(target_slot: SlotId, delta: ValId, out: &mut IrFunc, ops: &mut Vec<IrOp>) {
        let cur = out.fresh_val(Ty::I64);
        let sum = out.fresh_val(Ty::I64);
        ops.push(IrOp::SlotGet(cur, target_slot));
        ops.push(IrOp::Binary(sum, IrBinOp::Add, cur, delta));
        ops.push(IrOp::SlotSet(target_slot, sum));
    }

    /// Exact split-word Q32*Q16 -> Q32 product:
    ///   `(g * x64) >> frac_bits == ((g >> frac_bits) * x64) + (((g & ((1 << frac_bits) - 1)) * x64) >> frac_bits)`
    /// Eliminates both `i64` overflow AND underflow on tiny gradients `|g| < (1 << frac_bits)`!
    fn emit_split_qmul_adj(
        g: ValId,
        x64: ValId,
        frac_bits: u8,
        out: &mut IrFunc,
        ops: &mut Vec<IrOp>,
    ) -> ValId {
        let sh64 = out.fresh_val(Ty::I64);
        let mask64 = out.fresh_val(Ty::I64);
        let g_hi = out.fresh_val(Ty::I64);
        let g_lo = out.fresh_val(Ty::I64);
        let p_hi = out.fresh_val(Ty::I64);
        let p_lo = out.fresh_val(Ty::I64);
        let p_lo_sh = out.fresh_val(Ty::I64);
        let total = out.fresh_val(Ty::I64);
        ops.push(IrOp::ConstI64(sh64, frac_bits as i64));
        ops.push(IrOp::ConstI64(mask64, (1i64 << frac_bits) - 1));
        ops.push(IrOp::Binary(g_hi, IrBinOp::ShrS, g, sh64));
        ops.push(IrOp::Binary(g_lo, IrBinOp::And, g, mask64));
        ops.push(IrOp::Binary(p_hi, IrBinOp::Mul, g_hi, x64));
        ops.push(IrOp::Binary(p_lo, IrBinOp::Mul, g_lo, x64));
        ops.push(IrOp::Binary(p_lo_sh, IrBinOp::ShrS, p_lo, sh64));
        ops.push(IrOp::Binary(total, IrBinOp::Add, p_hi, p_lo_sh));
        total
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_rev_trace(
        src_name: &str,
        trace: &[AdjTrace],
        out: &mut IrFunc,
        adj_val: &HashMap<ValId, SlotId>,
        adj_slot: &HashMap<SlotId, SlotId>,
        primal_slots: &HashMap<ValId, SlotId>,
        z64: ValId,
        ops: &mut Vec<IrOp>,
    ) -> Result<(), String> {
        for item in trace.iter().rev() {
            match item {
                AdjTrace::Branch { cond, dst, then_res, else_res, then_trace, else_trace } => {
                    let cond_v = read_primal(*cond, primal_slots, out, ops);
                    let mut t_ops = Vec::new();
                    let mut e_ops = Vec::new();
                    if let Some(d) = dst {
                        if let Some(tr) = then_res {
                            let g = out.fresh_val(Ty::I64);
                            t_ops.push(IrOp::SlotGet(g, adj_val[d]));
                            emit_add_adj(adj_val[tr], g, out, &mut t_ops);
                        }
                        if let Some(er) = else_res {
                            let g = out.fresh_val(Ty::I64);
                            e_ops.push(IrOp::SlotGet(g, adj_val[d]));
                            emit_add_adj(adj_val[er], g, out, &mut e_ops);
                        }
                    }
                    emit_rev_trace(src_name, then_trace, out, adj_val, adj_slot, primal_slots, z64, &mut t_ops)?;
                    emit_rev_trace(src_name, else_trace, out, adj_val, adj_slot, primal_slots, z64, &mut e_ops)?;
                    ops.push(IrOp::If {
                        dst: None,
                        cond: cond_v,
                        then_blk: IrBlock { ops: t_ops, result: None },
                        else_blk: IrBlock { ops: e_ops, result: None },
                    });
                }
                AdjTrace::Op(op) => match op {
                    IrOp::ConstI32(..) => {}
                    IrOp::SlotGet(d, s) => {
                        let g = out.fresh_val(Ty::I64);
                        ops.push(IrOp::SlotGet(g, adj_val[d]));
                        if let Some(&aslot) = adj_slot.get(s) {
                            emit_add_adj(aslot, g, out, ops);
                        }
                    }
                    IrOp::SlotSet(s, v) => {
                        if let Some(&aslot) = adj_slot.get(s) {
                            let g = out.fresh_val(Ty::I64);
                            ops.push(IrOp::SlotGet(g, aslot));
                            emit_add_adj(adj_val[v], g, out, ops);
                            ops.push(IrOp::SlotSet(aslot, z64));
                        }
                    }
                    IrOp::Unary(d, UnOp::Neg, a) => {
                        let g = out.fresh_val(Ty::I64);
                        let ng = out.fresh_val(Ty::I64);
                        ops.push(IrOp::SlotGet(g, adj_val[d]));
                        ops.push(IrOp::Unary(ng, UnOp::Neg, g));
                        emit_add_adj(adj_val[a], ng, out, ops);
                    }
                    IrOp::Unary(d, UnOp::Abs, a) => {
                        let av = read_primal(*a, primal_slots, out, ops);
                        let g = out.fresh_val(Ty::I64);
                        let ng = out.fresh_val(Ty::I64);
                        let z32 = zero_i32(out, ops);
                        let is_neg = out.fresh_val(Ty::I32);
                        let dg = out.fresh_val(Ty::I64);
                        ops.push(IrOp::SlotGet(g, adj_val[d]));
                        ops.push(IrOp::Unary(ng, UnOp::Neg, g));
                        ops.push(IrOp::Binary(is_neg, IrBinOp::LtS, av, z32));
                        ops.push(IrOp::Select { dst: dg, cond: is_neg, t_val: ng, f_val: g });
                        emit_add_adj(adj_val[a], dg, out, ops);
                    }
                    IrOp::Binary(d, IrBinOp::Add, a, b) => {
                        let g = out.fresh_val(Ty::I64);
                        ops.push(IrOp::SlotGet(g, adj_val[d]));
                        emit_add_adj(adj_val[a], g, out, ops);
                        emit_add_adj(adj_val[b], g, out, ops);
                    }
                    IrOp::Binary(d, IrBinOp::SatAdd, a, b) => {
                        let av = read_primal(*a, primal_slots, out, ops);
                        let bv = read_primal(*b, primal_slots, out, ops);
                        let dv = read_primal(*d, primal_slots, out, ops);
                        let g = out.fresh_val(Ty::I64);
                        let a64 = out.fresh_val(Ty::I64);
                        let b64 = out.fresh_val(Ty::I64);
                        let sum64 = out.fresh_val(Ty::I64);
                        let res64 = out.fresh_val(Ty::I64);
                        let not_sat = out.fresh_val(Ty::I32);
                        let geff = out.fresh_val(Ty::I64);
                        ops.push(IrOp::SlotGet(g, adj_val[d]));
                        ops.push(IrOp::Unary(a64, UnOp::I64ExtendI32S, av));
                        ops.push(IrOp::Unary(b64, UnOp::I64ExtendI32S, bv));
                        ops.push(IrOp::Binary(sum64, IrBinOp::Add, a64, b64));
                        ops.push(IrOp::Unary(res64, UnOp::I64ExtendI32S, dv));
                        ops.push(IrOp::Binary(not_sat, IrBinOp::Eq, sum64, res64));
                        ops.push(IrOp::Select { dst: geff, cond: not_sat, t_val: g, f_val: z64 });
                        emit_add_adj(adj_val[a], geff, out, ops);
                        emit_add_adj(adj_val[b], geff, out, ops);
                    }
                    IrOp::Binary(d, IrBinOp::Sub, a, b) => {
                        let g = out.fresh_val(Ty::I64);
                        let ng = out.fresh_val(Ty::I64);
                        ops.push(IrOp::SlotGet(g, adj_val[d]));
                        ops.push(IrOp::Unary(ng, UnOp::Neg, g));
                        emit_add_adj(adj_val[a], g, out, ops);
                        emit_add_adj(adj_val[b], ng, out, ops);
                    }
                    IrOp::Binary(d, IrBinOp::SatSub, a, b) => {
                        let av = read_primal(*a, primal_slots, out, ops);
                        let bv = read_primal(*b, primal_slots, out, ops);
                        let dv = read_primal(*d, primal_slots, out, ops);
                        let g = out.fresh_val(Ty::I64);
                        let a64 = out.fresh_val(Ty::I64);
                        let b64 = out.fresh_val(Ty::I64);
                        let diff64 = out.fresh_val(Ty::I64);
                        let res64 = out.fresh_val(Ty::I64);
                        let not_sat = out.fresh_val(Ty::I32);
                        let geff = out.fresh_val(Ty::I64);
                        let ngeff = out.fresh_val(Ty::I64);
                        ops.push(IrOp::SlotGet(g, adj_val[d]));
                        ops.push(IrOp::Unary(a64, UnOp::I64ExtendI32S, av));
                        ops.push(IrOp::Unary(b64, UnOp::I64ExtendI32S, bv));
                        ops.push(IrOp::Binary(diff64, IrBinOp::Sub, a64, b64));
                        ops.push(IrOp::Unary(res64, UnOp::I64ExtendI32S, dv));
                        ops.push(IrOp::Binary(not_sat, IrBinOp::Eq, diff64, res64));
                        ops.push(IrOp::Select { dst: geff, cond: not_sat, t_val: g, f_val: z64 });
                        ops.push(IrOp::Unary(ngeff, UnOp::Neg, geff));
                        emit_add_adj(adj_val[a], geff, out, ops);
                        emit_add_adj(adj_val[b], ngeff, out, ops);
                    }
                    IrOp::Binary(d, IrBinOp::Mul, a, b) => {
                        let av = read_primal(*a, primal_slots, out, ops);
                        let bv = read_primal(*b, primal_slots, out, ops);
                        let g = out.fresh_val(Ty::I64);
                        let a64 = out.fresh_val(Ty::I64);
                        let b64 = out.fresh_val(Ty::I64);
                        let da = out.fresh_val(Ty::I64);
                        let db = out.fresh_val(Ty::I64);
                        ops.push(IrOp::SlotGet(g, adj_val[d]));
                        ops.push(IrOp::Unary(a64, UnOp::I64ExtendI32S, av));
                        ops.push(IrOp::Unary(b64, UnOp::I64ExtendI32S, bv));
                        ops.push(IrOp::Binary(da, IrBinOp::Mul, g, b64));
                        ops.push(IrOp::Binary(db, IrBinOp::Mul, g, a64));
                        emit_add_adj(adj_val[a], da, out, ops);
                        emit_add_adj(adj_val[b], db, out, ops);
                    }
                    IrOp::Binary(d, IrBinOp::ShrS, a, sh) => {
                        let shv = read_primal(*sh, primal_slots, out, ops);
                        let g = out.fresh_val(Ty::I64);
                        let c31 = out.fresh_val(Ty::I32);
                        let shm = out.fresh_val(Ty::I32);
                        let sh64 = out.fresh_val(Ty::I64);
                        let gs = out.fresh_val(Ty::I64);
                        ops.push(IrOp::SlotGet(g, adj_val[d]));
                        ops.push(IrOp::ConstI32(c31, 31));
                        ops.push(IrOp::Binary(shm, IrBinOp::And, shv, c31));
                        ops.push(IrOp::Unary(sh64, UnOp::I64ExtendI32U, shm));
                        ops.push(IrOp::Binary(gs, IrBinOp::ShrS, g, sh64));
                        emit_add_adj(adj_val[a], gs, out, ops);
                    }
                    IrOp::Binary(d, IrBinOp::Shl, a, sh) => {
                        let shv = read_primal(*sh, primal_slots, out, ops);
                        let g = out.fresh_val(Ty::I64);
                        let c31 = out.fresh_val(Ty::I32);
                        let shm = out.fresh_val(Ty::I32);
                        let sh64 = out.fresh_val(Ty::I64);
                        let gs = out.fresh_val(Ty::I64);
                        ops.push(IrOp::SlotGet(g, adj_val[d]));
                        ops.push(IrOp::ConstI32(c31, 31));
                        ops.push(IrOp::Binary(shm, IrBinOp::And, shv, c31));
                        ops.push(IrOp::Unary(sh64, UnOp::I64ExtendI32U, shm));
                        ops.push(IrOp::Binary(gs, IrBinOp::Shl, g, sh64));
                        emit_add_adj(adj_val[a], gs, out, ops);
                    }
                    IrOp::Binary(d, IrBinOp::MinS | IrBinOp::MaxS, a, b) => {
                        let av = read_primal(*a, primal_slots, out, ops);
                        let bv = read_primal(*b, primal_slots, out, ops);
                        let g = out.fresh_val(Ty::I64);
                        let cmp = out.fresh_val(Ty::I32);
                        let ga = out.fresh_val(Ty::I64);
                        let gb = out.fresh_val(Ty::I64);
                        let cop = if matches!(op, IrOp::Binary(_, IrBinOp::MinS, ..)) {
                            IrBinOp::LeS
                        } else {
                            IrBinOp::GeS
                        };
                        ops.push(IrOp::SlotGet(g, adj_val[d]));
                        ops.push(IrOp::Binary(cmp, cop, av, bv));
                        ops.push(IrOp::Select { dst: ga, cond: cmp, t_val: g, f_val: z64 });
                        ops.push(IrOp::Select { dst: gb, cond: cmp, t_val: z64, f_val: g });
                        emit_add_adj(adj_val[a], ga, out, ops);
                        emit_add_adj(adj_val[b], gb, out, ops);
                    }
                    IrOp::Binary(_, IrBinOp::Eq | IrBinOp::Ne | IrBinOp::LtS | IrBinOp::LeS | IrBinOp::GtS | IrBinOp::GeS, ..) => {}
                    IrOp::QMul { dst, a, b, frac_bits } => {
                        let av = read_primal(*a, primal_slots, out, ops);
                        let bv = read_primal(*b, primal_slots, out, ops);
                        let g = out.fresh_val(Ty::I64);
                        let a64 = out.fresh_val(Ty::I64);
                        let b64 = out.fresh_val(Ty::I64);
                        ops.push(IrOp::SlotGet(g, adj_val[dst]));
                        ops.push(IrOp::Unary(a64, UnOp::I64ExtendI32S, av));
                        ops.push(IrOp::Unary(b64, UnOp::I64ExtendI32S, bv));
                        let da = emit_split_qmul_adj(g, b64, *frac_bits, out, ops);
                        let db = emit_split_qmul_adj(g, a64, *frac_bits, out, ops);
                        emit_add_adj(adj_val[a], da, out, ops);
                        emit_add_adj(adj_val[b], db, out, ops);
                    }
                    IrOp::Select { dst, cond, t_val, f_val } => {
                        let cond_v = read_primal(*cond, primal_slots, out, ops);
                        let g = out.fresh_val(Ty::I64);
                        let gt = out.fresh_val(Ty::I64);
                        let gf = out.fresh_val(Ty::I64);
                        ops.push(IrOp::SlotGet(g, adj_val[dst]));
                        ops.push(IrOp::Select { dst: gt, cond: cond_v, t_val: g, f_val: z64 });
                        ops.push(IrOp::Select { dst: gf, cond: cond_v, t_val: z64, f_val: g });
                        emit_add_adj(adj_val[t_val], gt, out, ops);
                        emit_add_adj(adj_val[f_val], gf, out, ops);
                    }
                    IrOp::Clamp { dst, x, lo, hi } => {
                        // Exact 2-step adjoint of `m = max(x, lo); y = min(m, hi)` (exact even when `lo > hi`):
                        let xv = read_primal(*x, primal_slots, out, ops);
                        let lov = read_primal(*lo, primal_slots, out, ops);
                        let hiv = read_primal(*hi, primal_slots, out, ops);
                        let g = out.fresh_val(Ty::I64);
                        let m = out.fresh_val(Ty::I32);
                        let take_m = out.fresh_val(Ty::I32);
                        let gm = out.fresh_val(Ty::I64);
                        let ghi = out.fresh_val(Ty::I64);
                        let take_x = out.fresh_val(Ty::I32);
                        let gx = out.fresh_val(Ty::I64);
                        let glo = out.fresh_val(Ty::I64);
                        ops.push(IrOp::SlotGet(g, adj_val[dst]));
                        ops.push(IrOp::Binary(m, IrBinOp::MaxS, xv, lov));
                        ops.push(IrOp::Binary(take_m, IrBinOp::LeS, m, hiv));
                        ops.push(IrOp::Select { dst: gm, cond: take_m, t_val: g, f_val: z64 });
                        ops.push(IrOp::Select { dst: ghi, cond: take_m, t_val: z64, f_val: g });
                        ops.push(IrOp::Binary(take_x, IrBinOp::GeS, xv, lov));
                        ops.push(IrOp::Select { dst: gx, cond: take_x, t_val: gm, f_val: z64 });
                        ops.push(IrOp::Select { dst: glo, cond: take_x, t_val: z64, f_val: gm });
                        emit_add_adj(adj_val[x], gx, out, ops);
                        emit_add_adj(adj_val[lo], glo, out, ops);
                        emit_add_adj(adj_val[hi], ghi, out, ops);
                    }
                    other => return Err(format!("@adjoint '{src_name}': unsupported IR op {other:?}")),
                },
            }
        }
        Ok(())
    }

    let targets: Vec<usize> = m
        .funcs
        .iter()
        .enumerate()
        .filter(|(_, f)| f.caps.adjoint)
        .map(|(i, _)| i)
        .collect();
    for fi in targets {
        let src = m.funcs[fi].clone();
        if src.ret != Ty::I32 || src.params.iter().any(|&t| t != Ty::I32) {
            return Err(format!("@adjoint '{}': requires scalar i32 params and i32 return", src.name));
        }
        let n_params = src.params.len();
        let mut params = src.params.clone();
        params.push(Ty::I32); // `param_idx` selector
        let mut out = IrFunc::new(
            format!("adjoint_{}", src.name),
            true,
            false,
            FnKind::Pure,
            params,
            Ty::I32,
        );
        let sel_slot = SlotId(n_params as u32);
        let mut slot_remap: HashMap<SlotId, SlotId> = HashMap::new();
        for i in 0..n_params {
            slot_remap.insert(SlotId(i as u32), SlotId(i as u32));
        }
        for i in n_params..src.slots.len() {
            let ns = out.fresh_slot(src.slots[i]);
            slot_remap.insert(SlotId(i as u32), ns);
        }

        // 1. Forward pass (unrolling constant-bound `For` loops and recording structured `If` branches)
        let mut val_remap: HashMap<ValId, ValId> = HashMap::new();
        let mut c32_map: HashMap<ValId, i32> = HashMap::new();
        let mut all_primal_vals: Vec<ValId> = Vec::new();
        let mut primal_slots: HashMap<ValId, SlotId> = HashMap::new();
        let mut ops: Vec<IrOp> = Vec::new();
        let (fwd_trace, fwd_res_opt) = build_fwd_block(
            &src, &src.body, false, &mut out, &slot_remap, &mut val_remap, &mut c32_map, &mut all_primal_vals, &mut primal_slots, &mut ops,
        )?;
        let fwd_res = fwd_res_opt.ok_or_else(|| format!("@adjoint '{}': missing return", src.name))?;

        // 2. Allocate `i64` (Q32) adjoint accumulators for every primal ValId & SlotId
        let mut adj_val: HashMap<ValId, SlotId> = HashMap::new();
        let z64 = out.fresh_val(Ty::I64);
        ops.push(IrOp::ConstI64(z64, 0));
        for &nv in &all_primal_vals {
            let s = out.fresh_slot(Ty::I64);
            ops.push(IrOp::SlotSet(s, z64));
            adj_val.insert(nv, s);
        }
        let mut adj_slot: HashMap<SlotId, SlotId> = HashMap::new();
        for i in 0..out.slots.len() {
            if i < n_params || slot_remap.values().any(|s| s.0 as usize == i) {
                let s = out.fresh_slot(Ty::I64);
                ops.push(IrOp::SlotSet(s, z64));
                adj_slot.insert(SlotId(i as u32), s);
            }
        }
        let seed_q32 = out.fresh_val(Ty::I64);
        ops.push(IrOp::ConstI64(seed_q32, 1i64 << 32));
        ops.push(IrOp::SlotSet(adj_val[&fwd_res], seed_q32));

        // 3. Structured reverse sweep (exact LIFO + branch-predicated If)
        emit_rev_trace(&src.name, &fwd_trace, &mut out, &adj_val, &adj_slot, &primal_slots, z64, &mut ops)?;

        // 4. Select requested parameter's Q32 adjoint and shift down once (`>> 16`) to Q16 `i32`
        let p_sel = out.fresh_val(Ty::I32);
        ops.push(IrOp::SlotGet(p_sel, sel_slot));
        let mut chosen = z64;
        for i in 0..n_params {
            let ci = out.fresh_val(Ty::I32);
            let eq = out.fresh_val(Ty::I32);
            let gi = out.fresh_val(Ty::I64);
            let nxt = out.fresh_val(Ty::I64);
            ops.push(IrOp::ConstI32(ci, i as i32));
            ops.push(IrOp::Binary(eq, IrBinOp::Eq, p_sel, ci));
            ops.push(IrOp::SlotGet(gi, adj_slot[&SlotId(i as u32)]));
            ops.push(IrOp::Select { dst: nxt, cond: eq, t_val: gi, f_val: chosen });
            chosen = nxt;
        }
        let c16 = out.fresh_val(Ty::I64);
        let q16_64 = out.fresh_val(Ty::I64);
        let ret_v = out.fresh_val(Ty::I32);
        ops.push(IrOp::ConstI64(c16, 16));
        ops.push(IrOp::Binary(q16_64, IrBinOp::ShrS, chosen, c16));
        ops.push(IrOp::Unary(ret_v, UnOp::I32WrapI64, q16_64));
        out.body = IrBlock { ops, result: Some(ret_v) };
        m.funcs.push(out);
    }
    Ok(())
}
