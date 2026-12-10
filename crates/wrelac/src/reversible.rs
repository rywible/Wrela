//! Janus-Style `@reversible` Validation & Exact Inverse Synthesis (`wrelac/src/reversible.rs`).

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::layout::{eval_const, mod_inv_u32, mod_inv_u64, BufferLayout, StructLayout};

fn expr_eq_syntactic(a: &Expr, b: &Expr) -> bool {
    match (a, b) {
        (Expr::Int(x), Expr::Int(y)) => x == y,
        (Expr::Var(x), Expr::Var(y)) => x == y,
        (Expr::Index(b1, i1), Expr::Index(b2, i2)) => expr_eq_syntactic(b1, b2) && expr_eq_syntactic(i1, i2),
        (Expr::Field(b1, f1), Expr::Field(b2, f2)) => f1 == f2 && expr_eq_syntactic(b1, b2),
        _ => false,
    }
}

fn extract_place_info<'a>(e: &'a Expr) -> Option<(String, Vec<&'a Expr>, Option<&'a str>)> {
    match e {
        Expr::Var(nm) => Some((nm.clone(), vec![], None)),
        Expr::Field(base, fname) => {
            let (root, indices, _) = extract_place_info(base)?;
            Some((root, indices, Some(fname.as_str())))
        }
        Expr::Index(base, idx) => {
            let (root, mut indices, field) = extract_place_info(base)?;
            indices.push(idx.as_ref());
            Some((root, indices, field))
        }
        _ => None,
    }
}

/// Conservative sound aliasing test between two memory/scalar places in `@reversible` functions.
fn places_may_alias(p1: &Expr, p2: &Expr, consts: &HashMap<String, (Type, i64)>) -> bool {
    if expr_eq_syntactic(p1, p2) {
        return true;
    }
    let (Some((r1, idx1, f1)), Some((r2, idx2, f2))) =
        (extract_place_info(p1), extract_place_info(p2))
    else {
        return false;
    };
    if r1 != r2 {
        return false;
    }
    if let (Some(fa), Some(fb)) = (f1, f2) {
        if fa != fb {
            return false;
        }
    }
    for (i1, i2) in idx1.iter().zip(idx2.iter()) {
        if let (Ok(c1), Ok(c2)) = (eval_const(i1, consts), eval_const(i2, consts)) {
            if c1 != c2 {
                return false;
            }
        }
    }
    true
}

fn block_may_alias_place(
    blk: &Block,
    target: &Expr,
    consts: &HashMap<String, (Type, i64)>,
) -> bool {
    for st in &blk.stmts {
        let aliased = match st {
            Stmt::Let { expr, .. } => expr_may_alias_place(expr, target, consts),
            Stmt::Assign { name, expr } => {
                places_may_alias(&Expr::Var(name.clone()), target, consts)
                    || expr_may_alias_place(expr, target, consts)
            }
            Stmt::AssignPlace { target: t, expr } => {
                expr_may_alias_place(t, target, consts) || expr_may_alias_place(expr, target, consts)
            }
            Stmt::RevOp { target: t, rhs, .. } => {
                expr_may_alias_place(t, target, consts) || expr_may_alias_place(rhs, target, consts)
            }
            Stmt::Swap { a, b } => {
                expr_may_alias_place(a, target, consts) || expr_may_alias_place(b, target, consts)
            }
            Stmt::ExprStmt(e) => expr_may_alias_place(e, target, consts),
            Stmt::Return(opt) => opt.as_ref().map_or(false, |e| expr_may_alias_place(e, target, consts)),
            Stmt::If { cond, then_blk, else_blk } => {
                expr_may_alias_place(cond, target, consts)
                    || block_may_alias_place(then_blk, target, consts)
                    || else_blk.as_ref().map_or(false, |eb| block_may_alias_place(eb, target, consts))
            }
            Stmt::For { start, end, body, .. } => {
                expr_may_alias_place(start, target, consts)
                    || expr_may_alias_place(end, target, consts)
                    || block_may_alias_place(body, target, consts)
            }
            Stmt::While { cond, body, .. } => {
                expr_may_alias_place(cond, target, consts) || block_may_alias_place(body, target, consts)
            }
            Stmt::ComptimeFor { body, .. } => block_may_alias_place(body, target, consts),
            Stmt::Break => false,
        };
        if aliased {
            return true;
        }
    }
    blk.tail.as_ref().map_or(false, |t| expr_may_alias_place(t, target, consts))
}

fn expr_may_alias_place(
    haystack: &Expr,
    target: &Expr,
    consts: &HashMap<String, (Type, i64)>,
) -> bool {
    if let Some((_, indices, _)) = extract_place_info(haystack) {
        if places_may_alias(haystack, target, consts) {
            return true;
        }
        return indices
            .iter()
            .any(|idx| expr_may_alias_place(idx, target, consts));
    }
    match haystack {
        Expr::Neg(x) | Expr::Ref(x) | Expr::RefMut(x) | Expr::Field(x, _) => {
            expr_may_alias_place(x, target, consts)
        }
        Expr::Bin(_, a, b) | Expr::Index(a, b) => {
            expr_may_alias_place(a, target, consts) || expr_may_alias_place(b, target, consts)
        }
        Expr::Call(_, args) => args.iter().any(|a| expr_may_alias_place(a, target, consts)),
        Expr::StructLit(_, fs) => fs.iter().any(|(_, v)| expr_may_alias_place(v, target, consts)),
        Expr::IfExpr { cond, then_blk, else_blk } => {
            expr_may_alias_place(cond, target, consts)
                || block_may_alias_place(then_blk, target, consts)
                || block_may_alias_place(else_blk, target, consts)
        }
        Expr::Match { scrutinee, arms } => {
            expr_may_alias_place(scrutinee, target, consts)
                || arms.iter().any(|a| block_may_alias_place(&a.body, target, consts))
        }
        Expr::EnumLit(_, _, args) => args.iter().any(|a| expr_may_alias_place(a, target, consts)),
        Expr::Int(_) | Expr::Var(_) => false,
    }
}

fn target_indices_may_alias_target(
    target: &Expr,
    consts: &HashMap<String, (Type, i64)>,
) -> bool {
    if let Some((_, indices, _)) = extract_place_info(target) {
        for idx in indices {
            if expr_may_alias_place(idx, target, consts) {
                return true;
            }
        }
    }
    false
}

fn infer_rev_place_ty(
    target: &Expr,
    f: &FnDef,
    buffers: &HashMap<String, BufferLayout>,
    structs: &HashMap<String, StructLayout>,
) -> Type {
    match target {
        Expr::Var(nm) => {
            for (pn, pt) in &f.params {
                if pn == nm {
                    return match pt {
                        Type::Ref(inner) | Type::RefMut(inner) => (**inner).clone(),
                        other => other.clone(),
                    };
                }
            }
            Type::I32
        }
        Expr::Field(base, fname) => {
            let bt = infer_rev_place_ty(base, f, buffers, structs);
            if let Type::Struct(sn) = bt {
                if let Some(sl) = structs.get(&sn) {
                    if let Some((_, ft, _)) = sl.fields.iter().find(|(n, _, _)| n == fname) {
                        return ft.clone();
                    }
                }
            }
            Type::I32
        }
        Expr::Index(base, _) => {
            let mut cur = base.as_ref();
            while let Expr::Index(b, _) = cur {
                cur = b.as_ref();
            }
            if let Expr::Var(nm) = cur {
                if let Some(bl) = buffers.get(nm) {
                    return bl.elem_ty.clone();
                }
                for (pn, pt) in &f.params {
                    if pn == nm {
                        if let Type::Slice(et) | Type::SliceMut(et) = pt {
                            return (**et).clone();
                        }
                    }
                }
            }
            Type::I32
        }
        _ => Type::I32,
    }
}

fn match_self_xorshift(
    target: &Expr,
    rhs: &Expr,
    consts: &HashMap<String, (Type, i64)>,
) -> Option<(BinOp, i64)> {
    if let Expr::Bin(op @ (BinOp::ShrU | BinOp::Shl), lhs, shift_e) = rhs {
        if expr_eq_syntactic(lhs, target) {
            if let Ok(k) = eval_const(shift_e, consts) {
                return Some((*op, k));
            }
        }
    }
    None
}

pub fn validate_reversible_fn(
    f: &FnDef,
    rev_fns: &HashSet<String>,
    consts: &HashMap<String, (Type, i64)>,
    buffers: &HashMap<String, BufferLayout>,
    structs: &HashMap<String, StructLayout>,
) -> Result<(), String> {
    if f.body.tail.is_some() {
        return Err(format!(
            "REVERSIBILITY VIOLATION in @reversible fn '{}': must be void (no tail return expression)",
            f.name
        ));
    }
    for st in &f.body.stmts {
        match st {
            Stmt::RevOp { op: RevOpKind::MulEq, target, rhs } => {
                if target_indices_may_alias_target(target, consts) {
                    return Err(format!(
                        "REVERSIBILITY VIOLATION in @reversible fn '{}': '*=' target index expression may alias target place (not bijective!)",
                        f.name
                    ));
                }
                let ty = infer_rev_place_ty(target, f, buffers, structs);
                if !matches!(ty, Type::I32 | Type::I64 | Type::V128) {
                    return Err(format!(
                        "REVERSIBILITY VIOLATION in @reversible fn '{}': '*=' is only supported on i32, i64, or v128 places (got {:?})",
                        f.name, ty
                    ));
                }
                let c = eval_const(rhs, consts).map_err(|_| {
                    format!(
                        "REVERSIBILITY VIOLATION in @reversible fn '{}': '*=' requires an odd compile-time constant",
                        f.name
                    )
                })?;
                if (c & 1) == 0 {
                    return Err(format!(
                        "REVERSIBILITY VIOLATION in @reversible fn '{}': '*=' multiplier {c} is even (only odd constants are bijective mod 2^w)",
                        f.name
                    ));
                }
            }
            Stmt::RevOp { op: RevOpKind::XorEq, target, rhs } => {
                if target_indices_may_alias_target(target, consts) {
                    return Err(format!(
                        "REVERSIBILITY VIOLATION in @reversible fn '{}': target index expression may alias target place (not bijective!)",
                        f.name
                    ));
                }
                if let Some((_, k)) = match_self_xorshift(target, rhs, consts) {
                    let ty = infer_rev_place_ty(target, f, buffers, structs);
                    let width = match ty {
                        Type::I32 => 32,
                        Type::I64 => 64,
                        _ => {
                            return Err(format!(
                                "REVERSIBILITY VIOLATION in @reversible fn '{}': self-xorshift requires i32 or i64 target (got {:?})",
                                f.name, ty
                            ));
                        }
                    };
                    if k <= 0 || k >= width {
                        return Err(format!(
                            "REVERSIBILITY VIOLATION in @reversible fn '{}': self-xorshift amount {k} must be in 1..{}",
                            f.name,
                            width - 1
                        ));
                    }
                } else if expr_may_alias_place(rhs, target, consts) {
                    return Err(format!(
                        "REVERSIBILITY VIOLATION in @reversible fn '{}': RHS of '^=' may alias target place (only bijective self-xorshift `x ^= x >>> k` or `x ^= x << k`, or provably disjoint indices, are allowed!)",
                        f.name
                    ));
                }
            }
            Stmt::RevOp { target, rhs, .. } => {
                if target_indices_may_alias_target(target, consts)
                    || expr_may_alias_place(rhs, target, consts)
                {
                    return Err(format!(
                        "REVERSIBILITY VIOLATION in @reversible fn '{}': RHS or index expression may alias target place of reversible update (not bijective!)",
                        f.name
                    ));
                }
            }
            Stmt::Swap { a, b } => {
                let a_idx_aliases = extract_place_info(a).map_or(false, |(_, idxs, _)| {
                    idxs.iter().any(|idx| {
                        expr_may_alias_place(idx, a, consts) || expr_may_alias_place(idx, b, consts)
                    })
                });
                let b_idx_aliases = extract_place_info(b).map_or(false, |(_, idxs, _)| {
                    idxs.iter().any(|idx| {
                        expr_may_alias_place(idx, a, consts) || expr_may_alias_place(idx, b, consts)
                    })
                });
                if a_idx_aliases || b_idx_aliases {
                    return Err(format!(
                        "REVERSIBILITY VIOLATION in @reversible fn '{}': swap index expression may alias swapped places (not bijective!)",
                        f.name
                    ));
                }
            }
            Stmt::ExprStmt(Expr::Call(nm, _)) if rev_fns.contains(nm) => {}
            _ => {
                return Err(format!(
                    "REVERSIBILITY VIOLATION in @reversible fn '{}': only `^=`, `+=`, `-=`, `*=` (odd const), `swap(...)`, and `@reversible` calls are allowed!",
                    f.name
                ));
            }
        }
    }
    Ok(())
}

pub fn synthesize_inverse_fn(
    f: &FnDef,
    rev_fns: &HashSet<String>,
    consts: &HashMap<String, (Type, i64)>,
    buffers: &HashMap<String, BufferLayout>,
    structs: &HashMap<String, StructLayout>,
) -> FnDef {
    let mut rev_stmts = Vec::with_capacity(f.body.stmts.len());
    for st in f.body.stmts.iter().rev() {
        match st {
            Stmt::RevOp { op: RevOpKind::MulEq, target, rhs } => {
                let c = eval_const(rhs, consts).expect("validated odd const");
                let ty = infer_rev_place_ty(target, f, buffers, structs);
                let inv_val: i64 = match ty {
                    Type::I64 => mod_inv_u64(c as u64) as i64,
                    _ => mod_inv_u32(c as u32) as i32 as i64,
                };
                rev_stmts.push(Stmt::RevOp {
                    op: RevOpKind::MulEq,
                    target: target.clone(),
                    rhs: Expr::Int(inv_val),
                });
            }
            Stmt::RevOp { op: RevOpKind::XorEq, target, rhs }
                if match_self_xorshift(target, rhs, consts).is_some() =>
            {
                let (shift_op, k) = match_self_xorshift(target, rhs, consts).expect("validated xorshift");
                let ty = infer_rev_place_ty(target, f, buffers, structs);
                let width = if ty == Type::I64 { 64 } else { 32 };
                let mut step = k;
                while step < width {
                    rev_stmts.push(Stmt::RevOp {
                        op: RevOpKind::XorEq,
                        target: target.clone(),
                        rhs: Expr::Bin(shift_op, Box::new(target.clone()), Box::new(Expr::Int(step))),
                    });
                    step *= 2;
                }
            }
            Stmt::RevOp { op, target, rhs } => {
                let inv_op = match op {
                    RevOpKind::XorEq => RevOpKind::XorEq,
                    RevOpKind::AddEq => RevOpKind::SubEq,
                    RevOpKind::SubEq => RevOpKind::AddEq,
                    RevOpKind::MulEq => unreachable!(),
                };
                rev_stmts.push(Stmt::RevOp {
                    op: inv_op,
                    target: target.clone(),
                    rhs: rhs.clone(),
                });
            }
            Stmt::Swap { a, b } => rev_stmts.push(Stmt::Swap { a: a.clone(), b: b.clone() }),
            Stmt::ExprStmt(Expr::Call(nm, args)) if rev_fns.contains(nm) => {
                rev_stmts.push(Stmt::ExprStmt(Expr::Call(format!("inv_{nm}"), args.clone())));
            }
            other => rev_stmts.push(other.clone()),
        }
    }
    FnDef {
        exported: f.exported,
        inline_hint: f.inline_hint,
        diff_hint: false,
        kind: FnKind::Reversible,
        caps: CircuitCaps::default(),
        name: format!("inv_{}", f.name),
        params: f.params.clone(),
        ret: f.ret.clone(),
        body: Block { stmts: rev_stmts, tail: None },
        span: f.span.clone(),
    }
}

/// Computes an exact conservative upper bound on the number of state bits erased per call
/// to `f` (`0` means strictly zero-garbage reversible on `S` alone; `> 0` is the worst-case
/// bit-stack `H` consumption per tick for total `(S, H)` reversibility).
pub fn compute_max_erased_bits(m: &crate::ir::IrModule, f: &crate::ir::IrFunc) -> u64 {
    let mut visiting = HashSet::new();
    if let Some(fid) = m.fn_by_name(&f.name) {
        visiting.insert(fid);
    }
    compute_max_erased_bits_rec(m, f, &mut visiting)
}

fn compute_max_erased_bits_rec(
    m: &crate::ir::IrModule,
    f: &crate::ir::IrFunc,
    visiting: &mut HashSet<crate::ir::FnId>,
) -> u64 {
    use crate::ir::{BufId, IrBinOp, IrBlock, IrOp, MemKind, SlotId, ValId};
    if f.kind == FnKind::Reversible {
        return 0;
    }
    let mut defs: HashMap<ValId, IrOp> = HashMap::new();
    let mut mutated_slots: HashSet<SlotId> = HashSet::new();
    fn collect_defs_and_slots(
        blk: &IrBlock,
        out: &mut HashMap<ValId, IrOp>,
        mutated: &mut HashSet<SlotId>,
    ) {
        for op in &blk.ops {
            if let Some(d) = op.def_val() {
                out.insert(d, op.clone());
            }
            if let IrOp::SlotSet(s, _) = op {
                mutated.insert(*s);
            }
            if let IrOp::For { iv, .. } = op {
                mutated.insert(*iv);
            }
            op.visit_subblocks(|sb| collect_defs_and_slots(sb, out, mutated));
        }
    }
    collect_defs_and_slots(&f.body, &mut defs, &mut mutated_slots);

    fn same_addr_val(a: ValId, b: ValId, defs: &HashMap<ValId, IrOp>) -> bool {
        if a == b {
            return true;
        }
        match (defs.get(&a), defs.get(&b)) {
            (Some(IrOp::ConstI32(_, ca)), Some(IrOp::ConstI32(_, cb))) => ca == cb,
            _ => false,
        }
    }

    fn const_addr(v: ValId, defs: &HashMap<ValId, IrOp>) -> Option<u32> {
        match defs.get(&v) {
            Some(IrOp::ConstI32(_, c)) if *c >= 0 => Some(*c as u32),
            _ => None,
        }
    }

    fn mem_bytes(kind: MemKind) -> u32 {
        match kind {
            MemKind::U8 => 1,
            MemKind::U16 => 2,
            MemKind::I32 | MemKind::V128Load32Splat => 4,
            MemKind::I64 | MemKind::V128Load64Splat => 8,
            MemKind::V128 => 16,
        }
    }

    fn loads_may_alias_store(
        lb: Option<BufId>,
        la: ValId,
        lo: u32,
        lk: MemKind,
        sb: Option<BufId>,
        sa: ValId,
        so: u32,
        sk: MemKind,
        defs: &HashMap<ValId, IrOp>,
    ) -> bool {
        if let (Some(b1), Some(b2)) = (lb, sb) {
            if b1 != b2 {
                return false;
            }
        }
        if let (Some(ca), Some(cb)) = (const_addr(la, defs), const_addr(sa, defs)) {
            let a0 = ca.wrapping_add(lo);
            let a1 = a0.saturating_add(mem_bytes(lk));
            let b0 = cb.wrapping_add(so);
            let b1 = b0.saturating_add(mem_bytes(sk));
            return a0 < b1 && b0 < a1;
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn expr_is_fresh_and_disjoint(
        root: ValId,
        target_buf: BufId,
        target_addr: ValId,
        target_off: u32,
        target_kind: MemKind,
        live_disjoint_vals: &HashMap<ValId, ValId>,
        global_ver: u32,
        buf_ver: &HashMap<BufId, u32>,
        load_ver: &HashMap<ValId, (u32, u32)>,
        mutated_slots: &HashSet<SlotId>,
        n_params: usize,
        defs: &HashMap<ValId, IrOp>,
    ) -> bool {
        let mut seen = HashSet::new();
        let mut stack = vec![root];
        while let Some(u) = stack.pop() {
            if !seen.insert(u) {
                continue;
            }
            // If `u` is currently materialized in a provably disjoint lossless State slot
            // whose version is still current, reversal can reload `u` from that slot.
            if let Some(&disjoint_addr) = live_disjoint_vals.get(&u) {
                stack.push(disjoint_addr);
                continue;
            }
            if let Some(op) = defs.get(&u) {
                match op {
                    IrOp::Load { buf: None, .. } => return false,
                    IrOp::Load { buf: Some(lb), kind: lk, addr: la, offset: lo, .. } => {
                        if loads_may_alias_store(
                            Some(*lb),
                            *la,
                            *lo,
                            *lk,
                            Some(target_buf),
                            target_addr,
                            target_off,
                            target_kind,
                            defs,
                        ) {
                            return false;
                        }
                        let cur_bv = *buf_ver.get(lb).unwrap_or(&0);
                        if load_ver.get(&u).copied() != Some((global_ver, cur_bv)) {
                            return false;
                        }
                    }
                    IrOp::SlotGet(_, s) => {
                        if (s.0 as usize) >= n_params || mutated_slots.contains(s) {
                            return false;
                        }
                    }
                    _ => {}
                }
                op.visit_uses(|x| stack.push(x));
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn is_feistel_state_store(
        buf: Option<BufId>,
        kind: MemKind,
        addr: ValId,
        offset: u32,
        val: ValId,
        live_buf_vals: &HashMap<(BufId, Option<u32>, u32), (ValId, ValId, u32)>,
        global_ver: u32,
        buf_ver: &HashMap<BufId, u32>,
        load_ver: &HashMap<ValId, (u32, u32)>,
        mutated_slots: &HashSet<SlotId>,
        n_params: usize,
        defs: &HashMap<ValId, IrOp>,
    ) -> bool {
        let Some(bid) = buf else {
            return false;
        };
        let Some(IrOp::Binary(_, bop, a, b)) = defs.get(&val) else {
            return false;
        };
        if !matches!(bop, IrBinOp::Add | IrBinOp::Sub | IrBinOp::Xor) {
            return false;
        }
        let cur_bv = *buf_ver.get(&bid).unwrap_or(&0);
        let matches_self_load = |v: ValId| -> bool {
            matches!(
                defs.get(&v),
                Some(IrOp::Load { buf: Some(lb), kind: lk, addr: la, offset: lo, .. })
                    if *lb == bid && *lk == kind && same_addr_val(*la, addr, defs) && *lo == offset
            ) && load_ver.get(&v).copied() == Some((global_ver, cur_bv))
        };
        let rhs = if matches_self_load(*a) {
            *b
        } else if matches_self_load(*b) && matches!(bop, IrBinOp::Add | IrBinOp::Xor) {
            *a
        } else {
            return false;
        };
        // Collect values currently live in provably disjoint lossless State slots
        let cur_ea = const_addr(addr, defs).map(|c| c.wrapping_add(offset));
        let cur_sz = mem_bytes(kind);
        let mut live_disjoint: HashMap<ValId, ValId> = HashMap::new();
        for (&(ob, oea, osz), &(ov, o_addr, o_ver)) in live_buf_vals {
            if *buf_ver.get(&ob).unwrap_or(&0) != o_ver {
                continue;
            }
            let disjoint = if bid != ob {
                true
            } else {
                match (cur_ea, oea) {
                    (Some(a0), Some(b0)) => {
                        a0.saturating_add(cur_sz) <= b0 || b0.saturating_add(osz) <= a0
                    }
                    _ => false,
                }
            };
            if disjoint {
                live_disjoint.insert(ov, o_addr);
            }
        }
        // Strict Feistel requirement: both `addr` and `rhs` must be fresh, slot-safe, and disjoint from target!
        expr_is_fresh_and_disjoint(
            addr,
            bid,
            addr,
            offset,
            kind,
            &live_disjoint,
            global_ver,
            buf_ver,
            load_ver,
            mutated_slots,
            n_params,
            defs,
        ) && expr_is_fresh_and_disjoint(
            rhs,
            bid,
            addr,
            offset,
            kind,
            &live_disjoint,
            global_ver,
            buf_ver,
            load_ver,
            mutated_slots,
            n_params,
            defs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn match_shift_state_store(
        buf: Option<BufId>,
        kind: MemKind,
        addr: ValId,
        offset: u32,
        val: ValId,
        global_ver: u32,
        buf_ver: &HashMap<BufId, u32>,
        load_ver: &HashMap<ValId, (u32, u32)>,
        mutated_slots: &HashSet<SlotId>,
        n_params: usize,
        defs: &HashMap<ValId, IrOp>,
    ) -> Option<u64> {
        let bid = buf?;
        if kind != MemKind::I32 {
            return None;
        }
        let Some(IrOp::Binary(_, bop, a, b)) = defs.get(&val) else {
            return None;
        };
        if !matches!(bop, IrBinOp::ShrS | IrBinOp::ShrU) {
            return None;
        }
        let cur_bv = *buf_ver.get(&bid).unwrap_or(&0);
        let matches_self_load = matches!(
            defs.get(a),
            Some(IrOp::Load { buf: Some(lb), kind: MemKind::I32, addr: la, offset: lo, .. })
                if *lb == bid && same_addr_val(*la, addr, defs) && *lo == offset
        ) && load_ver.get(a).copied() == Some((global_ver, cur_bv));
        if !matches_self_load {
            return None;
        }
        let empty_disjoint = HashMap::new();
        if !expr_is_fresh_and_disjoint(
            addr,
            bid,
            addr,
            offset,
            kind,
            &empty_disjoint,
            global_ver,
            buf_ver,
            load_ver,
            mutated_slots,
            n_params,
            defs,
        ) {
            return None;
        }
        if let Some(IrOp::ConstI32(_, k)) = defs.get(b) {
            if *k >= 1 && *k <= 31 {
                return Some(*k as u64);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn bits_in_block(
        m: &crate::ir::IrModule,
        blk: &IrBlock,
        defs: &HashMap<ValId, IrOp>,
        mutated_slots: &HashSet<SlotId>,
        n_params: usize,
        visiting: &mut HashSet<crate::ir::FnId>,
    ) -> u64 {
        let mut total = 0u64;
        let mut global_ver: u32 = 0;
        let mut buf_ver: HashMap<BufId, u32> = HashMap::new();
        let mut load_ver: HashMap<ValId, (u32, u32)> = HashMap::new();
        // (buf, const_ea, size) -> (val, addr_val, buf_ver_at_store)
        let mut live_buf_vals: HashMap<(BufId, Option<u32>, u32), (ValId, ValId, u32)> = HashMap::new();
        for op in &blk.ops {
            match op {
                IrOp::Load { dst, buf, .. } => {
                    if let Some(b) = buf {
                        let bv = *buf_ver.get(b).unwrap_or(&0);
                        load_ver.insert(*dst, (global_ver, bv));
                    }
                }
                IrOp::Store { buf, kind, addr, offset, val } => {
                    let is_state = buf
                        .and_then(|b| m.buffers.get(b.0 as usize))
                        .map_or(true, |bm| bm.segment == BufferSegment::State);
                    if is_state
                        && !is_feistel_state_store(
                            *buf,
                            *kind,
                            *addr,
                            *offset,
                            *val,
                            &live_buf_vals,
                            global_ver,
                            &buf_ver,
                            &load_ver,
                            mutated_slots,
                            n_params,
                            defs,
                        )
                    {
                        let w_bits = match_shift_state_store(
                            *buf,
                            *kind,
                            *addr,
                            *offset,
                            *val,
                            global_ver,
                            &buf_ver,
                            &load_ver,
                            mutated_slots,
                            n_params,
                            defs,
                        )
                        .unwrap_or_else(|| (mem_bytes(*kind) as u64) * 8);
                        total = total.saturating_add(w_bits);
                    }
                    // Bump memory version AFTER checking this store
                    if let Some(b) = buf {
                        *buf_ver.entry(*b).or_insert(0) += 1;
                    } else {
                        global_ver = global_ver.wrapping_add(1);
                    }
                    // Invalidate any previous live value that could alias this store
                    let cur_ea = const_addr(*addr, defs).map(|c| c.wrapping_add(*offset));
                    let cur_sz = mem_bytes(*kind);
                    live_buf_vals.retain(|&(ob, oea, osz), _| match *buf {
                        Some(b1) if b1 != ob => true,
                        Some(_) => match (cur_ea, oea) {
                            (Some(a0), Some(b0)) => {
                                a0.saturating_add(cur_sz) <= b0 || b0.saturating_add(osz) <= a0
                            }
                            _ => false,
                        },
                        None => false,
                    });
                    // Only track lossless State stores (`I32`/`I64`/`V128`) as reloadable forwarded values
                    if is_state && matches!(kind, MemKind::I32 | MemKind::I64 | MemKind::V128) {
                        if let (Some(b), Some(_)) = (*buf, cur_ea) {
                            let new_ver = *buf_ver.get(&b).unwrap_or(&0);
                            live_buf_vals.insert((b, cur_ea, cur_sz), (*val, *addr, new_ver));
                        }
                    }
                }
                IrOp::If { then_blk, else_blk, .. } => {
                    live_buf_vals.clear();
                    global_ver = global_ver.wrapping_add(1);
                    let t = bits_in_block(m, then_blk, defs, mutated_slots, n_params, visiting);
                    let e = bits_in_block(m, else_blk, defs, mutated_slots, n_params, visiting);
                    total = total.saturating_add(t.max(e));
                }
                IrOp::For { start, end, step, body, .. } => {
                    live_buf_vals.clear();
                    global_ver = global_ver.wrapping_add(1);
                    let b = bits_in_block(m, body, defs, mutated_slots, n_params, visiting);
                    let iters = if *step <= 0 {
                        64
                    } else {
                        match (defs.get(start), defs.get(end)) {
                            (Some(IrOp::ConstI32(_, s)), Some(IrOp::ConstI32(_, e))) => {
                                if *e <= *s {
                                    0
                                } else {
                                    ((*e as i64 - *s as i64 + *step as i64 - 1) / (*step as i64)) as u64
                                }
                            }
                            _ => 1,
                        }
                    };
                    total = total.saturating_add(b.saturating_mul(iters));
                }
                IrOp::While { cond_blk, body, .. } => {
                    live_buf_vals.clear();
                    global_ver = global_ver.wrapping_add(1);
                    let cb = bits_in_block(m, cond_blk, defs, mutated_slots, n_params, visiting);
                    let bb = bits_in_block(m, body, defs, mutated_slots, n_params, visiting);
                    total = total.saturating_add(cb.saturating_add(bb).saturating_mul(64));
                }
                IrOp::Call { callee, .. } => {
                    live_buf_vals.clear();
                    global_ver = global_ver.wrapping_add(1);
                    let callee_bits = if visiting.contains(callee) {
                        u64::MAX / 4
                    } else if let Some(cf) = m.funcs.get(callee.0 as usize) {
                        visiting.insert(*callee);
                        let cb = compute_max_erased_bits_rec(m, cf, visiting);
                        visiting.remove(callee);
                        cb
                    } else {
                        u64::MAX / 4
                    };
                    total = total.saturating_add(callee_bits);
                }
                _ => {}
            }
        }
        total
    }
    bits_in_block(m, &f.body, &defs, &mutated_slots, f.params.len(), visiting)
}

/// Synthesizes total `(S, H)` reversible entry points (`<name>_rev` and `inv_<name>`)
/// for every function annotated `@reversible_step`, plus `rev_hist_bytes() -> i32`:
///   - Keeps original `<name>` untouched as the zero-overhead fast forward path.
///   - When `@max_erased_bits == 0` (strictly zero-garbage Feistel shears on `state`),
///     `inv_<name>` runs pure algebraic reverse Feistel ops with **0 bytes** in `H`!
///   - For general dissipative 3D physics (drag, clamps, inelastic bounces, switches, loops),
///     allocates a fixed static `scratch` entropy/undo buffer `H` (zero `memory.grow`) and
///     logs only actually mutated `(addr, old_val)` state words (`old_val != new_val`) in LIFO order.
pub fn synthesize_reversible_steps(m: &mut crate::ir::IrModule) -> Result<(), String> {
    use crate::desugar::BufferLayout;
    use crate::ir::*;

    let targets: Vec<usize> = m
        .funcs
        .iter()
        .enumerate()
        .filter(|(_, f)| f.caps.reversible_step)
        .map(|(i, _)| i)
        .collect();
    if targets.is_empty() {
        return Ok(());
    }

    // Allocate fixed static scratch undo buffers:
    //   1. `__rev_hist` (64 KiB): word-level width-tagged LIFO undo buffer
    //   2. `__rev_bits` (8 KiB):  bit-packed entropy stream for exact k-bit right-shift updates
    let h_words: u32 = 16_384;
    let h_bytes: u32 = h_words * 4;
    let h_base: u32 = (m.layout.total_mem_bytes + 15) & !15;
    let b_words: u32 = 2_049; // 4 B bit_pos header + 8,192 B bit payload
    let b_bytes: u32 = b_words * 4;
    let b_base: u32 = (h_base + h_bytes + 15) & !15;
    let new_end = b_base + b_bytes;
    let need_pages = (new_end + 65535) / 65536;
    if m.memory_pages.unwrap_or(1) < need_pages {
        m.memory_pages = Some(need_pages);
    }
    m.layout.total_mem_bytes = new_end;
    m.layout.memory_pages = m.memory_pages.unwrap_or(need_pages);
    if m.layout.scratch.len == 0 {
        m.layout.scratch.base = h_base;
        m.layout.scratch.len = new_end.saturating_sub(h_base);
    } else {
        m.layout.scratch.len = new_end.saturating_sub(m.layout.scratch.base);
    }
    let h_buf_id = BufId(m.buffers.len() as u32);
    m.buffers.push(IrBufMeta {
        name: "__rev_hist".into(),
        segment: BufferSegment::Scratch,
        base: h_base,
        total_bytes: h_bytes,
        elem_size: 4,
        dims: vec![h_words],
        strides: vec![4],
    });
    m.layout.buffers.push(BufferLayout {
        segment: BufferSegment::Scratch,
        name: "__rev_hist".into(),
        base: h_base,
        dims: vec![h_words],
        strides: vec![4],
        elem_ty: Type::I32,
        elem_size: 4,
        total_bytes: h_bytes,
    });
    let b_buf_id = BufId(m.buffers.len() as u32);
    m.buffers.push(IrBufMeta {
        name: "__rev_bits".into(),
        segment: BufferSegment::Scratch,
        base: b_base,
        total_bytes: b_bytes,
        elem_size: 4,
        dims: vec![b_words],
        strides: vec![4],
    });
    m.layout.buffers.push(BufferLayout {
        segment: BufferSegment::Scratch,
        name: "__rev_bits".into(),
        base: b_base,
        dims: vec![b_words],
        strides: vec![4],
        elem_ty: Type::I32,
        elem_size: 4,
        total_bytes: b_bytes,
    });
    let b_cap_bits: i32 = ((b_bytes - 8) * 8) as i32;

    // Export `rev_hist_bytes() -> i32` returning total bytes across word-LIFO + bit-packed stream
    if m.fn_by_name("rev_hist_bytes").is_none() {
        let mut f_hb = IrFunc::new("rev_hist_bytes".into(), true, false, FnKind::Normal, vec![], Ty::I32);
        let a_h = f_hb.fresh_val(Ty::I32);
        let v_h = f_hb.fresh_val(Ty::I32);
        let a_b = f_hb.fresh_val(Ty::I32);
        let v_bits = f_hb.fresh_val(Ty::I32);
        let c7 = f_hb.fresh_val(Ty::I32);
        let c3 = f_hb.fresh_val(Ty::I32);
        let bp7 = f_hb.fresh_val(Ty::I32);
        let b_bytes_used = f_hb.fresh_val(Ty::I32);
        let tot = f_hb.fresh_val(Ty::I32);
        f_hb.body = IrBlock {
            ops: vec![
                IrOp::ConstI32(a_h, h_base as i32),
                IrOp::Load { dst: v_h, buf: Some(h_buf_id), kind: MemKind::I32, addr: a_h, offset: 0 },
                IrOp::ConstI32(a_b, b_base as i32),
                IrOp::Load { dst: v_bits, buf: Some(b_buf_id), kind: MemKind::I32, addr: a_b, offset: 0 },
                IrOp::ConstI32(c7, 7),
                IrOp::Binary(bp7, IrBinOp::Add, v_bits, c7),
                IrOp::ConstI32(c3, 3),
                IrOp::Binary(b_bytes_used, IrBinOp::ShrU, bp7, c3),
                IrOp::Binary(tot, IrBinOp::Add, v_h, b_bytes_used),
            ],
            result: Some(tot),
        };
        m.funcs.push(f_hb);
    }

    let state_bufs: HashSet<BufId> = m
        .buffers
        .iter()
        .enumerate()
        .filter(|(_, b)| b.segment == BufferSegment::State)
        .map(|(i, _)| BufId(i as u32))
        .collect();

    for fi in targets {
        let orig = m.funcs[fi].clone();
        let max_bits = compute_max_erased_bits(m, &orig);

        // Build `<name>_rev`: identical to `orig`, logging mutated `state` words to `__rev_hist`
        // (If `max_bits == 0` AND we can algebraically invert, we still support zero-byte logging!)
        let mut f_rev = orig.clone();
        f_rev.name = format!("{}_rev", orig.name);
        f_rev.exported = true;
        f_rev.caps.reversible_step = false;
        f_rev.kind = FnKind::Normal;

        // Try pure 0-byte algebraic Feistel inverse first when `max_bits == 0`
        if max_bits == 0 {
            if let Some(f_inv_alg) = try_synthesize_zero_garbage_inv(&orig, &state_bufs) {
                m.funcs.push(f_rev);
                m.funcs.push(f_inv_alg);
                continue;
            }
        }

        // Next, try bit-packed k-bit entropy stream for straight-line Feistel + `s[a] = s[a] >> k`
        // (logs ONLY `k` erased bits per shift into `__rev_bits` instead of 12 B per i32 word!)
        if let Some((f_rev_bp, f_inv_bp)) =
            try_synthesize_bitpacked_shift_pair(&orig, &state_bufs, b_buf_id, b_base as i32, b_cap_bits)
        {
            m.funcs.push(f_rev_bp);
            m.funcs.push(f_inv_bp);
            continue;
        }

        // Inline any state-mutating helper calls into `f_rev` (fail closed if recursive or early-return)
        // so that NO state mutation inside a callee can ever bypass `(S, H)` logging!
        let mut visiting_inline = HashSet::new();
        visiting_inline.insert(FnId(fi as u32));
        let inlined_body = inline_state_mutating_calls(
            m,
            f_rev.body.clone(),
            &mut f_rev,
            &state_bufs,
            &mut visiting_inline,
            0,
        )?;
        f_rev.body = inlined_body;

        // General `(S, H)` logging pass supporting ALL widths (U8/U16/I32/I64/V128) + strict H bounds traps:
        //   At entry: `mark = load32(h_base)`
        //   Before each `state` store: push width-tagged record `[addr, old_val, kind_tag]` (with bounds trap!)
        //   At every exit (including early `return`): bounds-check `sp + 4 <= h_payload_cap`, push `mark`, store `new_sp` at `h_base`
        let h_payload_cap: i32 = (h_bytes - 4) as i32;
        let mark_slot = f_rev.fresh_slot(Ty::I32);
        let sp_slot = f_rev.fresh_slot(Ty::I32);
        let mut entry_ops = Vec::new();
        let a_sp = f_rev.fresh_val(Ty::I32);
        let v_sp = f_rev.fresh_val(Ty::I32);
        entry_ops.push(IrOp::ConstI32(a_sp, h_base as i32));
        entry_ops.push(IrOp::Load { dst: v_sp, buf: Some(h_buf_id), kind: MemKind::I32, addr: a_sp, offset: 0 });
        entry_ops.push(IrOp::SlotSet(mark_slot, v_sp));
        entry_ops.push(IrOp::SlotSet(sp_slot, v_sp));

        let instrumented = instrument_rev_block(
            f_rev.body.clone(),
            &mut f_rev,
            &state_bufs,
            h_buf_id,
            h_base as i32,
            h_payload_cap,
            mark_slot,
            sp_slot,
        )?;
        entry_ops.extend(instrumented.ops);

        // Normal exit epilogue: bounds-check `sp + 4 <= h_payload_cap`, push `mark`, update `h_base`
        emit_rev_epilogue(
            &mut f_rev,
            h_buf_id,
            h_base as i32,
            h_payload_cap,
            mark_slot,
            sp_slot,
            &mut entry_ops,
        );
        f_rev.body = IrBlock { ops: entry_ops, result: instrumented.result };

        // Build `inv_<name>()` supporting all 5 width tags (0=I32, 1=U8, 2=U16, 3=I64, 4=V128) + underflow & tag traps
        let mut f_inv = IrFunc::new(
            format!("inv_{}", orig.name),
            true,
            false,
            FnKind::Normal,
            vec![],
            Ty::Void,
        );
        let inv_sp = f_inv.fresh_slot(Ty::I32);
        let inv_mark = f_inv.fresh_slot(Ty::I32);
        let mut iops = Vec::new();
        let ia0 = f_inv.fresh_val(Ty::I32);
        let isp0 = f_inv.fresh_val(Ty::I32);
        let c4a = f_inv.fresh_val(Ty::I32);
        let under = f_inv.fresh_val(Ty::I32);
        let isp1 = f_inv.fresh_val(Ty::I32);
        let cb4 = f_inv.fresh_val(Ty::I32);
        let ma = f_inv.fresh_val(Ty::I32);
        let mkv = f_inv.fresh_val(Ty::I32);
        iops.push(IrOp::ConstI32(ia0, h_base as i32));
        iops.push(IrOp::Load { dst: isp0, buf: Some(h_buf_id), kind: MemKind::I32, addr: ia0, offset: 0 });
        iops.push(IrOp::ConstI32(c4a, 4));
        iops.push(IrOp::Binary(under, IrBinOp::LtS, isp0, c4a));
        iops.push(IrOp::If {
            dst: None,
            cond: under,
            then_blk: IrBlock { ops: vec![IrOp::Trap], result: None },
            else_blk: IrBlock::default(),
        });
        iops.push(IrOp::Binary(isp1, IrBinOp::Sub, isp0, c4a));
        iops.push(IrOp::ConstI32(cb4, (h_base + 4) as i32));
        iops.push(IrOp::Binary(ma, IrBinOp::Add, cb4, isp1));
        iops.push(IrOp::Load { dst: mkv, buf: Some(h_buf_id), kind: MemKind::I32, addr: ma, offset: 0 });
        iops.push(IrOp::SlotSet(inv_sp, isp1));
        iops.push(IrOp::SlotSet(inv_mark, mkv));

        let cg_sp = f_inv.fresh_val(Ty::I32);
        let cg_mk = f_inv.fresh_val(Ty::I32);
        let ccond = f_inv.fresh_val(Ty::I32);
        let cond_blk = IrBlock {
            ops: vec![
                IrOp::SlotGet(cg_sp, inv_sp),
                IrOp::SlotGet(cg_mk, inv_mark),
                IrOp::Binary(ccond, IrBinOp::GtS, cg_sp, cg_mk),
            ],
            result: Some(ccond),
        };

        // Pop trailing 4-byte kind_tag (`sp -= 4; tag = H[sp]`) and dispatch to exact MemKind restore
        let mut lb_ops = Vec::new();
        let b_sp = f_inv.fresh_val(Ty::I32);
        let c4b = f_inv.fresh_val(Ty::I32);
        let tag_sp = f_inv.fresh_val(Ty::I32);
        let b_mk_chk = f_inv.fresh_val(Ty::I32);
        let tag_under = f_inv.fresh_val(Ty::I32);
        let b_cb4 = f_inv.fresh_val(Ty::I32);
        let tag_addr = f_inv.fresh_val(Ty::I32);
        let kind_tag = f_inv.fresh_val(Ty::I32);
        lb_ops.push(IrOp::SlotGet(b_sp, inv_sp));
        lb_ops.push(IrOp::ConstI32(c4b, 4));
        lb_ops.push(IrOp::Binary(tag_sp, IrBinOp::Sub, b_sp, c4b));
        lb_ops.push(IrOp::SlotGet(b_mk_chk, inv_mark));
        lb_ops.push(IrOp::Binary(tag_under, IrBinOp::LtS, tag_sp, b_mk_chk));
        lb_ops.push(IrOp::If {
            dst: None,
            cond: tag_under,
            then_blk: IrBlock { ops: vec![IrOp::Trap], result: None },
            else_blk: IrBlock::default(),
        });
        lb_ops.push(IrOp::ConstI32(b_cb4, (h_base + 4) as i32));
        lb_ops.push(IrOp::Binary(tag_addr, IrBinOp::Add, b_cb4, tag_sp));
        lb_ops.push(IrOp::Load { dst: kind_tag, buf: Some(h_buf_id), kind: MemKind::I32, addr: tag_addr, offset: 0 });

        // Helper closure: builds a restore block for `(payload_bytes, MemKind)` with strict underflow check
        let build_restore = |f_inv: &mut IrFunc, pay_bytes: i32, kind: MemKind| -> IrBlock {
            let cpay = f_inv.fresh_val(Ty::I32);
            let nsp = f_inv.fresh_val(Ty::I32);
            let mk_v = f_inv.fresh_val(Ty::I32);
            let pay_under = f_inv.fresh_val(Ty::I32);
            let ra = f_inv.fresh_val(Ty::I32);
            let sa = f_inv.fresh_val(Ty::I32);
            let old_v = f_inv.fresh_val(kind.val_ty());
            IrBlock {
                ops: vec![
                    IrOp::ConstI32(cpay, pay_bytes),
                    IrOp::Binary(nsp, IrBinOp::Sub, tag_sp, cpay),
                    IrOp::SlotGet(mk_v, inv_mark),
                    IrOp::Binary(pay_under, IrBinOp::LtS, nsp, mk_v),
                    IrOp::If {
                        dst: None,
                        cond: pay_under,
                        then_blk: IrBlock { ops: vec![IrOp::Trap], result: None },
                        else_blk: IrBlock::default(),
                    },
                    IrOp::SlotSet(inv_sp, nsp),
                    IrOp::Binary(ra, IrBinOp::Add, b_cb4, nsp),
                    IrOp::Load { dst: sa, buf: Some(h_buf_id), kind: MemKind::I32, addr: ra, offset: 0 },
                    IrOp::Load { dst: old_v, buf: Some(h_buf_id), kind, addr: ra, offset: 4 },
                    IrOp::Store { buf: None, kind, addr: sa, offset: 0, val: old_v },
                ],
                result: None,
            }
        };

        let blk_i32 = build_restore(&mut f_inv, 8, MemKind::I32);
        let blk_u8 = build_restore(&mut f_inv, 8, MemKind::U8);
        let blk_u16 = build_restore(&mut f_inv, 8, MemKind::U16);
        let blk_i64 = build_restore(&mut f_inv, 12, MemKind::I64);
        let blk_v128 = build_restore(&mut f_inv, 20, MemKind::V128);

        let k0 = f_inv.fresh_val(Ty::I32);
        let is0 = f_inv.fresh_val(Ty::I32);
        let k1 = f_inv.fresh_val(Ty::I32);
        let is1 = f_inv.fresh_val(Ty::I32);
        let k2 = f_inv.fresh_val(Ty::I32);
        let is2 = f_inv.fresh_val(Ty::I32);
        let k3 = f_inv.fresh_val(Ty::I32);
        let is3 = f_inv.fresh_val(Ty::I32);
        let k4 = f_inv.fresh_val(Ty::I32);
        let is4 = f_inv.fresh_val(Ty::I32);
        lb_ops.push(IrOp::ConstI32(k0, 0));
        lb_ops.push(IrOp::Binary(is0, IrBinOp::Eq, kind_tag, k0));
        lb_ops.push(IrOp::ConstI32(k1, 1));
        lb_ops.push(IrOp::Binary(is1, IrBinOp::Eq, kind_tag, k1));
        lb_ops.push(IrOp::ConstI32(k2, 2));
        lb_ops.push(IrOp::Binary(is2, IrBinOp::Eq, kind_tag, k2));
        lb_ops.push(IrOp::ConstI32(k3, 3));
        lb_ops.push(IrOp::Binary(is3, IrBinOp::Eq, kind_tag, k3));
        lb_ops.push(IrOp::ConstI32(k4, 4));
        lb_ops.push(IrOp::Binary(is4, IrBinOp::Eq, kind_tag, k4));

        let if4 = IrOp::If {
            dst: None,
            cond: is4,
            then_blk: blk_v128,
            else_blk: IrBlock { ops: vec![IrOp::Trap], result: None },
        };
        let if3 = IrOp::If { dst: None, cond: is3, then_blk: blk_i64, else_blk: IrBlock { ops: vec![if4], result: None } };
        let if2 = IrOp::If { dst: None, cond: is2, then_blk: blk_u16, else_blk: IrBlock { ops: vec![if3], result: None } };
        let if1 = IrOp::If { dst: None, cond: is1, then_blk: blk_u8, else_blk: IrBlock { ops: vec![if2], result: None } };
        let if0 = IrOp::If { dst: None, cond: is0, then_blk: blk_i32, else_blk: IrBlock { ops: vec![if1], result: None } };
        lb_ops.push(if0);

        let loop_body = IrBlock { ops: lb_ops, result: None };
        iops.push(IrOp::While {
            cond_blk,
            cond_val: ccond,
            body: loop_body,
            unroll: None,
        });
        let fin_sp = f_inv.fresh_val(Ty::I32);
        let fin_a = f_inv.fresh_val(Ty::I32);
        iops.push(IrOp::SlotGet(fin_sp, inv_sp));
        iops.push(IrOp::ConstI32(fin_a, h_base as i32));
        iops.push(IrOp::Store { buf: Some(h_buf_id), kind: MemKind::I32, addr: fin_a, offset: 0, val: fin_sp });
        f_inv.body = IrBlock { ops: iops, result: None };

        m.funcs.push(f_rev);
        m.funcs.push(f_inv);
    }

    Ok(())
}

fn block_may_mutate_state(
    m: &crate::ir::IrModule,
    blk: &crate::ir::IrBlock,
    state_bufs: &HashSet<crate::ir::BufId>,
    visiting: &mut HashSet<crate::ir::FnId>,
) -> bool {
    use crate::ir::IrOp;
    for op in &blk.ops {
        match op {
            IrOp::Store { buf, .. } => {
                if buf.map_or(true, |b| state_bufs.contains(&b)) {
                    return true;
                }
            }
            IrOp::Call { callee, .. } => {
                if func_may_mutate_state(m, *callee, state_bufs, visiting) {
                    return true;
                }
            }
            IrOp::If { then_blk, else_blk, .. } => {
                if block_may_mutate_state(m, then_blk, state_bufs, visiting)
                    || block_may_mutate_state(m, else_blk, state_bufs, visiting)
                {
                    return true;
                }
            }
            IrOp::For { body, .. } => {
                if block_may_mutate_state(m, body, state_bufs, visiting) {
                    return true;
                }
            }
            IrOp::While { cond_blk, body, .. } => {
                if block_may_mutate_state(m, cond_blk, state_bufs, visiting)
                    || block_may_mutate_state(m, body, state_bufs, visiting)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn func_may_mutate_state(
    m: &crate::ir::IrModule,
    fid: crate::ir::FnId,
    state_bufs: &HashSet<crate::ir::BufId>,
    visiting: &mut HashSet<crate::ir::FnId>,
) -> bool {
    if !visiting.insert(fid) {
        return true; // conservative on recursion
    }
    let res = m
        .funcs
        .get(fid.0 as usize)
        .map_or(true, |f| block_may_mutate_state(m, &f.body, state_bufs, visiting));
    visiting.remove(&fid);
    res
}

fn block_has_return(blk: &crate::ir::IrBlock) -> bool {
    use crate::ir::IrOp;
    for op in &blk.ops {
        if matches!(op, IrOp::Return(_)) {
            return true;
        }
        let mut found = false;
        op.visit_subblocks(|sb| {
            if block_has_return(sb) {
                found = true;
            }
        });
        if found {
            return true;
        }
    }
    false
}

fn clone_callee_block_into(
    src_fn: &crate::ir::IrFunc,
    blk: &crate::ir::IrBlock,
    dst_fn: &mut crate::ir::IrFunc,
    val_map: &mut HashMap<crate::ir::ValId, crate::ir::ValId>,
    slot_map: &HashMap<crate::ir::SlotId, crate::ir::SlotId>,
) -> crate::ir::IrBlock {
    use crate::ir::*;
    let mut ops = Vec::with_capacity(blk.ops.len());
    for op in &blk.ops {
        match op {
            IrOp::If { dst, cond, then_blk, else_blk } => {
                let nc = val_map[cond];
                let mut tv = val_map.clone();
                let tb = clone_callee_block_into(src_fn, then_blk, dst_fn, &mut tv, slot_map);
                let mut ev = val_map.clone();
                let eb = clone_callee_block_into(src_fn, else_blk, dst_fn, &mut ev, slot_map);
                let nd = dst.map(|d| {
                    let nv = dst_fn.fresh_val(src_fn.val_ty(d));
                    val_map.insert(d, nv);
                    nv
                });
                ops.push(IrOp::If { dst: nd, cond: nc, then_blk: tb, else_blk: eb });
            }
            IrOp::For { iv, start, end, step, parallel, unroll, body } => {
                let ns = val_map[start];
                let ne = val_map[end];
                let niv = slot_map[iv];
                let mut bv = val_map.clone();
                let nb = clone_callee_block_into(src_fn, body, dst_fn, &mut bv, slot_map);
                ops.push(IrOp::For {
                    iv: niv,
                    start: ns,
                    end: ne,
                    step: *step,
                    parallel: *parallel,
                    unroll: *unroll,
                    body: nb,
                });
            }
            IrOp::While { cond_blk, cond_val, body, unroll } => {
                let mut cv = val_map.clone();
                let ncb = clone_callee_block_into(src_fn, cond_blk, dst_fn, &mut cv, slot_map);
                let ncv = cv[cond_val];
                let mut bv = cv;
                let nb = clone_callee_block_into(src_fn, body, dst_fn, &mut bv, slot_map);
                ops.push(IrOp::While { cond_blk: ncb, cond_val: ncv, body: nb, unroll: *unroll });
            }
            other => {
                let mut cloned = other.clone();
                cloned.visit_uses_mut(|u| *u = val_map[u]);
                cloned.visit_slots_mut(|s| *s = slot_map[s]);
                if let Some(d) = other.def_val() {
                    let nv = dst_fn.fresh_val(src_fn.val_ty(d));
                    *cloned.def_val_mut().unwrap() = nv;
                    val_map.insert(d, nv);
                }
                ops.push(cloned);
            }
        }
    }
    let result = blk.result.map(|r| val_map[&r]);
    IrBlock { ops, result }
}

fn inline_state_mutating_calls(
    m: &crate::ir::IrModule,
    blk: crate::ir::IrBlock,
    dst_fn: &mut crate::ir::IrFunc,
    state_bufs: &HashSet<crate::ir::BufId>,
    visiting: &mut HashSet<crate::ir::FnId>,
    depth: usize,
) -> Result<crate::ir::IrBlock, String> {
    use crate::ir::*;
    let mut ops = Vec::with_capacity(blk.ops.len());
    for op in blk.ops {
        match op {
            IrOp::Call { dst, callee, args } => {
                let mut chk_vis = HashSet::new();
                if !func_may_mutate_state(m, callee, state_bufs, &mut chk_vis) {
                    ops.push(IrOp::Call { dst, callee, args });
                    continue;
                }
                if depth >= 16 || !visiting.insert(callee) {
                    return Err(format!(
                        "@reversible_step '{}': cannot instrument recursive or deeply nested state-mutating call to fn #{}",
                        dst_fn.name, callee.0
                    ));
                }
                let callee_fn = m.funcs[callee.0 as usize].clone();
                if block_has_return(&callee_fn.body) {
                    visiting.remove(&callee);
                    return Err(format!(
                        "@reversible_step '{}': state-mutating callee '{}' contains early `return` and cannot be inlined for logging",
                        dst_fn.name, callee_fn.name
                    ));
                }
                let mut slot_map = HashMap::new();
                for (si, &sty) in callee_fn.slots.iter().enumerate() {
                    let ns = dst_fn.fresh_slot(sty);
                    slot_map.insert(SlotId(si as u32), ns);
                }
                for (pi, &arg_v) in args.iter().enumerate() {
                    ops.push(IrOp::SlotSet(slot_map[&SlotId(pi as u32)], arg_v));
                }
                let mut val_map = HashMap::new();
                let cloned = clone_callee_block_into(&callee_fn, &callee_fn.body, dst_fn, &mut val_map, &slot_map);
                let inlined = inline_state_mutating_calls(m, cloned, dst_fn, state_bufs, visiting, depth + 1)?;
                visiting.remove(&callee);
                ops.extend(inlined.ops);
                if let Some(d) = dst {
                    if let Some(rv) = inlined.result {
                        let tmp_s = dst_fn.fresh_slot(dst_fn.val_ty(d));
                        ops.push(IrOp::SlotSet(tmp_s, rv));
                        ops.push(IrOp::SlotGet(d, tmp_s));
                    } else {
                        return Err(format!(
                            "@reversible_step '{}': state-mutating callee '{}' produced no return value for call destination",
                            dst_fn.name, callee_fn.name
                        ));
                    }
                }
            }
            IrOp::If { dst, cond, then_blk, else_blk } => {
                let tb = inline_state_mutating_calls(m, then_blk, dst_fn, state_bufs, visiting, depth)?;
                let eb = inline_state_mutating_calls(m, else_blk, dst_fn, state_bufs, visiting, depth)?;
                ops.push(IrOp::If { dst, cond, then_blk: tb, else_blk: eb });
            }
            IrOp::For { iv, start, end, step, parallel, unroll, body } => {
                let bb = inline_state_mutating_calls(m, body, dst_fn, state_bufs, visiting, depth)?;
                ops.push(IrOp::For { iv, start, end, step, parallel, unroll, body: bb });
            }
            IrOp::While { cond_blk, cond_val, body, unroll } => {
                let cb = inline_state_mutating_calls(m, cond_blk, dst_fn, state_bufs, visiting, depth)?;
                let bb = inline_state_mutating_calls(m, body, dst_fn, state_bufs, visiting, depth)?;
                ops.push(IrOp::While { cond_blk: cb, cond_val, body: bb, unroll });
            }
            other => ops.push(other),
        }
    }
    Ok(IrBlock { ops, result: blk.result })
}

fn emit_rev_epilogue(
    f_rev: &mut crate::ir::IrFunc,
    h_buf_id: crate::ir::BufId,
    h_base: i32,
    h_payload_cap: i32,
    mark_slot: crate::ir::SlotId,
    sp_slot: crate::ir::SlotId,
    ops: &mut Vec<crate::ir::IrOp>,
) {
    use crate::ir::*;
    let cur_sp = f_rev.fresh_val(Ty::I32);
    let c4 = f_rev.fresh_val(Ty::I32);
    let next_sp = f_rev.fresh_val(Ty::I32);
    let cap_v = f_rev.fresh_val(Ty::I32);
    let ovf = f_rev.fresh_val(Ty::I32);
    ops.push(IrOp::SlotGet(cur_sp, sp_slot));
    ops.push(IrOp::ConstI32(c4, 4));
    ops.push(IrOp::Binary(next_sp, IrBinOp::Add, cur_sp, c4));
    ops.push(IrOp::ConstI32(cap_v, h_payload_cap));
    ops.push(IrOp::Binary(ovf, IrBinOp::GtU, next_sp, cap_v));
    ops.push(IrOp::If {
        dst: None,
        cond: ovf,
        then_blk: IrBlock { ops: vec![IrOp::Trap], result: None },
        else_blk: IrBlock::default(),
    });
    let cur_mk = f_rev.fresh_val(Ty::I32);
    let c_base4 = f_rev.fresh_val(Ty::I32);
    let mark_addr = f_rev.fresh_val(Ty::I32);
    let a_sp2 = f_rev.fresh_val(Ty::I32);
    ops.push(IrOp::SlotGet(cur_mk, mark_slot));
    ops.push(IrOp::ConstI32(c_base4, h_base + 4));
    ops.push(IrOp::Binary(mark_addr, IrBinOp::Add, c_base4, cur_sp));
    ops.push(IrOp::Store { buf: Some(h_buf_id), kind: MemKind::I32, addr: mark_addr, offset: 0, val: cur_mk });
    ops.push(IrOp::ConstI32(a_sp2, h_base));
    ops.push(IrOp::Store { buf: Some(h_buf_id), kind: MemKind::I32, addr: a_sp2, offset: 0, val: next_sp });
}

type FwdReloadMap = HashMap<crate::ir::ValId, (crate::ir::BufId, crate::ir::MemKind, crate::ir::ValId, u32)>;

#[allow(clippy::too_many_arguments)]
fn straight_line_expr_replayable(
    root: crate::ir::ValId,
    target_buf: crate::ir::BufId,
    active_fwd: &FwdReloadMap,
    buf_ver: &HashMap<crate::ir::BufId, u32>,
    load_ver: &HashMap<crate::ir::ValId, u32>,
    mutated_slots: &HashSet<crate::ir::SlotId>,
    n_params: usize,
    defs: &HashMap<crate::ir::ValId, crate::ir::IrOp>,
) -> bool {
    use crate::ir::IrOp;
    let mut visited = HashSet::new();
    let mut stack = vec![root];
    while let Some(u) = stack.pop() {
        if !visited.insert(u) {
            continue;
        }
        if let Some(&(_, _, oa, _)) = active_fwd.get(&u) {
            stack.push(oa);
            continue;
        }
        let Some(dop) = defs.get(&u) else {
            return false;
        };
        match dop {
            IrOp::Load { buf: None, .. } => return false,
            IrOp::Load { buf: Some(lb), .. } => {
                if *lb == target_buf {
                    return false;
                }
                let cur_v = *buf_ver.get(lb).unwrap_or(&0);
                if load_ver.get(&u).copied() != Some(cur_v) {
                    return false;
                }
            }
            IrOp::SlotGet(_, s) => {
                if (s.0 as usize) >= n_params || mutated_slots.contains(s) {
                    return false;
                }
            }
            _ => {}
        }
        dop.visit_uses(|x| stack.push(x));
    }
    true
}

fn clone_replay_expr(
    v: crate::ir::ValId,
    orig: &crate::ir::IrFunc,
    defs: &HashMap<crate::ir::ValId, crate::ir::IrOp>,
    active_fwd: &FwdReloadMap,
    f_inv: &mut crate::ir::IrFunc,
    out_ops: &mut Vec<crate::ir::IrOp>,
    memo: &mut HashMap<crate::ir::ValId, crate::ir::ValId>,
) -> Option<crate::ir::ValId> {
    use crate::ir::IrOp;
    if let Some(&mv) = memo.get(&v) {
        return Some(mv);
    }
    if let Some(&(ob, okind, oa, ooff)) = active_fwd.get(&v) {
        let n_oa = clone_replay_expr(oa, orig, defs, active_fwd, f_inv, out_ops, memo)?;
        let nv = f_inv.fresh_val(okind.val_ty());
        out_ops.push(IrOp::Load { dst: nv, buf: Some(ob), kind: okind, addr: n_oa, offset: ooff });
        memo.insert(v, nv);
        return Some(nv);
    }
    let op = defs.get(&v)?.clone();
    let mut cloned = op.clone();
    let mut ok = true;
    cloned.visit_uses_mut(|u| {
        if let Some(nu) = clone_replay_expr(*u, orig, defs, active_fwd, f_inv, out_ops, memo) {
            *u = nu;
        } else {
            ok = false;
        }
    });
    if !ok {
        return None;
    }
    let nv = f_inv.fresh_val(orig.val_ty(v));
    if let Some(d) = cloned.def_val_mut() {
        *d = nv;
    }
    out_ops.push(cloned);
    memo.insert(v, nv);
    Some(nv)
}

/// Attempts pure 0-byte algebraic Feistel inversion for straight-line zero-garbage steps
/// (`S[a] = S[a] op rhs` where `op in {Add, Sub, Xor}` and `rhs` doesn't depend on `S[a]`).
fn try_synthesize_zero_garbage_inv(
    orig: &crate::ir::IrFunc,
    state_bufs: &HashSet<crate::ir::BufId>,
) -> Option<crate::ir::IrFunc> {
    use crate::ir::*;
    // Only apply algebraic inversion to straight-line pure Feistel steps (no branches/loops/calls/traps/returns)
    if orig.body.ops.iter().any(|op| {
        matches!(
            op,
            IrOp::If { .. }
                | IrOp::For { .. }
                | IrOp::While { .. }
                | IrOp::Call { .. }
                | IrOp::Return(_)
                | IrOp::Trap
                | IrOp::Break
                | IrOp::Fwht8 { checked: true, .. }
        )
    }) {
        return None;
    }
    let mut defs: HashMap<ValId, IrOp> = HashMap::new();
    let mut mutated_slots: HashSet<SlotId> = HashSet::new();
    for op in &orig.body.ops {
        if let Some(d) = op.def_val() {
            defs.insert(d, op.clone());
        }
        if let IrOp::SlotSet(s, _) = op {
            mutated_slots.insert(*s);
        }
    }

    let mut buf_ver: HashMap<BufId, u32> = HashMap::new();
    let mut load_ver: HashMap<ValId, u32> = HashMap::new();
    let mut live_fwd: HashMap<ValId, (BufId, MemKind, ValId, u32, u32)> = HashMap::new();
    let mut stores: Vec<(BufId, MemKind, ValId, u32, IrBinOp, ValId, FwdReloadMap)> = Vec::new();

    for op in &orig.body.ops {
        match op {
            IrOp::Load { dst, buf: Some(lb), .. } => {
                load_ver.insert(*dst, *buf_ver.get(lb).unwrap_or(&0));
            }
            IrOp::Load { buf: None, .. } => return None,
            IrOp::Store { buf: None, .. } => return None,
            IrOp::Store { buf: Some(bid), kind, addr, offset, val } => {
                if !state_bufs.contains(bid) {
                    return None;
                }
                let IrOp::Binary(_, bop, a, b) = defs.get(val)? else {
                    return None;
                };
                if !matches!(bop, IrBinOp::Add | IrBinOp::Sub | IrBinOp::Xor) {
                    return None;
                }
                let cur_bv = *buf_ver.get(bid).unwrap_or(&0);
                let is_self_load = |v: ValId| -> bool {
                    matches!(
                        defs.get(&v),
                        Some(IrOp::Load { buf: Some(lb), kind: lk, addr: la, offset: lo, .. })
                            if lb == bid
                                && lk == kind
                                && (la == addr
                                    || matches!(
                                        (defs.get(la), defs.get(addr)),
                                        (Some(IrOp::ConstI32(_, c1)), Some(IrOp::ConstI32(_, c2))) if c1 == c2
                                    ))
                                && lo == offset
                    ) && load_ver.get(&v).copied() == Some(cur_bv)
                };
                let rhs = if is_self_load(*a) {
                    *b
                } else if is_self_load(*b) && matches!(bop, IrBinOp::Add | IrBinOp::Xor) {
                    *a
                } else {
                    return None;
                };
                let active_fwd: FwdReloadMap = live_fwd
                    .iter()
                    .filter(|&(_, &(ob, _, _, _, ov))| ob != *bid && *buf_ver.get(&ob).unwrap_or(&0) == ov)
                    .map(|(&v, &(ob, ok, oa, oo, _))| (v, (ob, ok, oa, oo)))
                    .collect();
                if !straight_line_expr_replayable(
                    *addr,
                    *bid,
                    &active_fwd,
                    &buf_ver,
                    &load_ver,
                    &mutated_slots,
                    orig.params.len(),
                    &defs,
                ) || !straight_line_expr_replayable(
                    rhs,
                    *bid,
                    &active_fwd,
                    &buf_ver,
                    &load_ver,
                    &mutated_slots,
                    orig.params.len(),
                    &defs,
                ) {
                    return None;
                }
                let inv_op = match bop {
                    IrBinOp::Add => IrBinOp::Sub,
                    IrBinOp::Sub => IrBinOp::Add,
                    IrBinOp::Xor => IrBinOp::Xor,
                    _ => unreachable!(),
                };
                stores.push((*bid, *kind, *addr, *offset, inv_op, rhs, active_fwd));

                let next_bv = cur_bv.wrapping_add(1);
                buf_ver.insert(*bid, next_bv);
                live_fwd.retain(|_, &mut (ob, _, _, _, _)| ob != *bid);
                if matches!(kind, MemKind::I32 | MemKind::I64 | MemKind::V128) {
                    live_fwd.insert(*val, (*bid, *kind, *addr, *offset, next_bv));
                }
            }
            _ => {}
        }
    }
    if stores.is_empty() {
        return None;
    }

    // Emit reversed sequence of Feistel inverse stores (re-evaluating each rhs from live state!)
    let mut f_inv = IrFunc::new(
        format!("inv_{}", orig.name),
        true,
        false,
        FnKind::Normal,
        orig.params.clone(),
        Ty::Void,
    );
    let mut out_ops = Vec::new();

    for (bid, kind, addr, offset, inv_op, rhs, active_fwd) in stores.into_iter().rev() {
        // Fresh memo per store because earlier inverse stores mutated state!
        let mut memo = HashMap::new();
        let n_addr = clone_replay_expr(addr, orig, &defs, &active_fwd, &mut f_inv, &mut out_ops, &mut memo)?;
        let n_rhs = clone_replay_expr(rhs, orig, &defs, &active_fwd, &mut f_inv, &mut out_ops, &mut memo)?;
        let cur = f_inv.fresh_val(kind.val_ty());
        let upd = f_inv.fresh_val(kind.val_ty());
        out_ops.push(IrOp::Load { dst: cur, buf: Some(bid), kind, addr: n_addr, offset });
        out_ops.push(IrOp::Binary(upd, inv_op, cur, n_rhs));
        out_ops.push(IrOp::Store { buf: Some(bid), kind, addr: n_addr, offset, val: upd });
    }
    f_inv.body = IrBlock { ops: out_ops, result: None };
    Some(f_inv)
}

#[allow(clippy::too_many_arguments)]
fn instrument_rev_block(
    blk: crate::ir::IrBlock,
    f: &mut crate::ir::IrFunc,
    state_bufs: &HashSet<crate::ir::BufId>,
    h_buf_id: crate::ir::BufId,
    h_base: i32,
    h_payload_cap: i32,
    mark_slot: crate::ir::SlotId,
    sp_slot: crate::ir::SlotId,
) -> Result<crate::ir::IrBlock, String> {
    use crate::ir::*;
    let mut ops = Vec::with_capacity(blk.ops.len() * 2);
    for op in blk.ops {
        match op {
            IrOp::Store { buf, kind, addr, offset, val }
                if buf.map_or(true, |b| state_bufs.contains(&b)) =>
            {
                // Width-tagged LIFO undo record with strict overflow trap guard:
                //   kind_tag: 0=I32(12B), 1=U8(12B), 2=U16(12B), 3=I64(16B), 4=V128(24B)
                let (kind_tag, val_off_end, rec_bytes) = match kind {
                    MemKind::I32 => (0i32, 8u32, 12i32),
                    MemKind::U8 => (1i32, 8u32, 12i32),
                    MemKind::U16 => (2i32, 8u32, 12i32),
                    MemKind::I64 => (3i32, 12u32, 16i32),
                    MemKind::V128 => (4i32, 20u32, 24i32),
                    other => {
                        return Err(format!("@reversible_step: unsupported store kind {:?}", other));
                    }
                };
                let eff_addr = if offset == 0 {
                    addr
                } else {
                    let co = f.fresh_val(Ty::I32);
                    let ea = f.fresh_val(Ty::I32);
                    ops.push(IrOp::ConstI32(co, offset as i32));
                    ops.push(IrOp::Binary(ea, IrBinOp::Add, addr, co));
                    ea
                };
                let old_v = f.fresh_val(kind.val_ty());
                ops.push(IrOp::Load { dst: old_v, buf, kind, addr: eff_addr, offset: 0 });

                // Skip logging when `old == new` for scalar I32/U8/U16/I64; always log V128
                let changed_opt = match kind {
                    MemKind::I32 | MemKind::I64 => {
                        let c = f.fresh_val(Ty::I32);
                        ops.push(IrOp::Binary(c, IrBinOp::Ne, old_v, val));
                        Some(c)
                    }
                    MemKind::U8 => {
                        let m = f.fresh_val(Ty::I32);
                        let nv = f.fresh_val(Ty::I32);
                        let c = f.fresh_val(Ty::I32);
                        ops.push(IrOp::ConstI32(m, 0xFF));
                        ops.push(IrOp::Binary(nv, IrBinOp::And, val, m));
                        ops.push(IrOp::Binary(c, IrBinOp::Ne, old_v, nv));
                        Some(c)
                    }
                    MemKind::U16 => {
                        let m = f.fresh_val(Ty::I32);
                        let nv = f.fresh_val(Ty::I32);
                        let c = f.fresh_val(Ty::I32);
                        ops.push(IrOp::ConstI32(m, 0xFFFF));
                        ops.push(IrOp::Binary(nv, IrBinOp::And, val, m));
                        ops.push(IrOp::Binary(c, IrBinOp::Ne, old_v, nv));
                        Some(c)
                    }
                    _ => None,
                };

                let cur_sp = f.fresh_val(Ty::I32);
                let crec = f.fresh_val(Ty::I32);
                let next_sp = f.fresh_val(Ty::I32);
                let cap_v = f.fresh_val(Ty::I32);
                let ovf = f.fresh_val(Ty::I32);
                let cb4 = f.fresh_val(Ty::I32);
                let rec_a = f.fresh_val(Ty::I32);
                let ktag_v = f.fresh_val(Ty::I32);
                let store_old_kind = match kind {
                    MemKind::U8 | MemKind::U16 => MemKind::I32,
                    other => other,
                };
                let push_ops = vec![
                    IrOp::SlotGet(cur_sp, sp_slot),
                    IrOp::ConstI32(crec, rec_bytes),
                    IrOp::Binary(next_sp, IrBinOp::Add, cur_sp, crec),
                    IrOp::ConstI32(cap_v, h_payload_cap),
                    IrOp::Binary(ovf, IrBinOp::GtU, next_sp, cap_v),
                    IrOp::If {
                        dst: None,
                        cond: ovf,
                        then_blk: IrBlock { ops: vec![IrOp::Trap], result: None },
                        else_blk: IrBlock::default(),
                    },
                    IrOp::ConstI32(cb4, h_base + 4),
                    IrOp::Binary(rec_a, IrBinOp::Add, cb4, cur_sp),
                    IrOp::Store { buf: Some(h_buf_id), kind: MemKind::I32, addr: rec_a, offset: 0, val: eff_addr },
                    IrOp::Store { buf: Some(h_buf_id), kind: store_old_kind, addr: rec_a, offset: 4, val: old_v },
                    IrOp::ConstI32(ktag_v, kind_tag),
                    IrOp::Store { buf: Some(h_buf_id), kind: MemKind::I32, addr: rec_a, offset: val_off_end, val: ktag_v },
                    IrOp::SlotSet(sp_slot, next_sp),
                ];
                if let Some(cond) = changed_opt {
                    ops.push(IrOp::If {
                        dst: None,
                        cond,
                        then_blk: IrBlock { ops: push_ops, result: None },
                        else_blk: IrBlock::default(),
                    });
                } else {
                    ops.extend(push_ops);
                }
                ops.push(IrOp::Store { buf, kind, addr, offset, val });
            }
            IrOp::Return(opt) => {
                emit_rev_epilogue(f, h_buf_id, h_base, h_payload_cap, mark_slot, sp_slot, &mut ops);
                ops.push(IrOp::Return(opt));
            }
            IrOp::If { dst, cond, then_blk, else_blk } => {
                let tb = instrument_rev_block(then_blk, f, state_bufs, h_buf_id, h_base, h_payload_cap, mark_slot, sp_slot)?;
                let eb = instrument_rev_block(else_blk, f, state_bufs, h_buf_id, h_base, h_payload_cap, mark_slot, sp_slot)?;
                ops.push(IrOp::If { dst, cond, then_blk: tb, else_blk: eb });
            }
            IrOp::For { iv, start, end, step, parallel, unroll, body } => {
                let bb = instrument_rev_block(body, f, state_bufs, h_buf_id, h_base, h_payload_cap, mark_slot, sp_slot)?;
                ops.push(IrOp::For { iv, start, end, step, parallel, unroll, body: bb });
            }
            IrOp::While { cond_blk, cond_val, body, unroll } => {
                let cb = instrument_rev_block(cond_blk, f, state_bufs, h_buf_id, h_base, h_payload_cap, mark_slot, sp_slot)?;
                let bb = instrument_rev_block(body, f, state_bufs, h_buf_id, h_base, h_payload_cap, mark_slot, sp_slot)?;
                ops.push(IrOp::While { cond_blk: cb, cond_val, body: bb, unroll });
            }
            other => ops.push(other),
        }
    }
    Ok(IrBlock { ops, result: blk.result })
}

/// Bit-level reversible synthesis for straight-line functions composed purely of Feistel shears
/// (`s[a] = s[a] +/-/^ f(other)`) and right-shift damping (`s[a] = s[a] >> k` or `>>> k`, `1 <= k <= 16`).
///
/// Instead of logging 12 bytes per `i32` store, pushes ONLY the `k` erased low bits into
/// `__rev_bits` (`bit_pos` at `b_base`, payload at `b_base + 4`), and pops `k` bits in `inv_<name>`
/// to reconstruct `s_old = (s_new << k) | erased_k_bits` bit-for-bit across all `i32`.
fn try_synthesize_bitpacked_shift_pair(
    orig: &crate::ir::IrFunc,
    state_bufs: &HashSet<crate::ir::BufId>,
    b_buf_id: crate::ir::BufId,
    b_base: i32,
    b_cap_bits: i32,
) -> Option<(crate::ir::IrFunc, crate::ir::IrFunc)> {
    use crate::ir::*;

    if orig.body.ops.iter().any(|op| {
        matches!(
            op,
            IrOp::If { .. }
                | IrOp::For { .. }
                | IrOp::While { .. }
                | IrOp::Call { .. }
                | IrOp::Return(_)
                | IrOp::Trap
                | IrOp::Break
                | IrOp::Fwht8 { checked: true, .. }
        )
    }) {
        return None;
    }

    let mut defs: HashMap<ValId, IrOp> = HashMap::new();
    let mut mutated_slots: HashSet<SlotId> = HashSet::new();
    for op in &orig.body.ops {
        if let Some(d) = op.def_val() {
            defs.insert(d, op.clone());
        }
        if let IrOp::SlotSet(s, _) = op {
            mutated_slots.insert(*s);
        }
    }

    enum StepOp {
        Feistel {
            bid: BufId,
            kind: MemKind,
            addr: ValId,
            offset: u32,
            inv_op: IrBinOp,
            rhs: ValId,
            active_fwd: FwdReloadMap,
        },
        Shift {
            bid: BufId,
            addr: ValId,
            offset: u32,
            k: i32,
            store_idx: usize,
            active_fwd: FwdReloadMap,
        },
    }

    let mut buf_ver: HashMap<BufId, u32> = HashMap::new();
    let mut load_ver: HashMap<ValId, u32> = HashMap::new();
    let mut live_fwd: HashMap<ValId, (BufId, MemKind, ValId, u32, u32)> = HashMap::new();
    let mut steps: Vec<StepOp> = Vec::new();
    let mut has_shift = false;

    for (oi, op) in orig.body.ops.iter().enumerate() {
        match op {
            IrOp::Load { dst, buf: Some(lb), .. } => {
                load_ver.insert(*dst, *buf_ver.get(lb).unwrap_or(&0));
                continue;
            }
            IrOp::Load { buf: None, .. } => return None,
            IrOp::Store { buf: None, .. } => return None,
            IrOp::Store { buf: Some(bid), kind, addr, offset, val } => {
                if !state_bufs.contains(bid) {
                    return None;
                }
                let IrOp::Binary(_, bop, a, b) = defs.get(val)? else {
                    return None;
                };
                let cur_bv = *buf_ver.get(bid).unwrap_or(&0);
                let is_self_load = |v: ValId| -> bool {
                    matches!(
                        defs.get(&v),
                        Some(IrOp::Load { buf: Some(lb), kind: lk, addr: la, offset: lo, .. })
                            if lb == bid
                                && lk == kind
                                && (la == addr
                                    || matches!(
                                        (defs.get(la), defs.get(addr)),
                                        (Some(IrOp::ConstI32(_, c1)), Some(IrOp::ConstI32(_, c2))) if c1 == c2
                                    ))
                                && lo == offset
                    ) && load_ver.get(&v).copied() == Some(cur_bv)
                };
                let active_fwd: FwdReloadMap = live_fwd
                    .iter()
                    .filter(|&(_, &(ob, _, _, _, ov))| ob != *bid && *buf_ver.get(&ob).unwrap_or(&0) == ov)
                    .map(|(&v, &(ob, ok, oa, oo, _))| (v, (ob, ok, oa, oo)))
                    .collect();

                // Case 1: `s[a] = s[a] >> k` or `>>> k` with `1 <= k <= 16`
                if *kind == MemKind::I32 && matches!(bop, IrBinOp::ShrS | IrBinOp::ShrU) && is_self_load(*a) {
                    if let Some(IrOp::ConstI32(_, k)) = defs.get(b) {
                        if *k >= 1
                            && *k <= 16
                            && straight_line_expr_replayable(
                                *addr,
                                *bid,
                                &active_fwd,
                                &buf_ver,
                                &load_ver,
                                &mutated_slots,
                                orig.params.len(),
                                &defs,
                            )
                        {
                            has_shift = true;
                            steps.push(StepOp::Shift {
                                bid: *bid,
                                addr: *addr,
                                offset: *offset,
                                k: *k,
                                store_idx: oi,
                                active_fwd,
                            });
                            let next_bv = cur_bv.wrapping_add(1);
                            buf_ver.insert(*bid, next_bv);
                            live_fwd.retain(|_, &mut (ob, _, _, _, _)| ob != *bid);
                            live_fwd.insert(*val, (*bid, *kind, *addr, *offset, next_bv));
                            continue;
                        }
                    }
                    return None;
                }

                // Case 2: strict Feistel shear `s[a] = s[a] +/-/^ rhs`
                if !matches!(bop, IrBinOp::Add | IrBinOp::Sub | IrBinOp::Xor) {
                    return None;
                }
                let rhs = if is_self_load(*a) {
                    *b
                } else if is_self_load(*b) && matches!(bop, IrBinOp::Add | IrBinOp::Xor) {
                    *a
                } else {
                    return None;
                };
                if !straight_line_expr_replayable(
                    *addr,
                    *bid,
                    &active_fwd,
                    &buf_ver,
                    &load_ver,
                    &mutated_slots,
                    orig.params.len(),
                    &defs,
                ) || !straight_line_expr_replayable(
                    rhs,
                    *bid,
                    &active_fwd,
                    &buf_ver,
                    &load_ver,
                    &mutated_slots,
                    orig.params.len(),
                    &defs,
                ) {
                    return None;
                }
                let inv_op = match bop {
                    IrBinOp::Add => IrBinOp::Sub,
                    IrBinOp::Sub => IrBinOp::Add,
                    IrBinOp::Xor => IrBinOp::Xor,
                    _ => unreachable!(),
                };
                steps.push(StepOp::Feistel {
                    bid: *bid,
                    kind: *kind,
                    addr: *addr,
                    offset: *offset,
                    inv_op,
                    rhs,
                    active_fwd,
                });
                let next_bv = cur_bv.wrapping_add(1);
                buf_ver.insert(*bid, next_bv);
                live_fwd.retain(|_, &mut (ob, _, _, _, _)| ob != *bid);
                if matches!(kind, MemKind::I32 | MemKind::I64 | MemKind::V128) {
                    live_fwd.insert(*val, (*bid, *kind, *addr, *offset, next_bv));
                }
            }
            _ => {}
        }
    }

    if !has_shift {
        return None;
    }

    let shift_by_idx: HashMap<usize, (BufId, ValId, u32, i32)> = steps
        .iter()
        .filter_map(|s| match *s {
            StepOp::Shift { bid, addr, offset, k, store_idx, .. } => Some((store_idx, (bid, addr, offset, k))),
            _ => None,
        })
        .collect();

    // 1. Build `<name>_rev`: original ops, injecting k-bit push into `__rev_bits` right before each Shift store
    let mut f_rev = orig.clone();
    f_rev.name = format!("{}_rev", orig.name);
    f_rev.exported = true;
    f_rev.caps.reversible_step = false;
    f_rev.kind = FnKind::Normal;

    let mut rev_ops = Vec::with_capacity(orig.body.ops.len() + shift_by_idx.len() * 24);
    for (oi, op) in orig.body.ops.iter().enumerate() {
        if let Some(&(bid, addr, offset, k)) = shift_by_idx.get(&oi) {
            let mask_k = (1i32 << k) - 1;
            let old_v = f_rev.fresh_val(Ty::I32);
            let cmask = f_rev.fresh_val(Ty::I32);
            let erased = f_rev.fresh_val(Ty::I32);
            let a_bp = f_rev.fresh_val(Ty::I32);
            let bp = f_rev.fresh_val(Ty::I32);
            let ck = f_rev.fresh_val(Ty::I32);
            let next_bp = f_rev.fresh_val(Ty::I32);
            let ccap = f_rev.fresh_val(Ty::I32);
            let ovf = f_rev.fresh_val(Ty::I32);
            let c3 = f_rev.fresh_val(Ty::I32);
            let c7 = f_rev.fresh_val(Ty::I32);
            let byte_idx = f_rev.fresh_val(Ty::I32);
            let bit_off = f_rev.fresh_val(Ty::I32);
            let cb4 = f_rev.fresh_val(Ty::I32);
            let wa = f_rev.fresh_val(Ty::I32);
            let cur_w = f_rev.fresh_val(Ty::I32);
            let sh_mask = f_rev.fresh_val(Ty::I32);
            let c_neg1 = f_rev.fresh_val(Ty::I32);
            let inv_mask = f_rev.fresh_val(Ty::I32);
            let cleared = f_rev.fresh_val(Ty::I32);
            let sh_val = f_rev.fresh_val(Ty::I32);
            let new_w = f_rev.fresh_val(Ty::I32);

            rev_ops.extend([
                IrOp::Load { dst: old_v, buf: Some(bid), kind: MemKind::I32, addr, offset },
                IrOp::ConstI32(cmask, mask_k),
                IrOp::Binary(erased, IrBinOp::And, old_v, cmask),
                IrOp::ConstI32(a_bp, b_base),
                IrOp::Load { dst: bp, buf: Some(b_buf_id), kind: MemKind::I32, addr: a_bp, offset: 0 },
                IrOp::ConstI32(ck, k),
                IrOp::Binary(next_bp, IrBinOp::Add, bp, ck),
                IrOp::ConstI32(ccap, b_cap_bits),
                IrOp::Binary(ovf, IrBinOp::GtU, next_bp, ccap),
                IrOp::If {
                    dst: None,
                    cond: ovf,
                    then_blk: IrBlock { ops: vec![IrOp::Trap], result: None },
                    else_blk: IrBlock::default(),
                },
                IrOp::ConstI32(c3, 3),
                IrOp::Binary(byte_idx, IrBinOp::ShrU, bp, c3),
                IrOp::ConstI32(c7, 7),
                IrOp::Binary(bit_off, IrBinOp::And, bp, c7),
                IrOp::ConstI32(cb4, b_base + 4),
                IrOp::Binary(wa, IrBinOp::Add, cb4, byte_idx),
                IrOp::Load { dst: cur_w, buf: Some(b_buf_id), kind: MemKind::I32, addr: wa, offset: 0 },
                IrOp::Binary(sh_mask, IrBinOp::Shl, cmask, bit_off),
                IrOp::ConstI32(c_neg1, -1),
                IrOp::Binary(inv_mask, IrBinOp::Xor, sh_mask, c_neg1),
                IrOp::Binary(cleared, IrBinOp::And, cur_w, inv_mask),
                IrOp::Binary(sh_val, IrBinOp::Shl, erased, bit_off),
                IrOp::Binary(new_w, IrBinOp::Or, cleared, sh_val),
                IrOp::Store { buf: Some(b_buf_id), kind: MemKind::I32, addr: wa, offset: 0, val: new_w },
                IrOp::Store { buf: Some(b_buf_id), kind: MemKind::I32, addr: a_bp, offset: 0, val: next_bp },
            ]);
        }
        rev_ops.push(op.clone());
    }
    f_rev.body.ops = rev_ops;

    // 2. Build `inv_<name>`: walk `steps` in reverse order
    let mut f_inv = IrFunc::new(
        format!("inv_{}", orig.name),
        true,
        false,
        FnKind::Normal,
        orig.params.clone(),
        Ty::Void,
    );
    let mut inv_ops = Vec::new();

    for step in steps.into_iter().rev() {
        let mut memo = HashMap::new();
        match step {
            StepOp::Feistel { bid, kind, addr, offset, inv_op, rhs, active_fwd } => {
                let n_addr = clone_replay_expr(addr, orig, &defs, &active_fwd, &mut f_inv, &mut inv_ops, &mut memo)?;
                let n_rhs = clone_replay_expr(rhs, orig, &defs, &active_fwd, &mut f_inv, &mut inv_ops, &mut memo)?;
                let cur_v = f_inv.fresh_val(kind.val_ty());
                let prev_v = f_inv.fresh_val(kind.val_ty());
                inv_ops.push(IrOp::Load { dst: cur_v, buf: Some(bid), kind, addr: n_addr, offset });
                inv_ops.push(IrOp::Binary(prev_v, inv_op, cur_v, n_rhs));
                inv_ops.push(IrOp::Store { buf: Some(bid), kind, addr: n_addr, offset, val: prev_v });
            }
            StepOp::Shift { bid, addr, offset, k, active_fwd, .. } => {
                let n_addr = clone_replay_expr(addr, orig, &defs, &active_fwd, &mut f_inv, &mut inv_ops, &mut memo)?;
                let mask_k = (1i32 << k) - 1;
                let a_bp = f_inv.fresh_val(Ty::I32);
                let bp = f_inv.fresh_val(Ty::I32);
                let ck = f_inv.fresh_val(Ty::I32);
                let under = f_inv.fresh_val(Ty::I32);
                let prev_bp = f_inv.fresh_val(Ty::I32);
                let c3 = f_inv.fresh_val(Ty::I32);
                let c7 = f_inv.fresh_val(Ty::I32);
                let byte_idx = f_inv.fresh_val(Ty::I32);
                let bit_off = f_inv.fresh_val(Ty::I32);
                let cb4 = f_inv.fresh_val(Ty::I32);
                let wa = f_inv.fresh_val(Ty::I32);
                let w = f_inv.fresh_val(Ty::I32);
                let shifted = f_inv.fresh_val(Ty::I32);
                let cmask = f_inv.fresh_val(Ty::I32);
                let erased = f_inv.fresh_val(Ty::I32);
                let cur_s = f_inv.fresh_val(Ty::I32);
                let hi_s = f_inv.fresh_val(Ty::I32);
                let restored = f_inv.fresh_val(Ty::I32);

                inv_ops.extend([
                    IrOp::ConstI32(a_bp, b_base),
                    IrOp::Load { dst: bp, buf: Some(b_buf_id), kind: MemKind::I32, addr: a_bp, offset: 0 },
                    IrOp::ConstI32(ck, k),
                    IrOp::Binary(under, IrBinOp::LtS, bp, ck),
                    IrOp::If {
                        dst: None,
                        cond: under,
                        then_blk: IrBlock { ops: vec![IrOp::Trap], result: None },
                        else_blk: IrBlock::default(),
                    },
                    IrOp::Binary(prev_bp, IrBinOp::Sub, bp, ck),
                    IrOp::Store { buf: Some(b_buf_id), kind: MemKind::I32, addr: a_bp, offset: 0, val: prev_bp },
                    IrOp::ConstI32(c3, 3),
                    IrOp::Binary(byte_idx, IrBinOp::ShrU, prev_bp, c3),
                    IrOp::ConstI32(c7, 7),
                    IrOp::Binary(bit_off, IrBinOp::And, prev_bp, c7),
                    IrOp::ConstI32(cb4, b_base + 4),
                    IrOp::Binary(wa, IrBinOp::Add, cb4, byte_idx),
                    IrOp::Load { dst: w, buf: Some(b_buf_id), kind: MemKind::I32, addr: wa, offset: 0 },
                    IrOp::Binary(shifted, IrBinOp::ShrU, w, bit_off),
                    IrOp::ConstI32(cmask, mask_k),
                    IrOp::Binary(erased, IrBinOp::And, shifted, cmask),
                    IrOp::Load { dst: cur_s, buf: Some(bid), kind: MemKind::I32, addr: n_addr, offset },
                    IrOp::Binary(hi_s, IrBinOp::Shl, cur_s, ck),
                    IrOp::Binary(restored, IrBinOp::Or, hi_s, erased),
                    IrOp::Store { buf: Some(bid), kind: MemKind::I32, addr: n_addr, offset, val: restored },
                ]);
            }
        }
    }
    f_inv.body = IrBlock { ops: inv_ops, result: None };
    Some((f_rev, f_inv))
}
