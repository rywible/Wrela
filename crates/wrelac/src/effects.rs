//! Transitive Segment Effect & Oracle-Barrier Checker (`wrelac/src/effects.rs`).
//!
//! Enforces compile-time segment capabilities across the static call graph:
//!   - `@pure`    : 0 memory reads, 0 memory writes (may only call `@pure` functions)
//!   - `@init`    : reads `{input, table, scratch}`, writes `{table, scratch}`
//!   - `@step`    : reads `{state, input, table, scratch}`, writes `{state, scratch}`
//!                  (cannot write `output`, cannot read or write `eval`)
//!   - `@observe` : reads `{state, input, table, scratch}`, writes `{output, scratch}`
//!                  (compile-time proof of observer-purity: cannot mutate `state` or touch `eval`)
//!   - `@eval`    : reads `{state, input, table, output, eval, scratch}`, writes `{eval, scratch}`
//!                  (host-only evaluation metrics; cannot mutate `state` or `output`)
//!   - `eval buffer` is strictly unreachable from `@pure`, `@init`, `@step`, and `@observe`.

use std::collections::{HashMap, HashSet};

use crate::ast::*;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SegMask(u8);

impl SegMask {
    const fn bit(seg: BufferSegment) -> u8 {
        match seg {
            BufferSegment::State => 1 << 0,
            BufferSegment::Input => 1 << 1,
            BufferSegment::Table => 1 << 2,
            BufferSegment::Output => 1 << 3,
            BufferSegment::Eval => 1 << 4,
            BufferSegment::Scratch => 1 << 5,
        }
    }

    fn insert(&mut self, seg: BufferSegment) {
        self.0 |= Self::bit(seg);
    }

    fn union_with(&mut self, other: SegMask) -> bool {
        let before = self.0;
        self.0 |= other.0;
        self.0 != before
    }

    fn contains(self, seg: BufferSegment) -> bool {
        (self.0 & Self::bit(seg)) != 0
    }

    fn is_empty(self) -> bool {
        self.0 == 0
    }

    fn segments(self) -> Vec<BufferSegment> {
        [
            BufferSegment::State,
            BufferSegment::Input,
            BufferSegment::Table,
            BufferSegment::Output,
            BufferSegment::Eval,
            BufferSegment::Scratch,
        ]
        .into_iter()
        .filter(|&s| self.contains(s))
        .collect()
    }
}

#[derive(Debug, Default)]
struct FnDirectEffects {
    reads: SegMask,
    writes: SegMask,
    callees: HashSet<String>,
    raw_mem_read: bool,
    raw_mem_write: bool,
}

fn root_buffer_name(e: &Expr) -> Option<&str> {
    let mut cur = e;
    loop {
        match cur {
            Expr::Var(nm) => return Some(nm.as_str()),
            Expr::Index(base, _) | Expr::Field(base, _) => cur = base,
            Expr::Ref(inner) | Expr::RefMut(inner) => cur = inner,
            _ => return None,
        }
    }
}

fn collect_place_indices(
    e: &Expr,
    buf_segs: &HashMap<String, BufferSegment>,
    eff: &mut FnDirectEffects,
) {
    match e {
        Expr::Index(base, idx) => {
            collect_expr(idx, buf_segs, eff);
            collect_place_indices(base, buf_segs, eff);
        }
        Expr::Field(base, _) | Expr::Ref(base) | Expr::RefMut(base) => {
            collect_place_indices(base, buf_segs, eff);
        }
        _ => {}
    }
}

fn collect_expr(
    e: &Expr,
    buf_segs: &HashMap<String, BufferSegment>,
    eff: &mut FnDirectEffects,
) {
    match e {
        Expr::Int(_) => {}
        Expr::Var(nm) => {
            if let Some(&seg) = buf_segs.get(nm) {
                eff.reads.insert(seg);
            }
        }
        Expr::Neg(x) => collect_expr(x, buf_segs, eff),
        Expr::Ref(x) => {
            if let Some(nm) = root_buffer_name(x) {
                if let Some(&seg) = buf_segs.get(nm) {
                    eff.reads.insert(seg);
                }
            }
            collect_place_indices(x, buf_segs, eff);
        }
        Expr::RefMut(x) => {
            if let Some(nm) = root_buffer_name(x) {
                if let Some(&seg) = buf_segs.get(nm) {
                    eff.reads.insert(seg);
                    eff.writes.insert(seg);
                }
            }
            collect_place_indices(x, buf_segs, eff);
        }
        Expr::Bin(_, a, b) => {
            collect_expr(a, buf_segs, eff);
            collect_expr(b, buf_segs, eff);
        }
        Expr::Field(base, _) => {
            // Check `soa.field` or `buf[i].field`
            if let Some(nm) = root_buffer_name(base) {
                if let Some(&seg) = buf_segs.get(nm) {
                    eff.reads.insert(seg);
                }
            }
            collect_expr(base, buf_segs, eff);
        }
        Expr::Index(base, idx) => {
            if let Some(nm) = root_buffer_name(base) {
                if let Some(&seg) = buf_segs.get(nm) {
                    eff.reads.insert(seg);
                }
            }
            collect_expr(base, buf_segs, eff);
            collect_expr(idx, buf_segs, eff);
        }
        Expr::StructLit(_, fields) => {
            for (_, v) in fields {
                collect_expr(v, buf_segs, eff);
            }
        }
        Expr::EnumLit(_, _, args) => {
            for a in args {
                collect_expr(a, buf_segs, eff);
            }
        }
        Expr::Call(nm, args) => {
            for a in args {
                collect_expr(a, buf_segs, eff);
            }
            if crate::builtins::is_load_builtin(nm) {
                eff.raw_mem_read = true;
            } else if crate::builtins::is_store_builtin(nm) {
                eff.raw_mem_write = true;
            } else if crate::builtins::lookup_builtin(nm).is_none() {
                eff.callees.insert(nm.clone());
            }
        }
        Expr::IfExpr { cond, then_blk, else_blk } => {
            collect_expr(cond, buf_segs, eff);
            collect_block(then_blk, buf_segs, eff);
            collect_block(else_blk, buf_segs, eff);
        }
        Expr::Match { scrutinee, arms } => {
            collect_expr(scrutinee, buf_segs, eff);
            for arm in arms {
                collect_block(&arm.body, buf_segs, eff);
            }
        }
    }
}

fn collect_block(
    blk: &Block,
    buf_segs: &HashMap<String, BufferSegment>,
    eff: &mut FnDirectEffects,
) {
    for st in &blk.stmts {
        match st {
            Stmt::Let { expr, .. } | Stmt::Assign { expr, .. } | Stmt::ExprStmt(expr) => {
                collect_expr(expr, buf_segs, eff);
            }
            Stmt::AssignPlace { target, expr } => {
                if let Some(nm) = root_buffer_name(target) {
                    if let Some(&seg) = buf_segs.get(nm) {
                        eff.writes.insert(seg);
                    }
                }
                collect_place_indices(target, buf_segs, eff);
                collect_expr(expr, buf_segs, eff);
            }
            Stmt::RevOp { target, rhs, .. } => {
                if let Some(nm) = root_buffer_name(target) {
                    if let Some(&seg) = buf_segs.get(nm) {
                        eff.reads.insert(seg);
                        eff.writes.insert(seg);
                    }
                }
                collect_place_indices(target, buf_segs, eff);
                collect_expr(rhs, buf_segs, eff);
            }
            Stmt::Swap { a, b } => {
                for t in [a, b] {
                    if let Some(nm) = root_buffer_name(t) {
                        if let Some(&seg) = buf_segs.get(nm) {
                            eff.reads.insert(seg);
                            eff.writes.insert(seg);
                        }
                    }
                    collect_place_indices(t, buf_segs, eff);
                }
            }
            Stmt::If { cond, then_blk, else_blk } => {
                collect_expr(cond, buf_segs, eff);
                collect_block(then_blk, buf_segs, eff);
                if let Some(eb) = else_blk {
                    collect_block(eb, buf_segs, eff);
                }
            }
            Stmt::While { cond, body, .. } => {
                collect_expr(cond, buf_segs, eff);
                collect_block(body, buf_segs, eff);
            }
            Stmt::For { start, end, body, .. } => {
                collect_expr(start, buf_segs, eff);
                collect_expr(end, buf_segs, eff);
                collect_block(body, buf_segs, eff);
            }
            Stmt::ComptimeFor { body, .. } => {
                collect_block(body, buf_segs, eff);
            }
            Stmt::Return(Some(e)) => collect_expr(e, buf_segs, eff),
            Stmt::Return(None) | Stmt::Break => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_expr(t, buf_segs, eff);
    }
}

/// Validates transitive segment effect contracts for every function in `prog`.
pub fn check_program_effects(prog: &Program) -> Result<(), String> {
    let mut buf_segs: HashMap<String, BufferSegment> = HashMap::new();
    for b in &prog.buffers {
        buf_segs.insert(b.name.clone(), b.segment);
    }
    for s in &prog.soas {
        buf_segs.insert(s.name.clone(), s.segment);
    }

    let mut effects: HashMap<String, FnDirectEffects> = HashMap::new();
    for f in &prog.fns {
        let mut eff = FnDirectEffects::default();
        collect_block(&f.body, &buf_segs, &mut eff);
        effects.insert(f.name.clone(), eff);
    }

    // Fixed-point transitive closure over the static call graph
    let fn_names: Vec<String> = prog.fns.iter().map(|f| f.name.clone()).collect();
    loop {
        let mut changed = false;
        for nm in &fn_names {
            let callees: Vec<String> = effects[nm].callees.iter().cloned().collect();
            let mut add_r = SegMask::default();
            let mut add_w = SegMask::default();
            let mut raw_r = false;
            let mut raw_w = false;
            for c in &callees {
                if let Some(ce) = effects.get(c) {
                    add_r.union_with(ce.reads);
                    add_w.union_with(ce.writes);
                    raw_r |= ce.raw_mem_read;
                    raw_w |= ce.raw_mem_write;
                }
            }
            let e = effects.get_mut(nm).unwrap();
            if e.reads.union_with(add_r) {
                changed = true;
            }
            if e.writes.union_with(add_w) {
                changed = true;
            }
            if raw_r && !e.raw_mem_read {
                e.raw_mem_read = true;
                changed = true;
            }
            if raw_w && !e.raw_mem_write {
                e.raw_mem_write = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    for f in &prog.fns {
        let eff = &effects[&f.name];
        let pfx = format!("{} (in fn '{}')", f.span.format_prefix(), f.name);
        match f.kind {
            FnKind::Pure => {
                if !eff.reads.is_empty() || !eff.writes.is_empty() || eff.raw_mem_read || eff.raw_mem_write {
                    return Err(format!(
                        "{pfx}: EFFECT VIOLATION: @pure function cannot read or write linear memory (reads={:?}, writes={:?})",
                        eff.reads.segments(),
                        eff.writes.segments()
                    ));
                }
            }
            FnKind::Observe => {
                if eff.writes.contains(BufferSegment::State) {
                    return Err(format!(
                        "{pfx}: EFFECT VIOLATION: @observe function must be state-pure (cannot mutate 'state' segment)"
                    ));
                }
                if eff.reads.contains(BufferSegment::Eval) || eff.writes.contains(BufferSegment::Eval) {
                    return Err(format!(
                        "{pfx}: ORACLE BARRIER VIOLATION: @observe function cannot access host-only 'eval' segment"
                    ));
                }
                if eff.writes.contains(BufferSegment::Table) || eff.writes.contains(BufferSegment::Input) {
                    return Err(format!(
                        "{pfx}: EFFECT VIOLATION: @observe function cannot write 'input' or 'table' segments"
                    ));
                }
            }
            FnKind::Step => {
                if eff.writes.contains(BufferSegment::Output) {
                    return Err(format!(
                        "{pfx}: EFFECT VIOLATION: @step function cannot write 'output' segment (use @observe)"
                    ));
                }
                if eff.reads.contains(BufferSegment::Eval) || eff.writes.contains(BufferSegment::Eval) {
                    return Err(format!(
                        "{pfx}: ORACLE BARRIER VIOLATION: @step function cannot access host-only 'eval' segment"
                    ));
                }
                if eff.writes.contains(BufferSegment::Table) || eff.writes.contains(BufferSegment::Input) {
                    return Err(format!(
                        "{pfx}: EFFECT VIOLATION: @step function cannot write 'input' or 'table' segments"
                    ));
                }
            }
            FnKind::Eval => {
                if eff.writes.contains(BufferSegment::State) || eff.writes.contains(BufferSegment::Output) {
                    return Err(format!(
                        "{pfx}: EFFECT VIOLATION: @eval function cannot mutate 'state' or 'output' segments"
                    ));
                }
            }
            FnKind::Init => {
                if eff.reads.contains(BufferSegment::Eval) || eff.writes.contains(BufferSegment::Eval) {
                    return Err(format!(
                        "{pfx}: ORACLE BARRIER VIOLATION: @init function cannot access host-only 'eval' segment"
                    ));
                }
            }
            FnKind::Normal | FnKind::Reversible | FnKind::Consume => {
                // Even unannotated functions cannot write `eval buffer` (only `@eval` may write `eval`!)
                if eff.writes.contains(BufferSegment::Eval) {
                    return Err(format!(
                        "{pfx}: SEGMENT WRITE VIOLATION: cannot write host-only 'eval' segment outside an '@eval' function"
                    ));
                }
            }
        }
    }

    Ok(())
}
