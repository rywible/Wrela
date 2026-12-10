//! Comptime Reflection & Staged Circuit Evaluation (`wrelac/src/comptime.rs`).
//!
//! Executes strictly at compile time (zero runtime bytes, zero runtime overhead) using
//! `wrelac`'s own deterministic `ir::Interpreter` (`ir.rs`) and `layout.rs` metadata:
//!   1. **Layout reflection:** `@size_of(T)`, `@offset_of(S, f)`, `@len(buf_or_soa)`,
//!      `@field_count(S)`, and unrolled `comptime_for f in @fields(S) { ... }`.
//!   2. **Staged comptime evaluation:** `@comptime fn` calls, `comptime { expr }`, and
//!      `@bake_lut4(fn_name, x)` (runs `fn_name(0..16)` through `ir::Interpreter` and bakes
//!      the 16-byte `v128_const` + `i8x16_swizzle` lookup directly into the circuit).
//!   3. **IR circuit introspection & contracts:** `@wcet(f)`, `@op_count(f)`, `@bounds_min(f)`,
//!      `@bounds_max(f)`, `@is_reversible(f)`, `@max_erased_bits(f)`, `@state_bytes()`, and
//!      `comptime_assert(cond, "msg")`.

use std::collections::HashMap;

use crate::ast::*;
use crate::desugar::{desugar_to_core, MemoryLayout};
use crate::ir::{
    analyze_tnum_intervals, compute_wcet, verify_module, Interpreter, Interval, IrModule, RtVal,
};
use crate::layout::eval_const;
use crate::lower_ir::lower_core_to_ir;
use crate::slice::count_block_ops;

const COMPTIME_EVAL_FUEL: usize = 100_000;

#[derive(Debug, Clone)]
struct FieldMeta {
    name: String,
    index: i64,
    offset: i64,
    size: i64,
}

#[derive(Debug, Clone)]
struct TypeMeta {
    size: i64,
    fields: Vec<FieldMeta>,
}

struct ComptimeCtx {
    consts: HashMap<String, (Type, i64)>,
    types: HashMap<String, TypeMeta>,
    buf_lens: HashMap<String, i64>,
    comptime_fns: HashMap<String, FnDef>,
    all_pure_fns: HashMap<String, FnDef>,
    /// Stage-2 inline IR introspection stubs (`__wrela_ir_q__<kind>__<target>`) emitted in runtime fns
    pending_ir_queries: Vec<String>,
    /// When `false` (expanding `comptime_assert`), IR queries stay unexpanded for Stage 2
    allow_ir_stubs: bool,
}

impl ComptimeCtx {
    fn build(prog: &Program) -> Result<Self, String> {
        let mut consts: HashMap<String, (Type, i64)> = HashMap::new();
        // First pass: evaluate simple integer consts (later pass re-evaluates consts using comptime!)
        for c in &prog.consts {
            if let Ok(v) = eval_const(&c.expr, &consts) {
                consts.insert(c.name.clone(), (c.ty.clone(), v));
            }
        }

        let mut types: HashMap<String, TypeMeta> = HashMap::new();
        for (nm, sz) in [
            ("u8", 1i64), ("u16", 2), ("i32", 4), ("u32", 4),
            ("fix16", 4), ("q15", 4), ("q12", 4), ("bam16", 4),
            ("q16", 4), ("q14", 4), ("q8", 4),
            ("i64", 8), ("u64", 8), ("v128", 16), ("i32x4", 16), ("u16x8", 16),
        ] {
            types.insert(
                nm.into(),
                TypeMeta { size: sz, fields: vec![] },
            );
        }

        let ty_size = |t: &Type, types: &HashMap<String, TypeMeta>| -> i64 {
            match t {
                Type::U8 => 1,
                Type::U16 => 2,
                Type::I64 => 8,
                Type::V128 => 16,
                Type::Void => 0,
                Type::Struct(sn) => types.get(sn).map(|m| m.size).unwrap_or(4),
                _ => 4,
            }
        };

        for s in &prog.structs {
            let mut off = 0i64;
            let mut max_align = 1i64;
            let mut flds = Vec::with_capacity(s.fields.len());
            for (idx, (fnm, fty)) in s.fields.iter().enumerate() {
                let sz = ty_size(fty, &types);
                let align = match fty {
                    Type::U8 => 1i64,
                    Type::U16 => 2,
                    Type::I64 => 8,
                    Type::V128 => 16,
                    Type::Struct(_) => sz.min(16).max(1),
                    _ => 4,
                };
                if align > max_align {
                    max_align = align;
                }
                if align > 1 {
                    let rem = off % align;
                    if rem != 0 {
                        off += align - rem;
                    }
                }
                flds.push(FieldMeta {
                    name: fnm.clone(),
                    index: idx as i64,
                    offset: off,
                    size: sz,
                });
                off += sz;
            }
            if max_align > 1 {
                let rem = off % max_align;
                if rem != 0 {
                    off += max_align - rem;
                }
            }
            types.insert(
                s.name.clone(),
                TypeMeta { size: off, fields: flds },
            );
        }

        let mut buf_lens: HashMap<String, i64> = HashMap::new();
        for b in &prog.buffers {
            let mut total = 1i64;
            let mut ok = true;
            for d in &b.dims {
                if let Ok(v) = eval_const(d, &consts) {
                    total = total.saturating_mul(v);
                } else {
                    ok = false;
                }
            }
            if ok {
                buf_lens.insert(b.name.clone(), total);
            }
        }
        for s in &prog.soas {
            let len_opt = eval_const(&s.len, &consts).ok();
            if let Some(len) = len_opt {
                buf_lens.insert(s.name.clone(), len);
            }
            let mut flds = Vec::with_capacity(s.fields.len());
            let mut off = 0i64;
            for (idx, (fnm, fty)) in s.fields.iter().enumerate() {
                let sz = ty_size(fty, &types);
                flds.push(FieldMeta {
                    name: fnm.clone(),
                    index: idx as i64,
                    offset: off,
                    size: sz,
                });
                off += sz;
                if let Some(len) = len_opt {
                    buf_lens.insert(format!("{}__{}", s.name, fnm), len);
                }
            }
            types.insert(
                s.name.clone(),
                TypeMeta { size: off, fields: flds },
            );
        }

        let mut comptime_fns = HashMap::new();
        let mut all_pure_fns = HashMap::new();
        for f in &prog.fns {
            if f.caps.comptime_fn {
                comptime_fns.insert(f.name.clone(), f.clone());
                all_pure_fns.insert(f.name.clone(), f.clone());
            } else if matches!(f.kind, FnKind::Pure | FnKind::Normal) {
                all_pure_fns.insert(f.name.clone(), f.clone());
            }
        }

        Ok(Self {
            consts,
            types,
            buf_lens,
            comptime_fns,
            all_pure_fns,
            pending_ir_queries: Vec::new(),
            allow_ir_stubs: true,
        })
    }

    fn refresh_buf_lens(&mut self, prog: &Program) {
        for b in &prog.buffers {
            let mut total = 1i64;
            let mut ok = true;
            for d in &b.dims {
                if let Ok(v) = eval_const(d, &self.consts) {
                    total = total.saturating_mul(v);
                } else {
                    ok = false;
                }
            }
            if ok {
                self.buf_lens.insert(b.name.clone(), total);
            }
        }
        for s in &prog.soas {
            if let Ok(len) = eval_const(&s.len, &self.consts) {
                self.buf_lens.insert(s.name.clone(), len);
                for (fnm, _) in &s.fields {
                    self.buf_lens.insert(format!("{}__{}", s.name, fnm), len);
                }
            }
        }
    }

    /// Evaluates a pure/`.Wrela` function `fn_name(args...)` at compile time via `ir::Interpreter`,
    /// compiling ONLY the transitive call closure of `fn_name` so unrelated buffer-using functions
    /// never poison comptime evaluation!
    fn eval_fn_via_ir(&mut self, fn_name: &str, args: &[i32]) -> Result<i32, String> {
        let mut reachable: Vec<String> = Vec::new();
        let mut visited: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut work = vec![fn_name.to_string()];
        fn collect_calls_in_expr(e: &Expr, out: &mut Vec<String>) {
            match e {
                Expr::Call(nm, args) => {
                    out.push(nm.clone());
                    for a in args { collect_calls_in_expr(a, out); }
                }
                Expr::Bin(_, a, b) | Expr::Index(a, b) => {
                    collect_calls_in_expr(a, out);
                    collect_calls_in_expr(b, out);
                }
                Expr::Neg(x) | Expr::Ref(x) | Expr::RefMut(x) | Expr::Field(x, _) => collect_calls_in_expr(x, out),
                Expr::StructLit(_, fs) => for (_, v) in fs { collect_calls_in_expr(v, out); },
                Expr::EnumLit(_, _, args) => for a in args { collect_calls_in_expr(a, out); },
                Expr::IfExpr { cond, then_blk, else_blk } => {
                    collect_calls_in_expr(cond, out);
                    collect_calls_in_blk(then_blk, out);
                    collect_calls_in_blk(else_blk, out);
                }
                Expr::Match { scrutinee, arms } => {
                    collect_calls_in_expr(scrutinee, out);
                    for a in arms { collect_calls_in_blk(&a.body, out); }
                }
                _ => {}
            }
        }
        fn collect_calls_in_blk(blk: &Block, out: &mut Vec<String>) {
            for st in &blk.stmts {
                match st {
                    Stmt::Let { expr, .. } | Stmt::Assign { expr, .. } | Stmt::ExprStmt(expr) => {
                        collect_calls_in_expr(expr, out);
                    }
                    Stmt::AssignPlace { target, expr } | Stmt::RevOp { target, rhs: expr, .. } => {
                        collect_calls_in_expr(target, out);
                        collect_calls_in_expr(expr, out);
                    }
                    Stmt::Swap { a, b } => { collect_calls_in_expr(a, out); collect_calls_in_expr(b, out); }
                    Stmt::If { cond, then_blk, else_blk } => {
                        collect_calls_in_expr(cond, out);
                        collect_calls_in_blk(then_blk, out);
                        if let Some(eb) = else_blk { collect_calls_in_blk(eb, out); }
                    }
                    Stmt::While { cond, body, .. } => {
                        collect_calls_in_expr(cond, out);
                        collect_calls_in_blk(body, out);
                    }
                    Stmt::For { start, end, body, .. } => {
                        collect_calls_in_expr(start, out);
                        collect_calls_in_expr(end, out);
                        collect_calls_in_blk(body, out);
                    }
                    Stmt::ComptimeFor { body, .. } => collect_calls_in_blk(body, out),
                    Stmt::Return(Some(e)) => collect_calls_in_expr(e, out),
                    Stmt::Break | Stmt::Return(None) => {}
                }
            }
            if let Some(t) = &blk.tail {
                collect_calls_in_expr(t, out);
            }
        }

        while let Some(cur) = work.pop() {
            if !visited.insert(cur.clone()) {
                continue;
            }
            if let Some(f) = self.all_pure_fns.get(&cur) {
                reachable.push(cur);
                let mut callees = Vec::new();
                collect_calls_in_blk(&f.body, &mut callees);
                for c in callees {
                    if self.all_pure_fns.contains_key(&c) && !visited.contains(&c) {
                        work.push(c);
                    }
                }
            }
        }
        if !reachable.iter().any(|n| n == fn_name) {
            return Err(format!("comptime: unknown pure/@comptime function '{fn_name}'"));
        }

        let mut mini = Program::default();
        for (nm, (ty, v)) in &self.consts {
            mini.consts.push(ConstDef {
                name: nm.clone(),
                ty: ty.clone(),
                expr: Expr::Int(*v),
                span: Span::default(),
            });
        }
        for nm in &reachable {
            let mut fc = self.all_pure_fns[nm].clone();
            if has_comptime_syntax(&fc.body) {
                fc.body = self.expand_block(&fc.body, None)?;
            }
            fc.exported = true;
            fc.kind = FnKind::Normal;
            fc.caps = CircuitCaps::default();
            mini.fns.push(fc);
        }
        let des = desugar_to_core(&mini, false)?;
        let ir = lower_core_to_ir(&des.core, &des.layout)?;
        verify_module(&ir)?;
        let mut interp = Interpreter::new_with_fuel(&ir, COMPTIME_EVAL_FUEL);
        let rt_args: Vec<RtVal> = args.iter().map(|&a| RtVal::I32(a)).collect();
        let res = interp.call(&ir, fn_name, &rt_args)?;
        Ok(res.as_i32())
    }

    fn expand_expr(&mut self, e: &Expr, field_sub: Option<(&str, &FieldMeta)>) -> Result<Expr, String> {
        match e {
            Expr::Int(v) => Ok(Expr::Int(*v)),
            Expr::Var(nm) => {
                if let Some((var, fm)) = field_sub {
                    if nm == var {
                        return Ok(Expr::Var(fm.name.clone()));
                    }
                }
                Ok(Expr::Var(nm.clone()))
            }
            Expr::Neg(x) => Ok(Expr::Neg(Box::new(self.expand_expr(x, field_sub)?))),
            Expr::Ref(x) => Ok(Expr::Ref(Box::new(self.expand_expr(x, field_sub)?))),
            Expr::RefMut(x) => Ok(Expr::RefMut(Box::new(self.expand_expr(x, field_sub)?))),
            Expr::Bin(op, a, b) => Ok(Expr::Bin(
                *op,
                Box::new(self.expand_expr(a, field_sub)?),
                Box::new(self.expand_expr(b, field_sub)?),
            )),
            Expr::Field(base, fname) => {
                let nb = self.expand_expr(base, field_sub)?;
                let nf = if let Some((var, fm)) = field_sub {
                    if fname == var {
                        fm.name.clone()
                    } else {
                        fname.clone()
                    }
                } else {
                    fname.clone()
                };
                Ok(Expr::Field(Box::new(nb), nf))
            }
            Expr::Index(base, idx) => Ok(Expr::Index(
                Box::new(self.expand_expr(base, field_sub)?),
                Box::new(self.expand_expr(idx, field_sub)?),
            )),
            Expr::StructLit(sn, fs) => {
                let mut out = Vec::with_capacity(fs.len());
                for (fnm, fv) in fs {
                    out.push((fnm.clone(), self.expand_expr(fv, field_sub)?));
                }
                Ok(Expr::StructLit(sn.clone(), out))
            }
            Expr::EnumLit(en, vn, args) => {
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    out.push(self.expand_expr(a, field_sub)?);
                }
                Ok(Expr::EnumLit(en.clone(), vn.clone(), out))
            }
            Expr::IfExpr { cond, then_blk, else_blk } => Ok(Expr::IfExpr {
                cond: Box::new(self.expand_expr(cond, field_sub)?),
                then_blk: self.expand_block(then_blk, field_sub)?,
                else_blk: self.expand_block(else_blk, field_sub)?,
            }),
            Expr::Match { scrutinee, arms } => {
                let sc = self.expand_expr(scrutinee, field_sub)?;
                let mut out_arms = Vec::with_capacity(arms.len());
                for arm in arms {
                    out_arms.push(MatchArm {
                        enum_name: arm.enum_name.clone(),
                        variant: arm.variant.clone(),
                        bindings: arm.bindings.clone(),
                        body: self.expand_block(&arm.body, field_sub)?,
                    });
                }
                Ok(Expr::Match { scrutinee: Box::new(sc), arms: out_arms })
            }
            Expr::Call(nm, args) => {
                match nm.as_str() {
                    "@size_of" => {
                        if args.len() != 1 {
                            return Err("@size_of expects 1 type/struct argument".into());
                        }
                        let Expr::Var(tnm) = &args[0] else {
                            return Err("@size_of argument must be a type or struct name".into());
                        };
                        let meta = self
                            .types
                            .get(tnm)
                            .ok_or_else(|| format!("@size_of: unknown type '{tnm}'"))?;
                        Ok(Expr::Int(meta.size))
                    }
                    "@offset_of" => {
                        if args.len() != 2 {
                            return Err("@offset_of expects (StructName, field_name)".into());
                        }
                        let (Expr::Var(snm), Expr::Var(fnm)) = (&args[0], &args[1]) else {
                            return Err("@offset_of arguments must be identifiers".into());
                        };
                        let meta = self
                            .types
                            .get(snm)
                            .ok_or_else(|| format!("@offset_of: unknown struct '{snm}'"))?;
                        let resolved_f = if let Some((v, fm)) = field_sub {
                            if fnm == v { fm.name.as_str() } else { fnm.as_str() }
                        } else {
                            fnm.as_str()
                        };
                        let fm = meta
                            .fields
                            .iter()
                            .find(|f| f.name == resolved_f)
                            .ok_or_else(|| format!("@offset_of: struct '{snm}' has no field '{resolved_f}'"))?;
                        Ok(Expr::Int(fm.offset))
                    }
                    "@field_count" => {
                        if args.len() != 1 {
                            return Err("@field_count expects 1 struct/soa name".into());
                        }
                        let Expr::Var(snm) = &args[0] else {
                            return Err("@field_count argument must be an identifier".into());
                        };
                        let meta = self
                            .types
                            .get(snm)
                            .ok_or_else(|| format!("@field_count: unknown struct/soa '{snm}'"))?;
                        Ok(Expr::Int(meta.fields.len() as i64))
                    }
                    "@len" => {
                        if args.len() != 1 {
                            return Err("@len expects 1 buffer/soa name".into());
                        }
                        let Expr::Var(bnm) = &args[0] else {
                            return Err("@len argument must be a buffer/soa name".into());
                        };
                        let &l = self
                            .buf_lens
                            .get(bnm)
                            .ok_or_else(|| format!("@len: unknown buffer/soa '{bnm}'"))?;
                        Ok(Expr::Int(l))
                    }
                    "@field_index" | "@field_offset" | "@field_size" => {
                        let Some((var, fm)) = field_sub else {
                            return Err(format!("{nm} can only be used inside `comptime_for`"));
                        };
                        if args.len() != 1 {
                            return Err(format!("{nm} expects 1 comptime_for field variable"));
                        }
                        let Expr::Var(v) = &args[0] else {
                            return Err(format!("{nm} argument must be loop variable '{var}'"));
                        };
                        if v != var {
                            return Err(format!("{nm}: expected loop variable '{var}', got '{v}'"));
                        }
                        Ok(Expr::Int(match nm.as_str() {
                            "@field_index" => fm.index,
                            "@field_offset" => fm.offset,
                            "@field_size" => fm.size,
                            _ => unreachable!(),
                        }))
                    }
                    "@state_bytes" => {
                        if !args.is_empty() {
                            return Err("@state_bytes() takes 0 arguments".into());
                        }
                        if !self.allow_ir_stubs {
                            return Ok(Expr::Call(nm.clone(), vec![]));
                        }
                        let stub = "__wrela_ir_q__state_bytes__".to_string();
                        if !self.pending_ir_queries.contains(&stub) {
                            self.pending_ir_queries.push(stub.clone());
                        }
                        Ok(Expr::Call(stub, vec![]))
                    }
                    "@wcet" | "@op_count" | "@bounds_min" | "@bounds_max" | "@is_reversible" | "@max_erased_bits" => {
                        if args.len() != 1 {
                            return Err(format!("{nm} expects 1 function name argument"));
                        }
                        let Expr::Var(fnm) = &args[0] else {
                            return Err(format!("{nm} argument must be a function name"));
                        };
                        if !self.allow_ir_stubs {
                            return Ok(Expr::Call(nm.clone(), vec![Expr::Var(fnm.clone())]));
                        }
                        let stub = format!("__wrela_ir_q__{}__{}", &nm[1..], fnm);
                        if !self.pending_ir_queries.contains(&stub) {
                            self.pending_ir_queries.push(stub.clone());
                        }
                        Ok(Expr::Call(stub, vec![]))
                    }
                    "@comptime" => {
                        if args.len() != 1 {
                            return Err("comptime { ... } expects 1 expression".into());
                        }
                        let exp = self.expand_expr(&args[0], field_sub)?;
                        let v = eval_const(&exp, &self.consts)?;
                        Ok(Expr::Int(v))
                    }
                    "@bake_lut4" => {
                        if args.len() != 2 {
                            return Err("@bake_lut4(fn_name, x) expects 2 arguments".into());
                        }
                        let Expr::Var(fn_name) = &args[0] else {
                            return Err("@bake_lut4 first argument must be a function name".into());
                        };
                        let x_exp = self.expand_expr(&args[1], field_sub)?;
                        let mut vals = [0i32; 16];
                        let mut all_i8 = true;
                        let mut all_u8 = true;
                        for i in 0..16i32 {
                            let r = self.eval_fn_via_ir(fn_name, &[i])?;
                            vals[i as usize] = r;
                            if r < -128 || r > 127 {
                                all_i8 = false;
                            }
                            if r < 0 || r > 255 {
                                all_u8 = false;
                            }
                        }
                        if !all_i8 && !all_u8 {
                            return Err(format!(
                                "@bake_lut4('{fn_name}'): evaluated outputs {:?} do not fit in 8-bit signed [-128,127] or unsigned [0,255]",
                                vals
                            ));
                        }
                        let tbl_args: Vec<Expr> = vals.iter().map(|&v| Expr::Int((v as u8) as i64)).collect();
                        let tbl = Expr::Call("v128_const".into(), tbl_args);
                        let splat = Expr::Call("i8x16_splat".into(), vec![x_exp]);
                        let swz = Expr::Call("i8x16_swizzle".into(), vec![tbl, splat]);
                        let ext = if all_i8 { "i8x16_extract_s" } else { "i8x16_extract_u" };
                        Ok(Expr::Call(ext.into(), vec![swz, Expr::Int(0)]))
                    }
                    _ => {
                        let mut new_args = Vec::with_capacity(args.len());
                        for a in args {
                            new_args.push(self.expand_expr(a, field_sub)?);
                        }
                        // If calling a `@comptime fn` with all constant arguments, evaluate via `ir::Interpreter`!
                        if self.comptime_fns.contains_key(nm) {
                            let mut cargs = Vec::with_capacity(new_args.len());
                            let mut all_const = true;
                            for a in &new_args {
                                if let Ok(v) = eval_const(a, &self.consts) {
                                    cargs.push(v as i32);
                                } else {
                                    all_const = false;
                                    break;
                                }
                            }
                            if all_const {
                                let res = self.eval_fn_via_ir(nm, &cargs)?;
                                return Ok(Expr::Int(res as i64));
                            }
                        }
                        Ok(Expr::Call(nm.clone(), new_args))
                    }
                }
            }
        }
    }

    fn expand_block(&mut self, blk: &Block, field_sub: Option<(&str, &FieldMeta)>) -> Result<Block, String> {
        let mut stmts = Vec::with_capacity(blk.stmts.len());
        for st in &blk.stmts {
            match st {
                Stmt::ComptimeFor { var, target, body } => {
                    let meta = self
                        .types
                        .get(target)
                        .ok_or_else(|| format!("comptime_for: unknown struct/soa '{target}'"))?
                        .clone();
                    if meta.fields.is_empty() {
                        return Err(format!("comptime_for: '{target}' has no fields"));
                    }
                    for fm in &meta.fields {
                        let unrolled = self.expand_block(body, Some((var.as_str(), fm)))?;
                        stmts.extend(unrolled.stmts);
                        if let Some(t) = unrolled.tail {
                            stmts.push(Stmt::ExprStmt(*t));
                        }
                    }
                }
                Stmt::Let { name, ty, expr } => stmts.push(Stmt::Let {
                    name: name.clone(),
                    ty: ty.clone(),
                    expr: self.expand_expr(expr, field_sub)?,
                }),
                Stmt::Assign { name, expr } => stmts.push(Stmt::Assign {
                    name: name.clone(),
                    expr: self.expand_expr(expr, field_sub)?,
                }),
                Stmt::AssignPlace { target, expr } => stmts.push(Stmt::AssignPlace {
                    target: self.expand_expr(target, field_sub)?,
                    expr: self.expand_expr(expr, field_sub)?,
                }),
                Stmt::RevOp { op, target, rhs } => stmts.push(Stmt::RevOp {
                    op: *op,
                    target: self.expand_expr(target, field_sub)?,
                    rhs: self.expand_expr(rhs, field_sub)?,
                }),
                Stmt::Swap { a, b } => stmts.push(Stmt::Swap {
                    a: self.expand_expr(a, field_sub)?,
                    b: self.expand_expr(b, field_sub)?,
                }),
                Stmt::If { cond, then_blk, else_blk } => stmts.push(Stmt::If {
                    cond: self.expand_expr(cond, field_sub)?,
                    then_blk: self.expand_block(then_blk, field_sub)?,
                    else_blk: match else_blk {
                        Some(eb) => Some(self.expand_block(eb, field_sub)?),
                        None => None,
                    },
                }),
                Stmt::While { cond, body, unroll } => stmts.push(Stmt::While {
                    cond: self.expand_expr(cond, field_sub)?,
                    body: self.expand_block(body, field_sub)?,
                    unroll: *unroll,
                }),
                Stmt::For { var, start, end, body, parallel, unroll } => stmts.push(Stmt::For {
                    var: var.clone(),
                    start: self.expand_expr(start, field_sub)?,
                    end: self.expand_expr(end, field_sub)?,
                    body: self.expand_block(body, field_sub)?,
                    parallel: *parallel,
                    unroll: *unroll,
                }),
                Stmt::Break => stmts.push(Stmt::Break),
                Stmt::Return(opt) => stmts.push(Stmt::Return(match opt {
                    Some(e) => Some(self.expand_expr(e, field_sub)?),
                    None => None,
                })),
                Stmt::ExprStmt(e) => stmts.push(Stmt::ExprStmt(self.expand_expr(e, field_sub)?)),
            }
        }
        let tail = match &blk.tail {
            Some(t) => Some(Box::new(self.expand_expr(t, field_sub)?)),
            None => None,
        };
        Ok(Block { stmts, tail })
    }
}

fn has_comptime_syntax(blk: &Block) -> bool {
    fn expr_has(e: &Expr) -> bool {
        match e {
            Expr::Call(nm, args) => nm.starts_with('@') || args.iter().any(expr_has),
            Expr::Bin(_, a, b) | Expr::Index(a, b) => expr_has(a) || expr_has(b),
            Expr::Neg(x) | Expr::Ref(x) | Expr::RefMut(x) | Expr::Field(x, _) => expr_has(x),
            Expr::StructLit(_, fs) => fs.iter().any(|(_, v)| expr_has(v)),
            Expr::EnumLit(_, _, args) => args.iter().any(expr_has),
            Expr::IfExpr { cond, then_blk, else_blk } => {
                expr_has(cond) || has_comptime_syntax(then_blk) || has_comptime_syntax(else_blk)
            }
            Expr::Match { scrutinee, arms } => {
                expr_has(scrutinee) || arms.iter().any(|a| has_comptime_syntax(&a.body))
            }
            _ => false,
        }
    }
    for st in &blk.stmts {
        match st {
            Stmt::ComptimeFor { .. } => return true,
            Stmt::Let { expr, .. } | Stmt::Assign { expr, .. } | Stmt::ExprStmt(expr) => {
                if expr_has(expr) { return true; }
            }
            Stmt::AssignPlace { target, expr } | Stmt::RevOp { target, rhs: expr, .. } => {
                if expr_has(target) || expr_has(expr) { return true; }
            }
            Stmt::Swap { a, b } => if expr_has(a) || expr_has(b) { return true; },
            Stmt::If { cond, then_blk, else_blk } => {
                if expr_has(cond) || has_comptime_syntax(then_blk) || else_blk.as_ref().map_or(false, has_comptime_syntax) {
                    return true;
                }
            }
            Stmt::While { cond, body, .. } => if expr_has(cond) || has_comptime_syntax(body) { return true; },
            Stmt::For { start, end, body, .. } => {
                if expr_has(start) || expr_has(end) || has_comptime_syntax(body) { return true; }
            }
            Stmt::Return(Some(e)) => if expr_has(e) { return true; },
            Stmt::Break | Stmt::Return(None) => {}
        }
    }
    blk.tail.as_ref().map_or(false, |t| expr_has(t))
}

/// Stage 1 Comptime Pass: expands layout reflection, `comptime_for`, `@comptime fn` calls,
/// `comptime { ... }`, and `@bake_lut4` directly into pure AST before desugaring.
pub fn expand_ast_comptime(prog: &Program) -> Result<Program, String> {
    let needs_expansion = !prog.comptime_asserts.is_empty()
        || prog.fns.iter().any(|f| f.caps.comptime_fn || has_comptime_syntax(&f.body))
        || prog.consts.iter().any(|c| has_comptime_syntax(&Block { stmts: vec![], tail: Some(Box::new(c.expr.clone())) }))
        || prog.buffers.iter().any(|b| b.dims.iter().any(|d| has_comptime_syntax(&Block { stmts: vec![], tail: Some(Box::new(d.clone())) })))
        || prog.soas.iter().any(|s| has_comptime_syntax(&Block { stmts: vec![], tail: Some(Box::new(s.len.clone())) }));
    if !needs_expansion {
        return Ok(prog.clone());
    }

    let mut ctx = ComptimeCtx::build(prog)?;
    let mut out = prog.clone();

    // 1. Expand const expressions first (supports `const X: i32 = @size_of(Body);` or `my_ct_fn(5)`)
    for c in &mut out.consts {
        let exp = ctx.expand_expr(&c.expr, None)?;
        if let Ok(v) = eval_const(&exp, &ctx.consts) {
            ctx.consts.insert(c.name.clone(), (c.ty.clone(), v));
            c.expr = Expr::Int(v);
        } else {
            c.expr = exp;
        }
    }
    // 2. Expand buffer dims & SoA lengths (supports `state buffer b[@size_of(Body)]: i32;` and `@len(s)`!)
    for b in &mut out.buffers {
        for d in &mut b.dims {
            let exp = ctx.expand_expr(d, None)?;
            if let Ok(v) = eval_const(&exp, &ctx.consts) {
                *d = Expr::Int(v);
            } else {
                *d = exp;
            }
        }
    }
    for s in &mut out.soas {
        let exp = ctx.expand_expr(&s.len, None)?;
        if let Ok(v) = eval_const(&exp, &ctx.consts) {
            s.len = Expr::Int(v);
        } else {
            s.len = exp;
        }
    }
    ctx.refresh_buf_lens(&out);

    // 3. Expand every function body (inline IR queries become `__wrela_ir_q__*` stubs)
    ctx.allow_ir_stubs = true;
    for f in &mut out.fns {
        f.body = ctx.expand_block(&f.body, None)?;
    }

    // 4. Partially expand layout/comptime calls inside `comptime_assert` conditions
    //    while keeping IR introspection queries (`@wcet`, `@op_count`, etc.) intact for Stage 2!
    ctx.allow_ir_stubs = false;
    for ca in &mut out.comptime_asserts {
        ca.cond = ctx.expand_expr(&ca.cond, None)?;
    }

    // Emit placeholder stub definitions for inline IR reflection queries used in runtime function bodies
    for stub in ctx.pending_ir_queries {
        out.fns.push(FnDef {
            name: stub,
            exported: false,
            inline_hint: false,
            diff_hint: false,
            kind: FnKind::Pure,
            caps: CircuitCaps::default(),
            params: vec![],
            ret: Type::I32,
            body: Block { stmts: vec![], tail: Some(Box::new(Expr::Int(0))) },
            span: Span::default(),
        });
    }

    Ok(out)
}

/// Evaluates an IR introspection query (`wcet`, `op_count`, `bounds_min`, `bounds_max`,
/// `is_reversible`, `max_erased_bits`, `state_bytes`) directly on a compiled `IrModule`.
/// Returns `i32::MAX as i64` for unbounded `@wcet` (never negative `-1`!).
fn eval_ir_query(kind: &str, target: &str, ir_mod: &IrModule) -> Result<i64, String> {
    match kind {
        "state_bytes" => Ok(ir_mod.layout.state.len as i64),
        "wcet" => {
            let fid = ir_mod
                .fn_by_name(target)
                .ok_or_else(|| format!("@wcet: unknown function '{target}'"))?;
            Ok(compute_wcet(ir_mod, fid)
                .map(|w| w.min(i32::MAX as u64) as i64)
                .unwrap_or(i32::MAX as i64))
        }
        "op_count" => {
            let fid = ir_mod
                .fn_by_name(target)
                .ok_or_else(|| format!("@op_count: unknown function '{target}'"))?;
            Ok(count_block_ops(&ir_mod.funcs[fid.0 as usize].body) as i64)
        }
        "bounds_min" | "bounds_max" => {
            let fid = ir_mod
                .fn_by_name(target)
                .ok_or_else(|| format!("@{kind}: unknown function '{target}'"))?;
            let f = &ir_mod.funcs[fid.0 as usize];
            let abs = analyze_tnum_intervals(f);
            let iv = f
                .body
                .result
                .and_then(|r| abs.get(&r).map(|a| a.iv))
                .unwrap_or(Interval::TOP_I32);
            Ok(if kind == "bounds_min" { iv.lo } else { iv.hi })
        }
        "is_reversible" => {
            let fid = ir_mod
                .fn_by_name(target)
                .ok_or_else(|| format!("@is_reversible: unknown function '{target}'"))?;
            let f = &ir_mod.funcs[fid.0 as usize];
            let is_rev = f.kind == FnKind::Reversible
                || crate::reversible::compute_max_erased_bits(ir_mod, f) == 0;
            Ok(is_rev as i64)
        }
        "max_erased_bits" => {
            let fid = ir_mod
                .fn_by_name(target)
                .ok_or_else(|| format!("@max_erased_bits: unknown function '{target}'"))?;
            let f = &ir_mod.funcs[fid.0 as usize];
            Ok(crate::reversible::compute_max_erased_bits(ir_mod, f) as i64)
        }
        _ => Err(format!("unknown IR introspection query '@{kind}'")),
    }
}

/// Stage 2 Inline IR Reflection Pass: resolves every `__wrela_ir_q__<kind>__<target>()` call
/// inside runtime function bodies into an exact `IrOp::ConstI32(val)` baked straight into the IR.
/// Returns the number of resolved query stubs.
pub fn resolve_inline_ir_queries(ir_mod: &mut IrModule) -> Result<usize, String> {
    use crate::ir::{FnId, IrBlock, IrOp};
    let mut resolved: HashMap<FnId, i32> = HashMap::new();
    for (idx, f) in ir_mod.funcs.iter().enumerate() {
        if let Some(rest) = f.name.strip_prefix("__wrela_ir_q__") {
            let parts: Vec<&str> = rest.splitn(2, "__").collect();
            if parts.len() == 2 {
                let val = eval_ir_query(parts[0], parts[1], ir_mod)?;
                resolved.insert(FnId(idx as u32), val as i32);
            }
        }
    }
    if resolved.is_empty() {
        return Ok(0);
    }

    fn patch_block(blk: &mut IrBlock, resolved: &HashMap<FnId, i32>) {
        let mut i = 0;
        while i < blk.ops.len() {
            match &mut blk.ops[i] {
                IrOp::Call { dst: Some(d), callee, .. } => {
                    if let Some(&v) = resolved.get(callee) {
                        let dst_id = *d;
                        blk.ops[i] = IrOp::ConstI32(dst_id, v);
                    }
                    i += 1;
                }
                IrOp::Call { dst: None, callee, .. } if resolved.contains_key(callee) => {
                    blk.ops.remove(i);
                }
                IrOp::If { then_blk, else_blk, .. } => {
                    patch_block(then_blk, resolved);
                    patch_block(else_blk, resolved);
                    i += 1;
                }
                IrOp::For { body, .. } => {
                    patch_block(body, resolved);
                    i += 1;
                }
                IrOp::While { cond_blk, body, .. } => {
                    patch_block(cond_blk, resolved);
                    patch_block(body, resolved);
                    i += 1;
                }
                _ => {
                    i += 1;
                }
            }
        }
    }

    for f in &mut ir_mod.funcs {
        if !f.name.starts_with("__wrela_ir_q__") {
            patch_block(&mut f.body, &resolved);
        }
    }
    for (&fid, &v) in &resolved {
        let f = &mut ir_mod.funcs[fid.0 as usize];
        let d = f.fresh_val(crate::ir::Ty::I32);
        f.body = IrBlock { ops: vec![IrOp::ConstI32(d, v)], result: Some(d) };
    }
    Ok(resolved.len())
}

/// Stage 2 Comptime Pass: evaluates all `comptime_assert(...)` contracts with full access to
/// compiled IR introspection (`@wcet`, `@op_count`, `@bounds_min`, `@bounds_max`, `@is_reversible`,
/// `@max_erased_bits`, `@state_bytes`, plus layout reflection).
pub fn verify_ir_comptime_asserts(prog: &Program, ir_mod: &IrModule) -> Result<(), String> {
    if prog.comptime_asserts.is_empty() {
        return Ok(());
    }
    let ctx = ComptimeCtx::build(prog)?;
    for ca in &prog.comptime_asserts {
        let val = eval_ir_assert_expr(&ca.cond, &ctx, ir_mod, &ir_mod.layout)?;
        if val == 0 {
            return Err(format!(
                "{}: COMPTIME ASSERT FAILED: {}",
                ca.span.format_prefix(),
                ca.msg
            ));
        }
    }
    Ok(())
}

fn eval_ir_assert_expr(
    e: &Expr,
    ctx: &ComptimeCtx,
    ir_mod: &IrModule,
    layout: &MemoryLayout,
) -> Result<i64, String> {
    match e {
        Expr::Int(v) => Ok(*v),
        Expr::Var(nm) => ctx
            .consts
            .get(nm)
            .map(|(_, v)| *v)
            .ok_or_else(|| format!("comptime_assert: unknown constant '{nm}'")),
        Expr::Neg(x) => Ok(eval_ir_assert_expr(x, ctx, ir_mod, layout)?.wrapping_neg()),
        Expr::Bin(op, a, b) => {
            let va = eval_ir_assert_expr(a, ctx, ir_mod, layout)?;
            let vb = eval_ir_assert_expr(b, ctx, ir_mod, layout)?;
            Ok(match op {
                BinOp::Add => va.wrapping_add(vb),
                BinOp::Sub => va.wrapping_sub(vb),
                BinOp::Mul => va.wrapping_mul(vb),
                BinOp::And => va & vb,
                BinOp::Or => va | vb,
                BinOp::Xor => va ^ vb,
                BinOp::Shl => va.wrapping_shl((vb as u32) & 63),
                BinOp::ShrS => va.wrapping_shr((vb as u32) & 63),
                BinOp::ShrU => ((va as u64).wrapping_shr((vb as u32) & 63)) as i64,
                BinOp::Eq => (va == vb) as i64,
                BinOp::Ne => (va != vb) as i64,
                BinOp::LtS => (va < vb) as i64,
                BinOp::LeS => (va <= vb) as i64,
                BinOp::GtS => (va > vb) as i64,
                BinOp::GeS => (va >= vb) as i64,
                BinOp::LogAnd => ((va != 0) && (vb != 0)) as i64,
                BinOp::LogOr => ((va != 0) || (vb != 0)) as i64,
            })
        }
        Expr::Call(nm, args) => match nm.as_str() {
            "@state_bytes" => {
                if !args.is_empty() {
                    return Err("@state_bytes() takes 0 arguments".into());
                }
                Ok(layout.state.len as i64)
            }
            "@wcet" => {
                if args.len() != 1 {
                    return Err("@wcet expects 1 function name".into());
                }
                let Expr::Var(fnm) = &args[0] else {
                    return Err("@wcet argument must be a function name".into());
                };
                eval_ir_query("wcet", fnm, ir_mod)
            }
            "@op_count" => {
                if args.len() != 1 {
                    return Err("@op_count expects 1 function name".into());
                }
                let Expr::Var(fnm) = &args[0] else {
                    return Err("@op_count argument must be a function name".into());
                };
                eval_ir_query("op_count", fnm, ir_mod)
            }
            "@bounds_min" | "@bounds_max" => {
                if args.len() != 1 {
                    return Err(format!("{nm} expects 1 function name"));
                }
                let Expr::Var(fnm) = &args[0] else {
                    return Err(format!("{nm} argument must be a function name"));
                };
                eval_ir_query(&nm[1..], fnm, ir_mod)
            }
            "@is_reversible" => {
                if args.len() != 1 {
                    return Err("@is_reversible expects 1 function name".into());
                }
                let Expr::Var(fnm) = &args[0] else {
                    return Err("@is_reversible argument must be a function name".into());
                };
                eval_ir_query("is_reversible", fnm, ir_mod)
            }
            "@max_erased_bits" => {
                if args.len() != 1 {
                    return Err("@max_erased_bits expects 1 function name".into());
                }
                let Expr::Var(fnm) = &args[0] else {
                    return Err("@max_erased_bits argument must be a function name".into());
                };
                eval_ir_query("max_erased_bits", fnm, ir_mod)
            }
            "@size_of" => {
                let Expr::Var(tnm) = args.first().ok_or("@size_of expects 1 type name")? else {
                    return Err("@size_of argument must be a type name".into());
                };
                Ok(ctx.types.get(tnm).ok_or_else(|| format!("@size_of: unknown '{tnm}'"))?.size)
            }
            "@len" => {
                let Expr::Var(bnm) = args.first().ok_or("@len expects 1 buffer name")? else {
                    return Err("@len argument must be a buffer name".into());
                };
                Ok(*ctx.buf_lens.get(bnm).ok_or_else(|| format!("@len: unknown '{bnm}'"))?)
            }
            "@field_count" => {
                let Expr::Var(snm) = args.first().ok_or("@field_count expects 1 struct/soa name")? else {
                    return Err("@field_count argument must be a struct/soa name".into());
                };
                Ok(ctx.types.get(snm).ok_or_else(|| format!("@field_count: unknown '{snm}'"))?.fields.len() as i64)
            }
            other => Err(format!("comptime_assert: unsupported call '{other}'")),
        },
        _ => Err(format!("comptime_assert: unsupported expression {:?}", e)),
    }
}
