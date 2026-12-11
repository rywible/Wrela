//! Core AST -> Typed Region-SSA IR Lowering (`wrelac/src/lower_ir.rs`).
//!
//! Lowers desugared `.Wrela` `ast::Program` + `MemoryLayout` into verified `ir::IrModule`,
//! resolving:
//!   - All scalar/SIMD/fixed-point builtins into typed `IrOp` nodes (zero string matching downstream)
//!   - `BufId` attribution on memory loads/stores for segment verification and `mem2reg`
//!   - Structured `For` / `par_for` loops directly into `IrOp::For`
//!   - Short-circuit `&&` / `||` into structured `IrOp::If` regions

use std::collections::HashMap;

use crate::ast::*;
use crate::builtins::{validate_builtin_call, BuiltinRet};
use crate::desugar::MemoryLayout;
use crate::ir::*;

pub fn ty_from_ast(t: &Type) -> Result<Ty, String> {
    match t {
        Type::I32
        | Type::U8
        | Type::U16
        | Type::Fix16
        | Type::Q15
        | Type::Q12
        | Type::Bam16
        | Type::Slice(_)
        | Type::SliceMut(_) => Ok(Ty::I32),
        Type::I64 => Ok(Ty::I64),
        Type::V128 => Ok(Ty::V128),
        Type::Void => Ok(Ty::Void),
        Type::Struct(s) => Err(format!("struct '{s}' was not scalarized before IR lowering")),
        Type::Ref(_) | Type::RefMut(_) => Err("reference '&T'/'&mut T' was not lowered before IR".into()),
    }
}

pub fn lower_core_to_ir(prog: &Program, layout: &MemoryLayout) -> Result<IrModule, String> {
    let mut fn_ids: HashMap<String, (FnId, Vec<Ty>, Ty)> = HashMap::new();
    for (i, f) in prog.fns.iter().enumerate() {
        let params: Result<Vec<Ty>, String> = f.params.iter().map(|(_, t)| ty_from_ast(t)).collect();
        let ret = ty_from_ast(&f.ret)?;
        fn_ids.insert(f.name.clone(), (FnId(i as u32), params?, ret));
    }

    let buffers: Vec<IrBufMeta> = layout
        .buffers
        .iter()
        .map(|b| IrBufMeta {
            name: b.name.clone(),
            segment: b.segment,
            base: b.base,
            total_bytes: b.total_bytes,
            elem_size: b.elem_size,
            dims: b.dims.clone(),
            strides: b.strides.clone(),
        })
        .collect();

    let mut funcs = Vec::with_capacity(prog.fns.len());
    for f in &prog.fns {
        let (_, ref p_tys, ret_ty) = fn_ids[&f.name];
        let mut ir_fn = IrFunc::new(
            f.name.clone(),
            f.exported,
            f.inline_hint,
            f.kind,
            p_tys.clone(),
            ret_ty,
        );
        ir_fn.caps = f.caps.clone();
        let mut root_scope = HashMap::new();
        for (pi, (pname, _)) in f.params.iter().enumerate() {
            root_scope.insert(pname.clone(), (SlotId(pi as u32), p_tys[pi]));
        }
        let mut ctx = LowerFnCtx {
            f: &mut ir_fn,
            fn_ids: &fn_ids,
            buffers: &buffers,
            scopes: vec![root_scope],
        };
        let body = ctx.lower_block(&f.body, ret_ty)?;
        ir_fn.body = body;
        funcs.push(ir_fn);
    }

    Ok(IrModule {
        memory_pages: prog.memory_pages,
        layout: layout.clone(),
        buffers,
        funcs,
    })
}

struct LowerFnCtx<'a> {
    f: &'a mut IrFunc,
    fn_ids: &'a HashMap<String, (FnId, Vec<Ty>, Ty)>,
    buffers: &'a [IrBufMeta],
    scopes: Vec<HashMap<String, (SlotId, Ty)>>,
}

impl<'a> LowerFnCtx<'a> {
    fn lookup(&self, name: &str) -> Option<(SlotId, Ty)> {
        for sc in self.scopes.iter().rev() {
            if let Some(&v) = sc.get(name) {
                return Some(v);
            }
        }
        None
    }

    /// Best-effort static `BufId` attribution from a core address expression (`base + ...`).
    /// Never attributes a non-constant base (`ptr + 4`) to `BufId(0)` via the RHS offset!
    fn resolve_buf_id(&self, addr: &Expr) -> Option<BufId> {
        match addr {
            Expr::Int(v) if *v >= 0 && *v <= u32::MAX as i64 => {
                let a = *v as u32;
                self.buffers
                    .iter()
                    .position(|b| a >= b.base && a < b.base.saturating_add(b.total_bytes))
                    .map(|i| BufId(i as u32))
            }
            Expr::Bin(BinOp::Add, a, _) => self.resolve_buf_id(a),
            _ => None,
        }
    }

    fn infer_ty(&self, e: &Expr, hint: Option<Ty>) -> Result<Ty, String> {
        let empty = HashMap::new();
        self.infer_ty_overlay(e, hint, &empty)
    }

    fn infer_ty_overlay(&self, e: &Expr, hint: Option<Ty>, ov: &HashMap<String, Ty>) -> Result<Ty, String> {
        match e {
            Expr::Int(v) => {
                if hint == Some(Ty::I64) || *v > i32::MAX as i64 || *v < i32::MIN as i64 {
                    Ok(Ty::I64)
                } else {
                    Ok(Ty::I32)
                }
            }
            Expr::Var(nm) => {
                if let Some(&t) = ov.get(nm) {
                    return Ok(t);
                }
                self.lookup(nm)
                    .map(|(_, t)| t)
                    .ok_or_else(|| format!("unbound variable '{nm}'"))
            }
            Expr::Neg(x) => self.infer_ty_overlay(x, hint, ov),
            Expr::Bin(op, a, b) => match op {
                BinOp::Eq | BinOp::Ne | BinOp::LtS | BinOp::LeS | BinOp::GtS | BinOp::GeS
                | BinOp::LogAnd | BinOp::LogOr => Ok(Ty::I32),
                BinOp::Shl | BinOp::ShrS | BinOp::ShrU => {
                    let ta = self.infer_ty_overlay(a, hint, ov)?;
                    let _tb = self.infer_ty_overlay(b, Some(ta), ov)?;
                    Ok(ta)
                }
                _ => {
                    let ta = self.infer_ty_overlay(a, hint, ov)?;
                    let tb = self.infer_ty_overlay(b, Some(ta), ov)?;
                    Ok(if ta == Ty::I64 || tb == Ty::I64 { Ty::I64 } else { Ty::I32 })
                }
            },
            Expr::IfExpr { then_blk, else_blk, .. } => {
                let infer_blk = |blk: &Block| -> Result<Ty, String> {
                    if let Some(t) = &blk.tail {
                        let mut inner = ov.clone();
                        for st in &blk.stmts {
                            if let Stmt::Let { name, ty, expr } = st {
                                let lt = match ty {
                                    Some(ta) => ty_from_ast(ta)?,
                                    None => self.infer_ty_overlay(expr, None, &inner)?,
                                };
                                inner.insert(name.clone(), lt);
                            }
                        }
                        self.infer_ty_overlay(t, hint, &inner)
                    } else {
                        Ok(Ty::Void)
                    }
                };
                let tt = infer_blk(then_blk)?;
                let et = infer_blk(else_blk)?;
                Ok(if tt == Ty::I64 || et == Ty::I64 {
                    Ty::I64
                } else if tt != Ty::Void {
                    tt
                } else {
                    et
                })
            }
            Expr::Call(nm, args) => {
                validate_builtin_call(nm, args)?;
                if let Some(spec) = crate::builtins::lookup_builtin(nm) {
                    return match spec.ret {
                        BuiltinRet::I32 => Ok(Ty::I32),
                        BuiltinRet::I64 => Ok(Ty::I64),
                        BuiltinRet::V128 => Ok(Ty::V128),
                        BuiltinRet::Void => Ok(Ty::Void),
                        BuiltinRet::SameAsArg0 => self.infer_ty_overlay(&args[0], hint, ov),
                        BuiltinRet::Wide01 => {
                            let ta = self.infer_ty_overlay(&args[0], hint, ov)?;
                            let tb = self.infer_ty_overlay(&args[1], Some(ta), ov)?;
                            Ok(if ta == Ty::I64 || tb == Ty::I64 { Ty::I64 } else { Ty::I32 })
                        }
                        BuiltinRet::Wide12 => {
                            let ta = self.infer_ty_overlay(&args[1], hint, ov)?;
                            let tb = self.infer_ty_overlay(&args[2], Some(ta), ov)?;
                            Ok(if ta == Ty::I64 || tb == Ty::I64 { Ty::I64 } else { Ty::I32 })
                        }
                    };
                }
                self.fn_ids
                    .get(nm)
                    .map(|(_, _, r)| *r)
                    .ok_or_else(|| format!("unknown function '{nm}'"))
            }
            _ => Err("surface expression not lowered before IR".into()),
        }
    }

    fn lower_block(&mut self, blk: &Block, want: Ty) -> Result<IrBlock, String> {
        self.scopes.push(HashMap::new());
        let mut ops = Vec::new();
        for st in &blk.stmts {
            self.lower_stmt(st, &mut ops)?;
        }
        let result = if let Some(tail) = &blk.tail {
            if want == Ty::Void {
                let ty = self.infer_ty(tail, None)?;
                let _ = self.lower_expr(tail, ty, &mut ops)?;
                None
            } else {
                self.lower_expr(tail, want, &mut ops)?
            }
        } else {
            None
        };
        self.scopes.pop();
        Ok(IrBlock { ops, result })
    }

    fn lower_stmt(&mut self, st: &Stmt, ops: &mut Vec<IrOp>) -> Result<(), String> {
        match st {
            Stmt::Let { name, ty, expr } => {
                let want = match ty {
                    Some(t) => ty_from_ast(t)?,
                    None => self.infer_ty(expr, None)?,
                };
                let val = self
                    .lower_expr(expr, want, ops)?
                    .ok_or_else(|| format!("let '{name}' initializer produced void"))?;
                let slot = self.f.fresh_slot(want);
                ops.push(IrOp::SlotSet(slot, val));
                self.scopes.last_mut().unwrap().insert(name.clone(), (slot, want));
            }
            Stmt::Assign { name, expr } => {
                let (slot, ty) = self
                    .lookup(name)
                    .ok_or_else(|| format!("assignment to unbound variable '{name}'"))?;
                let val = self
                    .lower_expr(expr, ty, ops)?
                    .ok_or_else(|| format!("assignment to '{name}' produced void"))?;
                ops.push(IrOp::SlotSet(slot, val));
            }
            Stmt::If { cond, then_blk, else_blk } => {
                let cv = self.lower_expr(cond, Ty::I32, ops)?.unwrap();
                let tb = self.lower_block(then_blk, Ty::Void)?;
                let eb = match else_blk {
                    Some(b) => self.lower_block(b, Ty::Void)?,
                    None => IrBlock::default(),
                };
                ops.push(IrOp::If { dst: None, cond: cv, then_blk: tb, else_blk: eb });
            }
            Stmt::While { cond, body, unroll } => {
                let mut cond_ops = Vec::new();
                let cv = self.lower_expr(cond, Ty::I32, &mut cond_ops)?.unwrap();
                let nb = self.lower_block(body, Ty::Void)?;
                ops.push(IrOp::While {
                    cond_blk: IrBlock { ops: cond_ops, result: None },
                    cond_val: cv,
                    body: nb,
                    unroll: *unroll,
                });
            }
            Stmt::For { var, start, end, body, parallel, unroll } => {
                let sv = self.lower_expr(start, Ty::I32, ops)?.unwrap();
                let ev = self.lower_expr(end, Ty::I32, ops)?.unwrap();
                let iv = self.f.fresh_slot(Ty::I32);
                self.scopes.push(HashMap::new());
                self.scopes.last_mut().unwrap().insert(var.clone(), (iv, Ty::I32));
                let nb = self.lower_block(body, Ty::Void)?;
                self.scopes.pop();
                ops.push(IrOp::For {
                    iv,
                    start: sv,
                    end: ev,
                    step: 1,
                    parallel: *parallel,
                    unroll: *unroll,
                    body: nb,
                });
            }
            Stmt::ComptimeFor { .. } => {
                return Err("comptime_for was not expanded before IR lowering".into());
            }
            Stmt::Break => ops.push(IrOp::Break),
            Stmt::Return(opt) => {
                let rv = match opt {
                    Some(e) => self.lower_expr(e, self.f.ret, ops)?,
                    None => None,
                };
                ops.push(IrOp::Return(rv));
            }
            Stmt::ExprStmt(e) => {
                let ty = self.infer_ty(e, None)?;
                let _ = self.lower_expr(e, ty, ops)?;
            }
            Stmt::AssignPlace { .. } | Stmt::RevOp { .. } | Stmt::Swap { .. } => {
                return Err("surface statement not lowered before IR".into());
            }
        }
        Ok(())
    }

    fn coerce_i32_to_want(&mut self, d: ValId, want: Ty, ops: &mut Vec<IrOp>) -> ValId {
        if want == Ty::I64 && self.f.vals[d.0 as usize] == Ty::I32 {
            let w = self.f.fresh_val(Ty::I64);
            ops.push(IrOp::Unary(w, UnOp::I64ExtendI32S, d));
            w
        } else {
            d
        }
    }

    /// Lowers `expr` to `target` without prematurely widening a 32-bit subexpression into 64-bit arithmetic!
    fn lower_as_ty(&mut self, expr: &Expr, target: Ty, ops: &mut Vec<IrOp>) -> Result<ValId, String> {
        if target == Ty::I64 && !matches!(expr, Expr::Int(_)) {
            let inf = self.infer_ty(expr, None)?;
            if inf == Ty::I32 {
                let raw = self.lower_expr(expr, Ty::I32, ops)?.unwrap();
                return Ok(self.coerce_i32_to_want(raw, Ty::I64, ops));
            }
        }
        let v = self.lower_expr(expr, target, ops)?.unwrap();
        Ok(self.coerce_i32_to_want(v, target, ops))
    }

    fn lower_expr(&mut self, e: &Expr, want: Ty, ops: &mut Vec<IrOp>) -> Result<Option<ValId>, String> {
        match e {
            Expr::Int(v) => {
                if want == Ty::I64 {
                    let d = self.f.fresh_val(Ty::I64);
                    ops.push(IrOp::ConstI64(d, *v));
                    Ok(Some(d))
                } else {
                    let d = self.f.fresh_val(Ty::I32);
                    ops.push(IrOp::ConstI32(d, *v as i32));
                    Ok(Some(d))
                }
            }
            Expr::Var(nm) => {
                let (slot, ty) = self
                    .lookup(nm)
                    .ok_or_else(|| format!("unbound variable '{nm}'"))?;
                let d = self.f.fresh_val(ty);
                ops.push(IrOp::SlotGet(d, slot));
                if ty == Ty::I32 && want == Ty::I64 {
                    let w = self.f.fresh_val(Ty::I64);
                    ops.push(IrOp::Unary(w, UnOp::I64ExtendI32S, d));
                    Ok(Some(w))
                } else {
                    Ok(Some(d))
                }
            }
            Expr::Neg(x) => {
                let vx = self.lower_expr(x, want, ops)?.unwrap();
                let d = self.f.fresh_val(want);
                ops.push(IrOp::Unary(d, UnOp::Neg, vx));
                Ok(Some(d))
            }
            Expr::Bin(BinOp::LogAnd, a, b) => {
                let va = self.lower_expr(a, Ty::I32, ops)?.unwrap();
                let mut t_ops = Vec::new();
                let vb = self.lower_expr(b, Ty::I32, &mut t_ops)?.unwrap();
                let z0 = self.f.fresh_val(Ty::I32);
                let tb_ne = self.f.fresh_val(Ty::I32);
                t_ops.push(IrOp::ConstI32(z0, 0));
                t_ops.push(IrOp::Binary(tb_ne, IrBinOp::Ne, vb, z0));
                let ez = self.f.fresh_val(Ty::I32);
                let d = self.f.fresh_val(Ty::I32);
                ops.push(IrOp::If {
                    dst: Some(d),
                    cond: va,
                    then_blk: IrBlock { ops: t_ops, result: Some(tb_ne) },
                    else_blk: IrBlock { ops: vec![IrOp::ConstI32(ez, 0)], result: Some(ez) },
                });
                Ok(Some(self.coerce_i32_to_want(d, want, ops)))
            }
            Expr::Bin(BinOp::LogOr, a, b) => {
                let va = self.lower_expr(a, Ty::I32, ops)?.unwrap();
                let t1 = self.f.fresh_val(Ty::I32);
                let mut e_ops = Vec::new();
                let vb = self.lower_expr(b, Ty::I32, &mut e_ops)?.unwrap();
                let z0 = self.f.fresh_val(Ty::I32);
                let eb_ne = self.f.fresh_val(Ty::I32);
                e_ops.push(IrOp::ConstI32(z0, 0));
                e_ops.push(IrOp::Binary(eb_ne, IrBinOp::Ne, vb, z0));
                let d = self.f.fresh_val(Ty::I32);
                ops.push(IrOp::If {
                    dst: Some(d),
                    cond: va,
                    then_blk: IrBlock { ops: vec![IrOp::ConstI32(t1, 1)], result: Some(t1) },
                    else_blk: IrBlock { ops: e_ops, result: Some(eb_ne) },
                });
                Ok(Some(self.coerce_i32_to_want(d, want, ops)))
            }
            Expr::Bin(op, a, b) => {
                let is_cmp = matches!(
                    op,
                    BinOp::Eq | BinOp::Ne | BinOp::LtS | BinOp::LeS | BinOp::GtS | BinOp::GeS
                );
                let op_ty = if is_cmp {
                    let ta = self.infer_ty(a, None)?;
                    let tb = self.infer_ty(b, Some(ta))?;
                    if ta == Ty::I64 || tb == Ty::I64 { Ty::I64 } else { Ty::I32 }
                } else {
                    want
                };
                let va = self.lower_expr(a, op_ty, ops)?.unwrap();
                let is_shift = matches!(op, BinOp::Shl | BinOp::ShrS | BinOp::ShrU);
                let vb = if is_shift && op_ty == Ty::I64 {
                    let tb = self.infer_ty(b, None)?;
                    if tb != Ty::I64 && !matches!(b.as_ref(), Expr::Int(_)) {
                        let raw_b = self.lower_expr(b, Ty::I32, ops)?.unwrap();
                        let ext = self.f.fresh_val(Ty::I64);
                        ops.push(IrOp::Unary(ext, UnOp::I64ExtendI32S, raw_b));
                        ext
                    } else {
                        let raw_b = self.lower_expr(b, Ty::I64, ops)?.unwrap();
                        if self.f.vals[raw_b.0 as usize] == Ty::I32 {
                            let ext = self.f.fresh_val(Ty::I64);
                            ops.push(IrOp::Unary(ext, UnOp::I64ExtendI32S, raw_b));
                            ext
                        } else {
                            raw_b
                        }
                    }
                } else {
                    self.lower_expr(b, op_ty, ops)?.unwrap()
                };
                let ibop = match op {
                    BinOp::Add => IrBinOp::Add,
                    BinOp::Sub => IrBinOp::Sub,
                    BinOp::Mul => IrBinOp::Mul,
                    BinOp::And => IrBinOp::And,
                    BinOp::Or => IrBinOp::Or,
                    BinOp::Xor => IrBinOp::Xor,
                    BinOp::Shl => IrBinOp::Shl,
                    BinOp::ShrS => IrBinOp::ShrS,
                    BinOp::ShrU => IrBinOp::ShrU,
                    BinOp::Eq => IrBinOp::Eq,
                    BinOp::Ne => IrBinOp::Ne,
                    BinOp::LtS => IrBinOp::LtS,
                    BinOp::LeS => IrBinOp::LeS,
                    BinOp::GtS => IrBinOp::GtS,
                    BinOp::GeS => IrBinOp::GeS,
                    BinOp::LogAnd | BinOp::LogOr => unreachable!(),
                };
                let res_ty = if is_cmp { Ty::I32 } else { op_ty };
                let d = self.f.fresh_val(res_ty);
                ops.push(IrOp::Binary(d, ibop, va, vb));
                Ok(Some(if is_cmp { self.coerce_i32_to_want(d, want, ops) } else { d }))
            }
            Expr::IfExpr { cond, then_blk, else_blk } => {
                let cv = self.lower_expr(cond, Ty::I32, ops)?.unwrap();
                let tb = self.lower_block(then_blk, want)?;
                let eb = self.lower_block(else_blk, want)?;
                let dst = if want == Ty::Void { None } else { Some(self.f.fresh_val(want)) };
                ops.push(IrOp::If { dst, cond: cv, then_blk: tb, else_blk: eb });
                Ok(dst)
            }
            Expr::Call(nm, args) => self.lower_call(nm, args, want, ops),
            _ => Err("surface expression not lowered before IR".into()),
        }
    }

    fn lower_call(&mut self, nm: &str, args: &[Expr], want: Ty, ops: &mut Vec<IrOp>) -> Result<Option<ValId>, String> {
        validate_builtin_call(nm, args)?;
        match nm {
            "trap" => {
                ops.push(IrOp::Trap);
                return Ok(None);
            }
            "i64" | "u64" => {
                if let Expr::Int(c) = args[0] {
                    let d = self.f.fresh_val(Ty::I64);
                    let val = if nm == "u64" && c < 0 { (c as i32 as u32) as i64 } else { c };
                    ops.push(IrOp::ConstI64(d, val));
                    return Ok(Some(d));
                }
                if nm == "i64" {
                    if let Expr::Neg(inner) = &args[0] {
                        if let Expr::Int(c) = **inner {
                            let d = self.f.fresh_val(Ty::I64);
                            ops.push(IrOp::ConstI64(d, c.wrapping_neg()));
                            return Ok(Some(d));
                        }
                    }
                }
                let aty = self.infer_ty(&args[0], Some(Ty::I32))?;
                if aty == Ty::I64 {
                    return self.lower_expr(&args[0], Ty::I64, ops);
                }
                let v = self.lower_expr(&args[0], Ty::I32, ops)?.unwrap();
                let d = self.f.fresh_val(Ty::I64);
                ops.push(IrOp::Unary(d, if nm == "i64" { UnOp::I64ExtendI32S } else { UnOp::I64ExtendI32U }, v));
                return Ok(Some(d));
            }
            "i32" => {
                let aty = self.infer_ty(&args[0], Some(Ty::I32))?;
                let d_i32 = match aty {
                    Ty::I32 => self
                        .lower_expr(&args[0], Ty::I32, ops)?
                        .ok_or_else(|| "i32(...) argument cannot be void".to_string())?,
                    Ty::I64 => {
                        let v = self
                            .lower_expr(&args[0], Ty::I64, ops)?
                            .ok_or_else(|| "i32(...) argument cannot be void".to_string())?;
                        let d = self.f.fresh_val(Ty::I32);
                        ops.push(IrOp::Unary(d, UnOp::I32WrapI64, v));
                        d
                    }
                    other => {
                        return Err(format!("i32(...) expects scalar i32 or i64 argument, got {other:?}"));
                    }
                };
                if want == Ty::I64 {
                    let ext = self.f.fresh_val(Ty::I64);
                    ops.push(IrOp::Unary(ext, UnOp::I64ExtendI32S, d_i32));
                    return Ok(Some(ext));
                }
                return Ok(Some(d_i32));
            }
            "clz" | "ctz" | "popcnt" | "abs" => {
                let inf0 = self.infer_ty(&args[0], None)?;
                let ty = if inf0 == Ty::I64 || (matches!(args[0], Expr::Int(_)) && want == Ty::I64) {
                    Ty::I64
                } else {
                    Ty::I32
                };
                let v = self.lower_expr(&args[0], ty, ops)?.unwrap();
                let d = self.f.fresh_val(ty);
                let u = match nm {
                    "clz" => UnOp::Clz,
                    "ctz" => UnOp::Ctz,
                    "popcnt" => UnOp::Popcnt,
                    "abs" => UnOp::Abs,
                    _ => unreachable!(),
                };
                ops.push(IrOp::Unary(d, u, v));
                return Ok(Some(self.coerce_i32_to_want(d, want, ops)));
            }
            "rotl" | "rotr" => {
                let inf0 = self.infer_ty(&args[0], None)?;
                let ty = if inf0 == Ty::I64 || (matches!(args[0], Expr::Int(_)) && want == Ty::I64) {
                    Ty::I64
                } else {
                    Ty::I32
                };
                let a = self.lower_expr(&args[0], ty, ops)?.unwrap();
                let b = self.lower_as_ty(&args[1], ty, ops)?;
                let d = self.f.fresh_val(ty);
                ops.push(IrOp::Binary(d, if nm == "rotl" { IrBinOp::Rotl } else { IrBinOp::Rotr }, a, b));
                return Ok(Some(self.coerce_i32_to_want(d, want, ops)));
            }
            "min" | "max" => {
                let ta = self.infer_ty(&args[0], None)?;
                let tb = self.infer_ty(&args[1], None)?;
                let ty = if ta == Ty::I64 || tb == Ty::I64 || want == Ty::I64 { Ty::I64 } else { Ty::I32 };
                let a = self.lower_as_ty(&args[0], ty, ops)?;
                let b = self.lower_as_ty(&args[1], ty, ops)?;
                let d = self.f.fresh_val(ty);
                ops.push(IrOp::Binary(d, if nm == "min" { IrBinOp::MinS } else { IrBinOp::MaxS }, a, b));
                return Ok(Some(d));
            }
            "sat_add" | "sat_sub" => {
                let a = self.lower_expr(&args[0], Ty::I32, ops)?.unwrap();
                let b = self.lower_expr(&args[1], Ty::I32, ops)?.unwrap();
                let d = self.f.fresh_val(Ty::I32);
                ops.push(IrOp::Binary(d, if nm == "sat_add" { IrBinOp::SatAdd } else { IrBinOp::SatSub }, a, b));
                return Ok(Some(self.coerce_i32_to_want(d, want, ops)));
            }
            "clamp" => {
                let x = self.lower_expr(&args[0], Ty::I32, ops)?.unwrap();
                let lo = self.lower_expr(&args[1], Ty::I32, ops)?.unwrap();
                let hi = self.lower_expr(&args[2], Ty::I32, ops)?.unwrap();
                let d = self.f.fresh_val(Ty::I32);
                ops.push(IrOp::Clamp { dst: d, x, lo, hi });
                return Ok(Some(self.coerce_i32_to_want(d, want, ops)));
            }
            "qmul" => {
                let Expr::Int(sh) = args[2] else { return Err("qmul shift must be constant".into()); };
                if !(0..=31).contains(&sh) {
                    return Err(format!("qmul shift {sh} out of bounds (must be in 0..=31)"));
                }
                let a = self.lower_expr(&args[0], Ty::I32, ops)?.ok_or("qmul arg 0 is void")?;
                let b = self.lower_expr(&args[1], Ty::I32, ops)?.ok_or("qmul arg 1 is void")?;
                let d = self.f.fresh_val(Ty::I32);
                ops.push(IrOp::QMul { dst: d, a, b, frac_bits: sh as u8 });
                return Ok(Some(self.coerce_i32_to_want(d, want, ops)));
            }
            "select" => {
                let ta = self.infer_ty(&args[1], None)?;
                let tb = self.infer_ty(&args[2], None)?;
                let ty = if ta == Ty::I64 || tb == Ty::I64 || want == Ty::I64 { Ty::I64 } else { Ty::I32 };
                let c = self.lower_expr(&args[0], Ty::I32, ops)?.unwrap();
                let t = self.lower_as_ty(&args[1], ty, ops)?;
                let f = self.lower_as_ty(&args[2], ty, ops)?;
                let d = self.f.fresh_val(ty);
                ops.push(IrOp::Select { dst: d, cond: c, t_val: t, f_val: f });
                return Ok(Some(d));
            }
            "v128_select" => {
                let c = self.lower_expr(&args[0], Ty::V128, ops)?.unwrap();
                let t = self.lower_expr(&args[1], Ty::V128, ops)?.unwrap();
                let f = self.lower_expr(&args[2], Ty::V128, ops)?.unwrap();
                let d = self.f.fresh_val(Ty::V128);
                ops.push(IrOp::Select { dst: d, cond: c, t_val: t, f_val: f });
                return Ok(Some(d));
            }
            "fwht8_i16x8" | "fwht8_i16x8_checked" => {
                let src = self.lower_expr(&args[0], Ty::V128, ops)?.unwrap();
                let d = self.f.fresh_val(Ty::V128);
                let checked = nm == "fwht8_i16x8_checked";
                ops.push(IrOp::Fwht8 { dst: d, src, checked });
                return Ok(Some(d));
            }
            "lt_u" | "le_u" | "gt_u" | "ge_u" => {
                let ta = self.infer_ty(&args[0], None)?;
                let tb = self.infer_ty(&args[1], None)?;
                let ty = if ta == Ty::I64 || tb == Ty::I64 { Ty::I64 } else { Ty::I32 };
                let a = self.lower_as_ty(&args[0], ty, ops)?;
                let b = self.lower_as_ty(&args[1], ty, ops)?;
                let d = self.f.fresh_val(Ty::I32);
                let bop = match nm {
                    "lt_u" => IrBinOp::LtU,
                    "le_u" => IrBinOp::LeU,
                    "gt_u" => IrBinOp::GtU,
                    "ge_u" => IrBinOp::GeU,
                    _ => unreachable!(),
                };
                ops.push(IrOp::Binary(d, bop, a, b));
                return Ok(Some(self.coerce_i32_to_want(d, want, ops)));
            }
            "load8u" | "load16u" | "load32" | "load64" | "v128_load" | "v128_load32_splat" | "v128_load64_splat" => {
                let kind = match nm {
                    "load8u" => MemKind::U8,
                    "load16u" => MemKind::U16,
                    "load32" => MemKind::I32,
                    "load64" => MemKind::I64,
                    "v128_load" => MemKind::V128,
                    "v128_load32_splat" => MemKind::V128Load32Splat,
                    "v128_load64_splat" => MemKind::V128Load64Splat,
                    _ => unreachable!(),
                };
                let buf = self.resolve_buf_id(&args[0]);
                let addr = self.lower_expr(&args[0], Ty::I32, ops)?.unwrap();
                let d = self.f.fresh_val(kind.val_ty());
                ops.push(IrOp::Load { dst: d, buf, kind, addr, offset: 0 });
                return Ok(Some(self.coerce_i32_to_want(d, want, ops)));
            }
            "store8" | "store16" | "store32" | "store64" | "v128_store" => {
                let kind = match nm {
                    "store8" => MemKind::U8,
                    "store16" => MemKind::U16,
                    "store32" => MemKind::I32,
                    "store64" => MemKind::I64,
                    "v128_store" => MemKind::V128,
                    _ => unreachable!(),
                };
                let buf = self.resolve_buf_id(&args[0]);
                let addr = self.lower_expr(&args[0], Ty::I32, ops)?.unwrap();
                let val = self.lower_as_ty(&args[1], kind.val_ty(), ops)?;
                ops.push(IrOp::Store { buf, kind, addr, offset: 0, val });
                return Ok(None);
            }
            "v128_const" | "lut16" => {
                let mut bytes = [0u8; 16];
                for (i, a) in args.iter().enumerate() {
                    match a {
                        Expr::Int(v) => bytes[i] = (*v as i8) as u8,
                        Expr::Neg(inner) => match inner.as_ref() {
                            Expr::Int(v) => bytes[i] = ((-*v) as i8) as u8,
                            _ => return Err(format!("{nm} lane {i} must be constant")),
                        },
                        _ => return Err(format!("{nm} lane {i} must be constant")),
                    }
                }
                let d = self.f.fresh_val(Ty::V128);
                ops.push(IrOp::ConstV128(d, i128::from_le_bytes(bytes)));
                return Ok(Some(d));
            }
            "i8x16_shuffle" => {
                let a = self.lower_expr(&args[0], Ty::V128, ops)?.unwrap();
                let b = self.lower_expr(&args[1], Ty::V128, ops)?.unwrap();
                let mut lanes = [0u8; 16];
                for (i, l) in args[2..].iter().enumerate() {
                    let Expr::Int(v) = l else { return Err("i8x16_shuffle lane must be constant".into()); };
                    lanes[i] = *v as u8;
                }
                let d = self.f.fresh_val(Ty::V128);
                ops.push(IrOp::SimdShuffle { dst: d, a, b, lanes });
                return Ok(Some(d));
            }
            "i32x4_make" => {
                let a0 = self.lower_expr(&args[0], Ty::I32, ops)?.unwrap();
                let v0 = self.f.fresh_val(Ty::V128);
                ops.push(IrOp::Unary(v0, UnOp::I32x4Splat, a0));
                let mut cur = v0;
                for lane in 1u8..4 {
                    let ai = self.lower_expr(&args[lane as usize], Ty::I32, ops)?.unwrap();
                    let next = self.f.fresh_val(Ty::V128);
                    ops.push(IrOp::SimdLane { dst: next, op: LaneOp::I32x4Replace, vec: cur, lane, val: Some(ai) });
                    cur = next;
                }
                return Ok(Some(cur));
            }
            "i64x2_make" => {
                let a0 = self.lower_as_ty(&args[0], Ty::I64, ops)?;
                let v0 = self.f.fresh_val(Ty::V128);
                ops.push(IrOp::Unary(v0, UnOp::I64x2Splat, a0));
                let a1 = self.lower_as_ty(&args[1], Ty::I64, ops)?;
                let d = self.f.fresh_val(Ty::V128);
                ops.push(IrOp::SimdLane { dst: d, op: LaneOp::I64x2Replace, vec: v0, lane: 1, val: Some(a1) });
                return Ok(Some(d));
            }
            _ => {}
        }

        // Unary SIMD builtins
        if let Some((uop, arg_ty, ret_ty)) = match nm {
            "v128_not" => Some((UnOp::V128Not, Ty::V128, Ty::V128)),
            "v128_any_true" => Some((UnOp::V128AnyTrue, Ty::V128, Ty::I32)),
            "i8x16_splat" => Some((UnOp::I8x16Splat, Ty::I32, Ty::V128)),
            "i8x16_bitmask" => Some((UnOp::I8x16Bitmask, Ty::V128, Ty::I32)),
            "i16x8_splat" => Some((UnOp::I16x8Splat, Ty::I32, Ty::V128)),
            "i16x8_extend_lo_i8x16_s" => Some((UnOp::I16x8ExtendLoI8x16S, Ty::V128, Ty::V128)),
            "i16x8_extend_hi_i8x16_s" => Some((UnOp::I16x8ExtendHiI8x16S, Ty::V128, Ty::V128)),
            "i16x8_extend_lo_i8x16_u" => Some((UnOp::I16x8ExtendLoI8x16U, Ty::V128, Ty::V128)),
            "i16x8_extend_hi_i8x16_u" => Some((UnOp::I16x8ExtendHiI8x16U, Ty::V128, Ty::V128)),
            "i16x8_extadd_pairwise_i8x16_s" => Some((UnOp::I16x8ExtAddPairwiseI8x16S, Ty::V128, Ty::V128)),
            "i32x4_splat" => Some((UnOp::I32x4Splat, Ty::I32, Ty::V128)),
            "i32x4_abs" => Some((UnOp::I32x4Abs, Ty::V128, Ty::V128)),
            "i32x4_neg" => Some((UnOp::I32x4Neg, Ty::V128, Ty::V128)),
            "i32x4_bitmask" => Some((UnOp::I32x4Bitmask, Ty::V128, Ty::I32)),
            "u32x4_ext_lo_u16" => Some((UnOp::I32x4ExtendLoU16, Ty::V128, Ty::V128)),
            "u32x4_ext_hi_u16" => Some((UnOp::I32x4ExtendHiU16, Ty::V128, Ty::V128)),
            "i32x4_extadd_pairwise_i16x8_s" => Some((UnOp::I32x4ExtAddPairwiseI16x8S, Ty::V128, Ty::V128)),
            "i64x2_splat" => Some((UnOp::I64x2Splat, Ty::I64, Ty::V128)),
            _ => None,
        } {
            let v = self.lower_as_ty(&args[0], arg_ty, ops)?;
            let d = self.f.fresh_val(ret_ty);
            ops.push(IrOp::Unary(d, uop, v));
            return Ok(Some(self.coerce_i32_to_want(d, want, ops)));
        }

        // Lane extract/replace SIMD builtins
        if let Some((lop, ret_ty, val_ty, max_lane)) = match nm {
            "i8x16_extract_s" => Some((LaneOp::I8x16ExtractS, Ty::I32, None, 16i64)),
            "i8x16_extract_u" => Some((LaneOp::I8x16ExtractU, Ty::I32, None, 16)),
            "i8x16_replace" => Some((LaneOp::I8x16Replace, Ty::V128, Some(Ty::I32), 16)),
            "i16x8_extract_s" => Some((LaneOp::I16x8ExtractS, Ty::I32, None, 8)),
            "i16x8_extract_u" => Some((LaneOp::I16x8ExtractU, Ty::I32, None, 8)),
            "i16x8_replace" => Some((LaneOp::I16x8Replace, Ty::V128, Some(Ty::I32), 8)),
            "i32x4_extract" => Some((LaneOp::I32x4Extract, Ty::I32, None, 4)),
            "i32x4_replace" => Some((LaneOp::I32x4Replace, Ty::V128, Some(Ty::I32), 4)),
            "i64x2_extract" => Some((LaneOp::I64x2Extract, Ty::I64, None, 2)),
            _ => None,
        } {
            let Expr::Int(lane) = args[1] else { return Err(format!("{nm} lane must be constant")); };
            if lane < 0 || lane >= max_lane {
                return Err(format!("{nm} lane {lane} out of bounds (must be in 0..{max_lane})"));
            }
            let vec = self.lower_expr(&args[0], Ty::V128, ops)?.ok_or_else(|| format!("{nm} vec arg is void"))?;
            let val = match val_ty {
                Some(vt) => Some(self.lower_expr(&args[2], vt, ops)?.ok_or_else(|| format!("{nm} val arg is void"))?),
                None => None,
            };
            let d = self.f.fresh_val(ret_ty);
            ops.push(IrOp::SimdLane { dst: d, op: lop, vec, lane: lane as u8, val });
            return Ok(Some(self.coerce_i32_to_want(d, want, ops)));
        }

        // Binary SIMD builtins
        if let Some((bop, rhs_ty)) = match nm {
            "v128_and" => Some((IrBinOp::V128And, Ty::V128)),
            "v128_andnot" => Some((IrBinOp::V128AndNot, Ty::V128)),
            "v128_or" => Some((IrBinOp::V128Or, Ty::V128)),
            "v128_xor" => Some((IrBinOp::V128Xor, Ty::V128)),
            "i8x16_swizzle" => Some((IrBinOp::I8x16Swizzle, Ty::V128)),
            "i8x16_add" => Some((IrBinOp::I8x16Add, Ty::V128)),
            "i8x16_sub" => Some((IrBinOp::I8x16Sub, Ty::V128)),
            "i8x16_avgr_u" => Some((IrBinOp::I8x16AvgrU, Ty::V128)),
            "i8x16_min_s" => Some((IrBinOp::I8x16MinS, Ty::V128)),
            "i8x16_max_s" => Some((IrBinOp::I8x16MaxS, Ty::V128)),
            "i8x16_shr_u" => Some((IrBinOp::I8x16ShrU, Ty::I32)),
            "i8x16_narrow_i16x8_u" => Some((IrBinOp::I8x16NarrowI16x8U, Ty::V128)),
            "i16x8_add" => Some((IrBinOp::I16x8Add, Ty::V128)),
            "i16x8_sub" => Some((IrBinOp::I16x8Sub, Ty::V128)),
            "i16x8_add_sat_s" => Some((IrBinOp::I16x8AddSatS, Ty::V128)),
            "i16x8_sub_sat_s" => Some((IrBinOp::I16x8SubSatS, Ty::V128)),
            "i16x8_min_s" => Some((IrBinOp::I16x8MinS, Ty::V128)),
            "i16x8_max_s" => Some((IrBinOp::I16x8MaxS, Ty::V128)),
            "i16x8_shl" => Some((IrBinOp::I16x8Shl, Ty::I32)),
            "i16x8_shr_s" => Some((IrBinOp::I16x8ShrS, Ty::I32)),
            "i16x8_shr_u" => Some((IrBinOp::I16x8ShrU, Ty::I32)),
            "i16x8_narrow_i32x4_s" => Some((IrBinOp::I16x8NarrowI32x4S, Ty::V128)),
            "i16x8_q15mulr_sat_s" => Some((IrBinOp::I16x8Q15MulrSatS, Ty::V128)),
            "i16x8_extmul_lo_i8x16_s" => Some((IrBinOp::I16x8ExtMulLoI8x16S, Ty::V128)),
            "i16x8_extmul_hi_i8x16_s" => Some((IrBinOp::I16x8ExtMulHiI8x16S, Ty::V128)),
            "i16x8_extmul_lo_i8x16_u" => Some((IrBinOp::I16x8ExtMulLoI8x16U, Ty::V128)),
            "i16x8_extmul_hi_i8x16_u" => Some((IrBinOp::I16x8ExtMulHiI8x16U, Ty::V128)),
            "i32x4_add" => Some((IrBinOp::I32x4Add, Ty::V128)),
            "i32x4_sub" => Some((IrBinOp::I32x4Sub, Ty::V128)),
            "i32x4_mul" => Some((IrBinOp::I32x4Mul, Ty::V128)),
            "i32x4_shl" => Some((IrBinOp::I32x4Shl, Ty::I32)),
            "i32x4_shr_s" => Some((IrBinOp::I32x4ShrS, Ty::I32)),
            "i32x4_shr_u" => Some((IrBinOp::I32x4ShrU, Ty::I32)),
            "i32x4_min" => Some((IrBinOp::I32x4MinS, Ty::V128)),
            "i32x4_max" => Some((IrBinOp::I32x4MaxS, Ty::V128)),
            "u32x4_max" => Some((IrBinOp::U32x4Max, Ty::V128)),
            "i32x4_lt" => Some((IrBinOp::I32x4LtS, Ty::V128)),
            "i32x4_le" => Some((IrBinOp::I32x4LeS, Ty::V128)),
            "i32x4_gt" => Some((IrBinOp::I32x4GtS, Ty::V128)),
            "i32x4_pack64" => Some((IrBinOp::I32x4Pack64, Ty::V128)),
            "i32x4_dot_i16x8_s" => Some((IrBinOp::I32x4DotI16x8S, Ty::V128)),
            "i32x4_extmul_lo_i16x8_s" => Some((IrBinOp::I32x4ExtMulLoI16x8S, Ty::V128)),
            "i32x4_extmul_hi_i16x8_s" => Some((IrBinOp::I32x4ExtMulHiI16x8S, Ty::V128)),
            "i32x4_extmul_lo_i16x8_u" => Some((IrBinOp::I32x4ExtMulLoI16x8U, Ty::V128)),
            "i32x4_extmul_hi_i16x8_u" => Some((IrBinOp::I32x4ExtMulHiI16x8U, Ty::V128)),
            "i64x2_extmul_lo" => Some((IrBinOp::I64x2ExtMulLo, Ty::V128)),
            "i64x2_extmul_hi" => Some((IrBinOp::I64x2ExtMulHi, Ty::V128)),
            "i64x2_add" => Some((IrBinOp::I64x2Add, Ty::V128)),
            "i64x2_shr_s" => Some((IrBinOp::I64x2ShrS, Ty::I32)),
            "i64x2_ge" => Some((IrBinOp::I64x2GeS, Ty::V128)),
            _ => None,
        } {
            let a = self.lower_expr(&args[0], Ty::V128, ops)?.unwrap();
            let b = self.lower_expr(&args[1], rhs_ty, ops)?.unwrap();
            let d = self.f.fresh_val(Ty::V128);
            ops.push(IrOp::Binary(d, bop, a, b));
            return Ok(Some(d));
        }

        // Regular function call
        let (callee, p_tys, ret_ty) = self
            .fn_ids
            .get(nm)
            .cloned()
            .ok_or_else(|| format!("unknown function '{nm}'"))?;
        if args.len() != p_tys.len() {
            return Err(format!("call '{nm}' expects {} args, got {}", p_tys.len(), args.len()));
        }
        let mut arg_vals = Vec::with_capacity(args.len());
        for (a, &pt) in args.iter().zip(p_tys.iter()) {
            arg_vals.push(self.lower_expr(a, pt, ops)?.unwrap());
        }
        let dst = if ret_ty == Ty::Void { None } else { Some(self.f.fresh_val(ret_ty)) };
        ops.push(IrOp::Call { dst, callee, args: arg_vals });
        Ok(dst.map(|d| self.coerce_i32_to_want(d, want, ops)))
    }
}
