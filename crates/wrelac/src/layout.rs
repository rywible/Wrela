//! Static Memory Arena Layout, Constant Eval, SoA Expansion & Magic Division Math (`wrelac/src/layout.rs`).

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::ast::*;

#[derive(Debug, Clone)]
pub struct StructLayout {
    pub ownership: Ownership,
    pub size: u32,
    pub align: u32,
    pub fields: Vec<(String, Type, u32)>,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BufferLayout {
    pub segment: BufferSegment,
    pub name: String,
    pub base: u32,
    pub dims: Vec<u32>,
    pub strides: Vec<u32>,
    pub elem_ty: Type,
    pub elem_size: u32,
    pub total_bytes: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentRange {
    pub base: u32,
    pub len: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SoaFieldLayout {
    pub field: String,
    pub buffer_name: String,
    pub base: u32,
    pub elem_ty: Type,
    pub elem_size: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SoaLayout {
    pub segment: BufferSegment,
    pub name: String,
    pub len: u32,
    pub padded_len: u32,
    pub fields: Vec<SoaFieldLayout>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryLayout {
    pub total_mem_bytes: u32,
    pub memory_pages: u32,
    pub state: SegmentRange,
    pub input: SegmentRange,
    pub table: SegmentRange,
    pub output: SegmentRange,
    #[serde(default)]
    pub eval: SegmentRange,
    pub scratch: SegmentRange,
    pub buffers: Vec<BufferLayout>,
    #[serde(default)]
    pub soas: Vec<SoaLayout>,
}

impl MemoryLayout {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("MemoryLayout serialization cannot fail")
    }

    pub fn buffer(&self, name: &str) -> Option<&BufferLayout> {
        self.buffers.iter().find(|b| b.name == name)
    }

    pub fn soa(&self, name: &str) -> Option<&SoaLayout> {
        self.soas.iter().find(|s| s.name == name)
    }
}

/// Exact 2-adic modular inverse modulo 2^32 for any odd `c`.
pub fn mod_inv_u32(c: u32) -> u32 {
    debug_assert!(c & 1 == 1);
    let mut x = c;
    for _ in 0..5 {
        x = x.wrapping_mul(2u32.wrapping_sub(c.wrapping_mul(x)));
    }
    x
}

/// Exact 2-adic modular inverse modulo 2^64 for any odd `c`.
pub fn mod_inv_u64(c: u64) -> u64 {
    debug_assert!(c & 1 == 1);
    let mut x = c;
    for _ in 0..6 {
        x = x.wrapping_mul(2u64.wrapping_sub(c.wrapping_mul(x)));
    }
    x
}

/// Granlund & Montgomery (1994) / Warren (*Hacker's Delight* Fig. 10-1) magic multiplier
/// and post-shift for signed 32-bit division by `d` (`|d| >= 3`, not a power of 2).
pub fn magic_signed_i32(d: i32) -> (i32, u32) {
    let ad = (d as i64).unsigned_abs() as u128;
    let t: u128 = (1u128 << 31) + if d < 0 { 1 } else { 0 };
    let anc: u128 = t - 1 - (t % ad);
    for p in 32u32..=64u32 {
        let two_p = 1u128 << p;
        let m = (two_p + ad - 1) / ad;
        let e = m * ad - two_p;
        if e * anc < two_p {
            let s = p - 32;
            let mag = if d > 0 {
                m as u32 as i32
            } else {
                (m as u32 as i32).wrapping_neg()
            };
            return (mag, s);
        }
    }
    unreachable!("signed magic multiplier always exists for 32-bit divisor {d}")
}

/// Granlund & Montgomery (1994) / Warren (*Hacker's Delight* Fig. 10-2) magic multiplier,
/// add-indicator flag, and shift for unsigned 32-bit division by `d >= 2`.
pub fn magic_unsigned_u32(d: u32) -> (u32, bool, u32) {
    let d128 = d as u128;
    let two32 = 1u128 << 32;
    let nc = (two32 - 1) - (two32 % d128);
    for p in 32u32..=64u32 {
        let two_p = 1u128 << p;
        let m = (two_p + d128 - 1) / d128;
        let e = m * d128 - two_p;
        if e * nc < two_p {
            let s = p - 32;
            if m < two32 {
                return (m as u32, false, s);
            } else {
                return ((m - two32) as u32, true, s);
            }
        }
    }
    unreachable!("unsigned magic multiplier always exists for 32-bit divisor {d}")
}

pub fn align_up(v: u32, align: u32) -> u32 {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

pub fn scalar_size_align(ty: &Type) -> Option<(u32, u32)> {
    match ty {
        Type::U8 => Some((1, 1)),
        Type::U16 => Some((2, 2)),
        Type::I32 | Type::Fix16 | Type::Q15 | Type::Q12 | Type::Bam16 => Some((4, 4)),
        Type::I64 => Some((8, 8)),
        Type::V128 => Some((16, 16)),
        Type::Void
        | Type::Struct(_)
        | Type::Ref(_)
        | Type::RefMut(_)
        | Type::Slice(_)
        | Type::SliceMut(_) => None,
    }
}

pub fn eval_const(e: &Expr, consts: &HashMap<String, (Type, i64)>) -> Result<i64, String> {
    match e {
        Expr::Int(v) => Ok(*v),
        Expr::Var(nm) => consts
            .get(nm)
            .map(|(_, v)| *v)
            .ok_or_else(|| format!("non-constant identifier '{nm}' in constant expression")),
        Expr::Neg(x) => Ok(eval_const(x, consts)?.wrapping_neg()),
        Expr::Bin(op, a, b) => {
            let va = eval_const(a, consts)?;
            let vb = eval_const(b, consts)?;
            Ok(match op {
                BinOp::Add => va.wrapping_add(vb),
                BinOp::Sub => va.wrapping_sub(vb),
                BinOp::Mul => va.wrapping_mul(vb),
                BinOp::And => va & vb,
                BinOp::Or => va | vb,
                BinOp::Xor => va ^ vb,
                BinOp::Shl => {
                    if !(0..64).contains(&vb) {
                        return Err(format!("const shift left amount {vb} out of range 0..63"));
                    }
                    va.wrapping_shl(vb as u32)
                }
                BinOp::ShrS => {
                    if !(0..64).contains(&vb) {
                        return Err(format!("const shift right amount {vb} out of range 0..63"));
                    }
                    va.wrapping_shr(vb as u32)
                }
                BinOp::ShrU => {
                    if !(0..64).contains(&vb) {
                        return Err(format!("const unsigned shift right amount {vb} out of range 0..63"));
                    }
                    ((va as u64).wrapping_shr(vb as u32)) as i64
                }
                _ => return Err(format!("unsupported op {:?} in const expression", op)),
            })
        }
        _ => Err("unsupported expression in const context".into()),
    }
}

/// Expands `soa name[N] { field: ty, ... }` into 16-byte-aligned contiguous per-field buffers
/// (`name__field[padded_N]: ty`) and rewrites `name.field[i]` accesses into `name__field[i]`.
pub fn expand_soas(prog: &Program) -> Result<(Program, Vec<(SoaDef, u32, u32)>), String> {
    if prog.soas.is_empty() {
        return Ok((prog.clone(), Vec::new()));
    }
    let mut consts: HashMap<String, (Type, i64)> = HashMap::new();
    for c in &prog.consts {
        let v = eval_const(&c.expr, &consts)
            .map_err(|e| format!("{} (const '{}'): {e}", c.span.format_prefix(), c.name))?;
        consts.insert(c.name.clone(), (c.ty.clone(), v));
    }
    let mut out = prog.clone();
    let mut soa_names: HashMap<String, HashSet<String>> = HashMap::new();
    let mut soa_records = Vec::new();
    for sd in &prog.soas {
        let len_i64 = eval_const(&sd.len, &consts)
            .map_err(|e| format!("{} (soa '{}'): {e}", sd.span.format_prefix(), sd.name))?;
        if len_i64 <= 0 {
            return Err(format!(
                "{}: soa '{}' length must be positive, got {len_i64}",
                sd.span.format_prefix(),
                sd.name
            ));
        }
        let len = len_i64 as u32;
        let padded_len = (len + 3) & !3;
        let mut fset = HashSet::new();
        for (fname, fty) in &sd.fields {
            if scalar_size_align(fty).is_none() {
                return Err(format!(
                    "{}: soa '{}' field '{fname}' must be a scalar type",
                    sd.span.format_prefix(),
                    sd.name
                ));
            }
            fset.insert(fname.clone());
            out.buffers.push(BufferDef {
                segment: sd.segment,
                name: format!("{}__{fname}", sd.name),
                dims: vec![Expr::Int(padded_len as i64)],
                elem_ty: fty.clone(),
                align: Some(sd.align.unwrap_or(16).max(16)),
                span: sd.span.clone(),
            });
        }
        soa_names.insert(sd.name.clone(), fset);
        soa_records.push((sd.clone(), len, padded_len));
    }
    out.soas.clear();

    fn rw_expr(e: &Expr, soas: &HashMap<String, HashSet<String>>) -> Expr {
        match e {
            Expr::Field(base, fname) => {
                if let Expr::Var(sname) = base.as_ref() {
                    if let Some(fields) = soas.get(sname) {
                        if fields.contains(fname) {
                            return Expr::Var(format!("{sname}__{fname}"));
                        }
                    }
                }
                Expr::Field(Box::new(rw_expr(base, soas)), fname.clone())
            }
            Expr::Index(base, idx) => Expr::Index(Box::new(rw_expr(base, soas)), Box::new(rw_expr(idx, soas))),
            Expr::Neg(x) => Expr::Neg(Box::new(rw_expr(x, soas))),
            Expr::Ref(x) => Expr::Ref(Box::new(rw_expr(x, soas))),
            Expr::RefMut(x) => Expr::RefMut(Box::new(rw_expr(x, soas))),
            Expr::Bin(op, a, b) => Expr::Bin(*op, Box::new(rw_expr(a, soas)), Box::new(rw_expr(b, soas))),
            Expr::Call(nm, args) => Expr::Call(nm.clone(), args.iter().map(|a| rw_expr(a, soas)).collect()),
            Expr::StructLit(s, fs) => {
                Expr::StructLit(s.clone(), fs.iter().map(|(k, v)| (k.clone(), rw_expr(v, soas))).collect())
            }
            Expr::EnumLit(e, v, args) => {
                Expr::EnumLit(e.clone(), v.clone(), args.iter().map(|a| rw_expr(a, soas)).collect())
            }
            Expr::IfExpr { cond, then_blk, else_blk } => Expr::IfExpr {
                cond: Box::new(rw_expr(cond, soas)),
                then_blk: rw_blk(then_blk, soas),
                else_blk: rw_blk(else_blk, soas),
            },
            Expr::Match { scrutinee, arms } => Expr::Match {
                scrutinee: Box::new(rw_expr(scrutinee, soas)),
                arms: arms
                    .iter()
                    .map(|a| MatchArm {
                        enum_name: a.enum_name.clone(),
                        variant: a.variant.clone(),
                        bindings: a.bindings.clone(),
                        body: rw_blk(&a.body, soas),
                    })
                    .collect(),
            },
            other => other.clone(),
        }
    }
    fn rw_blk(b: &Block, soas: &HashMap<String, HashSet<String>>) -> Block {
        let stmts = b
            .stmts
            .iter()
            .map(|s| match s {
                Stmt::Let { name, ty, expr } => Stmt::Let { name: name.clone(), ty: ty.clone(), expr: rw_expr(expr, soas) },
                Stmt::Assign { name, expr } => Stmt::Assign { name: name.clone(), expr: rw_expr(expr, soas) },
                Stmt::AssignPlace { target, expr } => Stmt::AssignPlace { target: rw_expr(target, soas), expr: rw_expr(expr, soas) },
                Stmt::RevOp { op, target, rhs } => Stmt::RevOp { op: *op, target: rw_expr(target, soas), rhs: rw_expr(rhs, soas) },
                Stmt::Swap { a, b } => Stmt::Swap { a: rw_expr(a, soas), b: rw_expr(b, soas) },
                Stmt::If { cond, then_blk, else_blk } => Stmt::If {
                    cond: rw_expr(cond, soas),
                    then_blk: rw_blk(then_blk, soas),
                    else_blk: else_blk.as_ref().map(|eb| rw_blk(eb, soas)),
                },
                Stmt::While { cond, body, unroll } => Stmt::While {
                    cond: rw_expr(cond, soas),
                    body: rw_blk(body, soas),
                    unroll: *unroll,
                },
                Stmt::For { var, start, end, body, parallel, unroll } => Stmt::For {
                    var: var.clone(),
                    start: rw_expr(start, soas),
                    end: rw_expr(end, soas),
                    body: rw_blk(body, soas),
                    parallel: *parallel,
                    unroll: *unroll,
                },
                Stmt::ComptimeFor { var, target, body } => Stmt::ComptimeFor {
                    var: var.clone(),
                    target: target.clone(),
                    body: rw_blk(body, soas),
                },
                Stmt::Break => Stmt::Break,
                Stmt::Return(o) => Stmt::Return(o.as_ref().map(|e| rw_expr(e, soas))),
                Stmt::ExprStmt(e) => Stmt::ExprStmt(rw_expr(e, soas)),
            })
            .collect();
        Block { stmts, tail: b.tail.as_ref().map(|t| Box::new(rw_expr(t, soas))) }
    }
    for f in &mut out.fns {
        f.body = rw_blk(&f.body, &soa_names);
    }
    Ok((out, soa_records))
}
