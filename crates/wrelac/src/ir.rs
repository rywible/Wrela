//! Unified Typed Region-Structured SSA IR (`wrelac/src/ir.rs`).
//!
//! Dense arena-indexed intermediate representation shared across every Wrela pipeline:
//!   - Surface `.Wrela` (scalar, structs, enums, slices, SoA, `for`/`par_for`, `@reversible`, `@diff`)
//!   - `Wrela-Micro` Tier-1 direct lowering
//!
//! Provides four built-in static/runtime capabilities on the exact same IR:
//!   1. `verify_module`: checks SSA def-before-use, exact operand types, segment-effect rules,
//!      and bounded loop invariants after every pass.
//!   2. `compute_wcet`: computes exact worst-case static instruction bounds for total functions.
//!   3. `analyze_intervals`: lightweight signed interval `[lo, hi]` analysis for bounds-check
//!      elimination and fixed-point narrowing.
//!   4. `Interpreter`: bit-exact Tier-0 reference evaluator for three-way differential testing
//!      (`IR_interp == WASM_O0 == WASM_O2`) and zero-JIT `Wrela-Micro` hypothesis screening.

use std::collections::{HashMap, HashSet};

use crate::ast::{BufferSegment, CircuitCaps, FnKind};
use crate::desugar::MemoryLayout;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ty {
    I32,
    I64,
    V128,
    Void,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BufId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FnId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemKind {
    U8,
    U16,
    I32,
    I64,
    V128,
    V128Load32Splat,
    V128Load64Splat,
}

impl MemKind {
    pub fn val_ty(self) -> Ty {
        match self {
            MemKind::U8 | MemKind::U16 | MemKind::I32 => Ty::I32,
            MemKind::I64 => Ty::I64,
            MemKind::V128 | MemKind::V128Load32Splat | MemKind::V128Load64Splat => Ty::V128,
        }
    }

    pub fn align_log2(self) -> u32 {
        match self {
            MemKind::U8 => 0,
            MemKind::U16 => 1,
            MemKind::I32 | MemKind::V128 | MemKind::V128Load32Splat => 2,
            MemKind::I64 | MemKind::V128Load64Splat => 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnOp {
    Neg,
    Clz,
    Ctz,
    Popcnt,
    Abs,
    I64ExtendI32S,
    I64ExtendI32U,
    I32WrapI64,
    V128Not,
    V128AnyTrue,
    I8x16Splat,
    I8x16Bitmask,
    I16x8Splat,
    I16x8ExtendLoI8x16S,
    I16x8ExtendHiI8x16S,
    I16x8ExtendLoI8x16U,
    I16x8ExtendHiI8x16U,
    I16x8ExtAddPairwiseI8x16S,
    I32x4Splat,
    I32x4Abs,
    I32x4Neg,
    I32x4Bitmask,
    I32x4ExtendLoU16,
    I32x4ExtendHiU16,
    I32x4ExtendLoI16x8S,
    I32x4ExtendHiI16x8S,
    I32x4ExtAddPairwiseI16x8S,
    I64x2Splat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrBinOp {
    // Scalar i32 / i64
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    ShrS,
    ShrU,
    Rotl,
    Rotr,
    Eq,
    Ne,
    LtS,
    LeS,
    GtS,
    GeS,
    LtU,
    LeU,
    GtU,
    GeU,
    MinS,
    MaxS,
    SatAdd,
    SatSub,
    // SIMD128 v128
    V128And,
    V128AndNot,
    V128Or,
    V128Xor,
    I8x16Swizzle,
    I8x16Add,
    I8x16Sub,
    I8x16AvgrU,
    I8x16MinS,
    I8x16MaxS,
    I8x16ShrU,
    I8x16NarrowI16x8U,
    I16x8Add,
    I16x8Sub,
    I16x8AddSatS,
    I16x8SubSatS,
    I16x8MinS,
    I16x8MaxS,
    I16x8Shl,
    I16x8ShrS,
    I16x8ShrU,
    I16x8NarrowI32x4S,
    I16x8Q15MulrSatS,
    I16x8ExtMulLoI8x16S,
    I16x8ExtMulHiI8x16S,
    I16x8ExtMulLoI8x16U,
    I16x8ExtMulHiI8x16U,
    I32x4Add,
    I32x4Sub,
    I32x4Mul,
    I32x4Shl,
    I32x4ShrS,
    I32x4ShrU,
    I32x4MinS,
    I32x4MaxS,
    U32x4Max,
    I32x4LtS,
    I32x4LeS,
    I32x4GtS,
    I32x4Pack64,
    I32x4DotI16x8S,
    I32x4ExtMulLoI16x8S,
    I32x4ExtMulHiI16x8S,
    I32x4ExtMulLoI16x8U,
    I32x4ExtMulHiI16x8U,
    I64x2ExtMulLo,
    I64x2ExtMulHi,
    I64x2Add,
    I64x2ShrS,
    I64x2GeS,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LaneOp {
    I8x16ExtractS,
    I8x16ExtractU,
    I8x16Replace,
    I16x8ExtractS,
    I16x8ExtractU,
    I16x8Replace,
    I32x4Extract,
    I32x4Replace,
    I64x2Extract,
    I64x2Replace,
}

#[derive(Debug, Clone, Default)]
pub struct IrBlock {
    pub ops: Vec<IrOp>,
    pub result: Option<ValId>,
}

#[derive(Debug, Clone)]
pub enum IrOp {
    ConstI32(ValId, i32),
    ConstI64(ValId, i64),
    ConstV128(ValId, i128),
    SlotGet(ValId, SlotId),
    SlotSet(SlotId, ValId),
    Unary(ValId, UnOp, ValId),
    Binary(ValId, IrBinOp, ValId, ValId),
    /// Fixed-point auto-widening multiply: `i32((i64(a) * i64(b)) >> frac_bits)`.
    QMul {
        dst: ValId,
        a: ValId,
        b: ValId,
        frac_bits: u8,
    },
    /// `select(cond, t_val, f_val)` (scalar I32/I64) or `v128_select(mask, t_val, f_val)`.
    Select {
        dst: ValId,
        cond: ValId,
        t_val: ValId,
        f_val: ValId,
    },
    /// `clamp(x, lo, hi)` on signed I32.
    Clamp {
        dst: ValId,
        x: ValId,
        lo: ValId,
        hi: ValId,
    },
    SimdLane {
        dst: ValId,
        op: LaneOp,
        vec: ValId,
        lane: u8,
        val: Option<ValId>,
    },
    SimdShuffle {
        dst: ValId,
        a: ValId,
        b: ValId,
        lanes: [u8; 16],
    },
    /// 8-point integer Walsh-Hadamard butterfly over `i16x8` (`H_8^2 = 8 I_8`).
    /// When `checked == true`, traps if any input lane falls outside `[-4096, 4095]`.
    Fwht8 {
        dst: ValId,
        src: ValId,
        checked: bool,
    },
    Load {
        dst: ValId,
        buf: Option<BufId>,
        kind: MemKind,
        addr: ValId,
        offset: u32,
    },
    Store {
        buf: Option<BufId>,
        kind: MemKind,
        addr: ValId,
        offset: u32,
        val: ValId,
    },
    Call {
        dst: Option<ValId>,
        callee: FnId,
        args: Vec<ValId>,
    },
    If {
        dst: Option<ValId>,
        cond: ValId,
        then_blk: IrBlock,
        else_blk: IrBlock,
    },
    While {
        cond_blk: IrBlock,
        cond_val: ValId,
        body: IrBlock,
        unroll: Option<u32>,
    },
    /// Statically structured counted loop `for iv in start..end` (step > 0).
    /// When `parallel == true`, iterations are declared order-independent (SPMD-vectorizable).
    For {
        iv: SlotId,
        start: ValId,
        end: ValId,
        step: i32,
        parallel: bool,
        unroll: Option<u32>,
        body: IrBlock,
    },
    Break,
    Return(Option<ValId>),
    Trap,
}

#[derive(Debug, Clone)]
pub struct IrBufMeta {
    pub name: String,
    pub segment: BufferSegment,
    pub base: u32,
    pub total_bytes: u32,
    pub elem_size: u32,
    pub dims: Vec<u32>,
    pub strides: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct IrFunc {
    pub name: String,
    pub exported: bool,
    pub inline_hint: bool,
    pub kind: FnKind,
    pub caps: CircuitCaps,
    pub params: Vec<Ty>,
    pub ret: Ty,
    pub slots: Vec<Ty>,
    pub vals: Vec<Ty>,
    pub body: IrBlock,
}

impl IrFunc {
    pub fn new(
        name: String,
        exported: bool,
        inline_hint: bool,
        kind: FnKind,
        params: Vec<Ty>,
        ret: Ty,
    ) -> Self {
        let slots = params.clone();
        Self {
            name,
            exported,
            inline_hint,
            kind,
            caps: CircuitCaps::default(),
            params,
            ret,
            slots,
            vals: Vec::new(),
            body: IrBlock::default(),
        }
    }

    pub fn fresh_val(&mut self, ty: Ty) -> ValId {
        let id = ValId(self.vals.len() as u32);
        self.vals.push(ty);
        id
    }

    pub fn fresh_slot(&mut self, ty: Ty) -> SlotId {
        let id = SlotId(self.slots.len() as u32);
        self.slots.push(ty);
        id
    }

    pub fn val_ty(&self, v: ValId) -> Ty {
        self.vals[v.0 as usize]
    }
}

#[derive(Debug, Clone, Default)]
pub struct IrModule {
    pub memory_pages: Option<u32>,
    pub layout: MemoryLayout,
    pub buffers: Vec<IrBufMeta>,
    pub funcs: Vec<IrFunc>,
}

impl IrOp {
    pub fn def_val(&self) -> Option<ValId> {
        match self {
            IrOp::ConstI32(d, _)
            | IrOp::ConstI64(d, _)
            | IrOp::ConstV128(d, _)
            | IrOp::SlotGet(d, _)
            | IrOp::Unary(d, _, _)
            | IrOp::Binary(d, _, _, _)
            | IrOp::QMul { dst: d, .. }
            | IrOp::Select { dst: d, .. }
            | IrOp::Clamp { dst: d, .. }
            | IrOp::SimdLane { dst: d, .. }
            | IrOp::SimdShuffle { dst: d, .. }
            | IrOp::Fwht8 { dst: d, .. }
            | IrOp::Load { dst: d, .. } => Some(*d),
            IrOp::Call { dst, .. } | IrOp::If { dst, .. } => *dst,
            _ => None,
        }
    }

    pub fn def_val_mut(&mut self) -> Option<&mut ValId> {
        match self {
            IrOp::ConstI32(d, _)
            | IrOp::ConstI64(d, _)
            | IrOp::ConstV128(d, _)
            | IrOp::SlotGet(d, _)
            | IrOp::Unary(d, _, _)
            | IrOp::Binary(d, _, _, _)
            | IrOp::QMul { dst: d, .. }
            | IrOp::Select { dst: d, .. }
            | IrOp::Clamp { dst: d, .. }
            | IrOp::SimdLane { dst: d, .. }
            | IrOp::SimdShuffle { dst: d, .. }
            | IrOp::Fwht8 { dst: d, .. }
            | IrOp::Load { dst: d, .. } => Some(d),
            IrOp::Call { dst, .. } | IrOp::If { dst, .. } => dst.as_mut(),
            _ => None,
        }
    }

    /// Visits immediate operand `ValId` uses on this op (non-recursive into sub-blocks).
    pub fn visit_uses(&self, mut f: impl FnMut(ValId)) {
        match self {
            IrOp::ConstI32(..) | IrOp::ConstI64(..) | IrOp::ConstV128(..) | IrOp::SlotGet(..) | IrOp::Break | IrOp::Trap => {}
            IrOp::SlotSet(_, v) | IrOp::Unary(_, _, v) | IrOp::Fwht8 { src: v, .. } | IrOp::Load { addr: v, .. } | IrOp::If { cond: v, .. } | IrOp::While { cond_val: v, .. } | IrOp::Return(Some(v)) => f(*v),
            IrOp::Return(None) => {}
            IrOp::Binary(_, _, a, b) | IrOp::QMul { a, b, .. } | IrOp::SimdShuffle { a, b, .. } | IrOp::Store { addr: a, val: b, .. } | IrOp::For { start: a, end: b, .. } => { f(*a); f(*b); }
            IrOp::Select { cond: a, t_val: b, f_val: c, .. } | IrOp::Clamp { x: a, lo: b, hi: c, .. } => { f(*a); f(*b); f(*c); }
            IrOp::SimdLane { vec, val, .. } => { f(*vec); if let Some(v) = val { f(*v); } }
            IrOp::Call { args, .. } => for &a in args { f(a); },
        }
    }

    /// Mutably visits immediate operand `ValId` uses on this op (non-recursive into sub-blocks).
    pub fn visit_uses_mut(&mut self, mut f: impl FnMut(&mut ValId)) {
        match self {
            IrOp::ConstI32(..) | IrOp::ConstI64(..) | IrOp::ConstV128(..) | IrOp::SlotGet(..) | IrOp::Break | IrOp::Trap | IrOp::Return(None) => {}
            IrOp::SlotSet(_, v) | IrOp::Unary(_, _, v) | IrOp::Fwht8 { src: v, .. } | IrOp::Load { addr: v, .. } | IrOp::If { cond: v, .. } | IrOp::While { cond_val: v, .. } | IrOp::Return(Some(v)) => f(v),
            IrOp::Binary(_, _, a, b) | IrOp::QMul { a, b, .. } | IrOp::SimdShuffle { a, b, .. } | IrOp::Store { addr: a, val: b, .. } | IrOp::For { start: a, end: b, .. } => { f(a); f(b); }
            IrOp::Select { cond: a, t_val: b, f_val: c, .. } | IrOp::Clamp { x: a, lo: b, hi: c, .. } => { f(a); f(b); f(c); }
            IrOp::SimdLane { vec, val, .. } => { f(vec); if let Some(v) = val { f(v); } }
            IrOp::Call { args, .. } => for a in args { f(a); },
        }
    }

    pub fn visit_slots_mut(&mut self, mut f: impl FnMut(&mut SlotId)) {
        match self {
            IrOp::SlotGet(_, s) | IrOp::SlotSet(s, _) | IrOp::For { iv: s, .. } => f(s),
            _ => {}
        }
    }

    pub fn visit_subblocks(&self, mut f: impl FnMut(&IrBlock)) {
        match self {
            IrOp::If { then_blk, else_blk, .. } => { f(then_blk); f(else_blk); }
            IrOp::While { cond_blk, body, .. } => { f(cond_blk); f(body); }
            IrOp::For { body, .. } => f(body),
            _ => {}
        }
    }

    pub fn visit_subblocks_mut(&mut self, mut f: impl FnMut(&mut IrBlock)) {
        match self {
            IrOp::If { then_blk, else_blk, .. } => { f(then_blk); f(else_blk); }
            IrOp::While { cond_blk, body, .. } => { f(cond_blk); f(body); }
            IrOp::For { body, .. } => f(body),
            _ => {}
        }
    }

    pub fn is_pure_no_mem(&self) -> bool {
        matches!(
            self,
            IrOp::ConstI32(..)
                | IrOp::ConstI64(..)
                | IrOp::ConstV128(..)
                | IrOp::SlotGet(..)
                | IrOp::Unary(..)
                | IrOp::Binary(..)
                | IrOp::QMul { .. }
                | IrOp::Select { .. }
                | IrOp::Clamp { .. }
                | IrOp::SimdLane { .. }
                | IrOp::SimdShuffle { .. }
                | IrOp::Fwht8 { checked: false, .. }
        )
    }
}

impl IrModule {
    pub fn fn_by_name(&self, name: &str) -> Option<FnId> {
        self.funcs
            .iter()
            .position(|f| f.name == name)
            .map(|i| FnId(i as u32))
    }
}

// ============================================================================
// 1. Mandatory IR Verifier (`verify_module`)
// ============================================================================

pub fn verify_module(m: &IrModule) -> Result<(), String> {
    for (fi, f) in m.funcs.iter().enumerate() {
        if f.slots.len() < f.params.len() {
            return Err(format!("IR verify ({}): fewer slots than params", f.name));
        }
        for (pi, &pt) in f.params.iter().enumerate() {
            if f.slots[pi] != pt {
                return Err(format!("IR verify ({}): param slot {pi} type mismatch", f.name));
            }
        }
        let mut defined = HashSet::new();
        verify_block(m, f, fi, &f.body, &mut defined)?;
        if let Some(rv) = f.body.result {
            check_val(f, rv, &defined)?;
            if f.ret != Ty::Void && f.val_ty(rv) != f.ret {
                return Err(format!(
                    "IR verify ({}): return value type {:?} != {:?}",
                    f.name,
                    f.val_ty(rv),
                    f.ret
                ));
            }
        }
    }
    verify_capabilities(m)?;
    Ok(())
}

/// Verifies opt-in orthogonal circuit capabilities (`@comb`, `@linear`, `@tropical`, `@lut4`)
/// with actionable diagnostics naming the function, offending operation, and required rewrite.
pub fn verify_capabilities(m: &IrModule) -> Result<(), String> {
    for f in &m.funcs {
        if f.caps.comb {
            let consts = collect_const_i32s(m, &f.body);
            check_comb_block(m, f, &f.body, &consts)?;
        }
        if f.caps.linear {
            let consts = collect_const_i32s(m, &f.body);
            check_linear_block(m, f, &f.body, &consts)?;
        }
        if f.caps.tropical {
            check_tropical_block(m, f, &f.body)?;
        }
        if f.caps.lut4 {
            check_lut4_fn(m, f)?;
        }
    }
    Ok(())
}

fn is_ir_query_stub(m: &IrModule, callee: FnId) -> bool {
    m.funcs
        .get(callee.0 as usize)
        .map_or(false, |cf| cf.name.starts_with("__wrela_ir_q__"))
}

fn collect_const_i32s(m: &IrModule, blk: &IrBlock) -> HashSet<ValId> {
    let mut s = HashSet::new();
    fn rec(m: &IrModule, blk: &IrBlock, out: &mut HashSet<ValId>) {
        for op in &blk.ops {
            match op {
                IrOp::ConstI32(d, _) => {
                    out.insert(*d);
                }
                IrOp::Call { dst: Some(d), callee, .. } if is_ir_query_stub(m, *callee) => {
                    out.insert(*d);
                }
                _ => {}
            }
            op.visit_subblocks(|sb| rec(m, sb, out));
        }
    }
    rec(m, blk, &mut s);
    s
}

fn check_comb_block(
    m: &IrModule,
    f: &IrFunc,
    blk: &IrBlock,
    consts: &HashSet<ValId>,
) -> Result<(), String> {
    for op in &blk.ops {
        match op {
            IrOp::While { .. } => {
                return Err(format!(
                    "CAPABILITY VIOLATION in @comb fn '{}': 'while' loop is not combinational; replace with bounded unrolled logic or remove @comb",
                    f.name
                ));
            }
            IrOp::For { start, end, step, .. } if *step <= 0 || !consts.contains(start) || !consts.contains(end) => {
                return Err(format!(
                    "CAPABILITY VIOLATION in @comb fn '{}': dynamic-bound 'for' loop is not combinational; use constant bounds or remove @comb",
                    f.name
                ));
            }
            IrOp::If { .. } => {
                return Err(format!(
                    "CAPABILITY VIOLATION in @comb fn '{}': dynamic 'if' branch breaks branchless @comb; rewrite with `select(cond, t, f)`",
                    f.name
                ));
            }
            IrOp::Break | IrOp::Trap => {
                return Err(format!(
                    "CAPABILITY VIOLATION in @comb fn '{}': break/trap is forbidden in branchless @comb",
                    f.name
                ));
            }
            IrOp::Store { buf: None, .. } => {
                return Err(format!(
                    "CAPABILITY VIOLATION in @comb fn '{}': dynamic/unattributed store may write `state` and is forbidden in @comb",
                    f.name
                ));
            }
            IrOp::Store { buf: Some(bid), .. }
                if m.buffers.get(bid.0 as usize).map(|b| b.segment) == Some(BufferSegment::State) =>
            {
                return Err(format!(
                    "CAPABILITY VIOLATION in @comb fn '{}': writing `state` segment is forbidden in @comb; return values instead or use @step",
                    f.name
                ));
            }
            IrOp::Call { callee, .. } if !is_ir_query_stub(m, *callee) => {
                let cf = &m.funcs[callee.0 as usize];
                if !cf.caps.comb {
                    return Err(format!(
                        "CAPABILITY VIOLATION in @comb fn '{}': calling non-@comb fn '{}' breaks @comb closure; mark '{}' @comb or inline it",
                        f.name, cf.name, cf.name
                    ));
                }
            }
            _ => {}
        }
        let mut sub_err: Option<String> = None;
        op.visit_subblocks(|sb| {
            if sub_err.is_none() {
                if let Err(e) = check_comb_block(m, f, sb, consts) {
                    sub_err = Some(e);
                }
            }
        });
        if let Some(e) = sub_err {
            return Err(e);
        }
    }
    Ok(())
}

fn check_linear_block(
    m: &IrModule,
    f: &IrFunc,
    blk: &IrBlock,
    consts: &HashSet<ValId>,
) -> Result<(), String> {
    for op in &blk.ops {
        match op {
            IrOp::Unary(_, uop, _) => match uop {
                UnOp::Neg
                | UnOp::I32WrapI64
                | UnOp::I64ExtendI32S
                | UnOp::I64ExtendI32U
                | UnOp::I8x16Splat
                | UnOp::I16x8Splat
                | UnOp::I32x4Splat
                | UnOp::I64x2Splat
                | UnOp::I32x4Neg
                | UnOp::I16x8ExtendLoI8x16S
                | UnOp::I16x8ExtendHiI8x16S
                | UnOp::I16x8ExtendLoI8x16U
                | UnOp::I16x8ExtendHiI8x16U
                | UnOp::I32x4ExtendLoI16x8S
                | UnOp::I32x4ExtendHiI16x8S => {}
                other => {
                    return Err(format!(
                        "CAPABILITY VIOLATION in @linear fn '{}': unary op '{:?}' is nonlinear; remove @linear or use @tropical",
                        f.name, other
                    ));
                }
            },
            IrOp::Binary(_, bop, a, b) => match bop {
                IrBinOp::Add
                | IrBinOp::Sub
                | IrBinOp::I16x8Add
                | IrBinOp::I16x8Sub
                | IrBinOp::I32x4Add
                | IrBinOp::I32x4Sub => {}
                IrBinOp::Mul if consts.contains(a) || consts.contains(b) => {}
                IrBinOp::Shl | IrBinOp::ShrS | IrBinOp::ShrU if consts.contains(b) => {}
                other => {
                    return Err(format!(
                        "CAPABILITY VIOLATION in @linear fn '{}': op '{:?}' breaks linear closure; restrict to +, -, *const, constant shift, or fwht8",
                        f.name, other
                    ));
                }
            },
            IrOp::QMul { a, b, .. } => {
                if !consts.contains(a) && !consts.contains(b) {
                    return Err(format!(
                        "CAPABILITY VIOLATION in @linear fn '{}': bilinear `qmul` of two non-constants breaks @linear; make one operand constant or remove @linear",
                        f.name
                    ));
                }
            }
            IrOp::Clamp { .. } | IrOp::Select { .. } => {
                return Err(format!(
                    "CAPABILITY VIOLATION in @linear fn '{}': nonlinear '{}' forbidden in @linear; use @tropical or general circuit",
                    f.name,
                    match op { IrOp::Clamp { .. } => "clamp", _ => "select" }
                ));
            }
            IrOp::If { .. } | IrOp::While { .. } => {
                return Err(format!(
                    "CAPABILITY VIOLATION in @linear fn '{}': data-dependent branch/while breaks @linear",
                    f.name
                ));
            }
            IrOp::Call { callee, .. } if !is_ir_query_stub(m, *callee) => {
                let cf = &m.funcs[callee.0 as usize];
                if !cf.caps.linear {
                    return Err(format!(
                        "CAPABILITY VIOLATION in @linear fn '{}': calling non-@linear fn '{}' breaks @linear closure",
                        f.name, cf.name
                    ));
                }
            }
            _ => {}
        }
        let mut sub_err: Option<String> = None;
        op.visit_subblocks(|sb| {
            if sub_err.is_none() {
                if let Err(e) = check_linear_block(m, f, sb, consts) {
                    sub_err = Some(e);
                }
            }
        });
        if let Some(e) = sub_err {
            return Err(e);
        }
    }
    Ok(())
}

fn check_tropical_block(m: &IrModule, f: &IrFunc, blk: &IrBlock) -> Result<(), String> {
    for op in &blk.ops {
        match op {
            IrOp::Unary(_, uop, _) => match uop {
                UnOp::Neg
                | UnOp::Abs
                | UnOp::I32x4Abs
                | UnOp::I32x4Neg
                | UnOp::I32WrapI64
                | UnOp::I64ExtendI32S
                | UnOp::I64ExtendI32U
                | UnOp::I8x16Splat
                | UnOp::I16x8Splat
                | UnOp::I32x4Splat
                | UnOp::I64x2Splat
                | UnOp::I16x8ExtendLoI8x16S
                | UnOp::I16x8ExtendHiI8x16S
                | UnOp::I16x8ExtendLoI8x16U
                | UnOp::I16x8ExtendHiI8x16U
                | UnOp::I32x4ExtendLoI16x8S
                | UnOp::I32x4ExtendHiI16x8S => {}
                other => {
                    return Err(format!(
                        "CAPABILITY VIOLATION in @tropical fn '{}': unary op '{:?}' is outside tropical semiring",
                        f.name, other
                    ));
                }
            },
            IrOp::Binary(_, bop, _, _) => match bop {
                IrBinOp::Add
                | IrBinOp::MinS
                | IrBinOp::MaxS
                | IrBinOp::SatAdd
                | IrBinOp::Eq
                | IrBinOp::Ne
                | IrBinOp::LtS
                | IrBinOp::LeS
                | IrBinOp::GtS
                | IrBinOp::GeS
                | IrBinOp::I16x8Add
                | IrBinOp::I16x8AddSatS
                | IrBinOp::I32x4Add
                | IrBinOp::I16x8MinS
                | IrBinOp::I16x8MaxS
                | IrBinOp::I32x4MinS
                | IrBinOp::I32x4MaxS => {}
                other => {
                    return Err(format!(
                        "CAPABILITY VIOLATION in @tropical fn '{}': op '{:?}' is outside tropical semiring (allowed: min, max, abs, clamp, +, compare)",
                        f.name, other
                    ));
                }
            },
            IrOp::QMul { .. } | IrOp::Fwht8 { .. } => {
                return Err(format!(
                    "CAPABILITY VIOLATION in @tropical fn '{}': ring multiply/fwht8 is outside @tropical; use @linear or remove @tropical",
                    f.name
                ));
            }
            IrOp::Call { callee, .. } if !is_ir_query_stub(m, *callee) => {
                let cf = &m.funcs[callee.0 as usize];
                if !cf.caps.tropical {
                    return Err(format!(
                        "CAPABILITY VIOLATION in @tropical fn '{}': calling non-@tropical fn '{}' breaks @tropical closure",
                        f.name, cf.name
                    ));
                }
            }
            _ => {}
        }
        let mut sub_err: Option<String> = None;
        op.visit_subblocks(|sb| {
            if sub_err.is_none() {
                if let Err(e) = check_tropical_block(m, f, sb) {
                    sub_err = Some(e);
                }
            }
        });
        if let Some(e) = sub_err {
            return Err(e);
        }
    }
    Ok(())
}

fn check_lut4_fn(m: &IrModule, f: &IrFunc) -> Result<(), String> {
    if f.ret != Ty::I32 {
        return Err(format!(
            "CAPABILITY VIOLATION in @lut4 fn '{}': @lut4 requires I32 return type, got {:?}",
            f.name, f.ret
        ));
    }
    fn check_ops(m: &IrModule, f: &IrFunc, blk: &IrBlock, ret_vals: &mut Vec<ValId>) -> Result<(), String> {
        for op in &blk.ops {
            match op {
                IrOp::Load { .. }
                | IrOp::Store { .. }
                | IrOp::While { .. }
                | IrOp::For { .. }
                | IrOp::If { .. }
                | IrOp::Trap => {
                    return Err(format!(
                        "CAPABILITY VIOLATION in @lut4 fn '{}': loops, branches, traps, and memory are forbidden in @lut4; keep pure 4-bit DAG",
                        f.name
                    ));
                }
                IrOp::Call { callee, .. } if !is_ir_query_stub(m, *callee) => {
                    return Err(format!(
                        "CAPABILITY VIOLATION in @lut4 fn '{}': calls are forbidden in @lut4; keep pure 4-bit DAG",
                        f.name
                    ));
                }
                IrOp::Return(Some(v)) => ret_vals.push(*v),
                _ => {}
            }
            let mut sub_err: Option<String> = None;
            op.visit_subblocks(|sb| {
                if sub_err.is_none() {
                    if let Err(e) = check_ops(m, f, sb, ret_vals) {
                        sub_err = Some(e);
                    }
                }
            });
            if let Some(e) = sub_err {
                return Err(e);
            }
        }
        Ok(())
    }
    let mut ret_vals = Vec::new();
    check_ops(m, f, &f.body, &mut ret_vals)?;
    if let Some(res) = f.body.result {
        ret_vals.push(res);
    }
    let abs = analyze_tnum_intervals(f);
    for res in ret_vals {
        let iv = abs.get(&res).map(|a| a.iv).unwrap_or(Interval::TOP_I32);
        let fits_i8 = iv.in_range(-128, 127);
        let fits_u8 = iv.in_range(0, 255);
        if !fits_i8 && !fits_u8 {
            return Err(format!(
                "CAPABILITY VIOLATION in @lut4 fn '{}': output interval [{}, {}] is not proven inside 8-bit lane range ([-128, 127] or [0, 255]); clamp or mask output",
                f.name, iv.lo, iv.hi
            ));
        }
    }
    Ok(())
}

fn check_val(f: &IrFunc, v: ValId, defined: &HashSet<ValId>) -> Result<Ty, String> {
    let idx = v.0 as usize;
    if idx >= f.vals.len() {
        return Err(format!("IR verify ({}): ValId({}) out of bounds", f.name, v.0));
    }
    if !defined.contains(&v) {
        return Err(format!("IR verify ({}): use of undefined ValId({})", f.name, v.0));
    }
    Ok(f.vals[idx])
}

fn define_val(f: &IrFunc, v: ValId, expected: Ty, defined: &mut HashSet<ValId>) -> Result<(), String> {
    let idx = v.0 as usize;
    if idx >= f.vals.len() {
        return Err(format!("IR verify ({}): def ValId({}) out of bounds", f.name, v.0));
    }
    if f.vals[idx] != expected {
        return Err(format!(
            "IR verify ({}): ValId({}) declared {:?}, defined as {:?}",
            f.name, v.0, f.vals[idx], expected
        ));
    }
    if !defined.insert(v) {
        return Err(format!("IR verify ({}): duplicate SSA def ValId({})", f.name, v.0));
    }
    Ok(())
}

fn check_seg_access(f: &IrFunc, m: &IrModule, buf: Option<BufId>, is_write: bool) -> Result<(), String> {
    let Some(bid) = buf else { return Ok(()); };
    let meta = m
        .buffers
        .get(bid.0 as usize)
        .ok_or_else(|| format!("IR verify ({}): invalid BufId({})", f.name, bid.0))?;
    match f.kind {
        FnKind::Pure => {
            return Err(format!(
                "IR verify ({}): @pure fn cannot access buffer '{}'",
                f.name, meta.name
            ));
        }
        FnKind::Observe => {
            if is_write && meta.segment == BufferSegment::State {
                return Err(format!(
                    "IR verify ({}): @observe fn cannot write state buffer '{}'",
                    f.name, meta.name
                ));
            }
            if meta.segment == BufferSegment::Eval {
                return Err(format!(
                    "IR verify ({}): @observe fn cannot touch eval buffer '{}'",
                    f.name, meta.name
                ));
            }
        }
        FnKind::Step => {
            if is_write && meta.segment == BufferSegment::Output {
                return Err(format!(
                    "IR verify ({}): @step fn cannot write output buffer '{}'",
                    f.name, meta.name
                ));
            }
            if meta.segment == BufferSegment::Eval {
                return Err(format!(
                    "IR verify ({}): @step fn cannot touch eval buffer '{}'",
                    f.name, meta.name
                ));
            }
        }
        FnKind::Eval => {
            if is_write && matches!(meta.segment, BufferSegment::State | BufferSegment::Output) {
                return Err(format!(
                    "IR verify ({}): @eval fn cannot write {:?} buffer '{}'",
                    f.name, meta.segment, meta.name
                ));
            }
        }
        _ => {}
    }
    if is_write && meta.segment == BufferSegment::Input {
        return Err(format!("IR verify ({}): cannot write input buffer '{}'", f.name, meta.name));
    }
    Ok(())
}

fn verify_block(
    m: &IrModule,
    f: &IrFunc,
    fi: usize,
    blk: &IrBlock,
    defined: &mut HashSet<ValId>,
) -> Result<(), String> {
    for op in &blk.ops {
        match op {
            IrOp::ConstI32(d, _) => define_val(f, *d, Ty::I32, defined)?,
            IrOp::ConstI64(d, _) => define_val(f, *d, Ty::I64, defined)?,
            IrOp::ConstV128(d, _) => define_val(f, *d, Ty::V128, defined)?,
            IrOp::SlotGet(d, s) => {
                let st = *f
                    .slots
                    .get(s.0 as usize)
                    .ok_or_else(|| format!("IR verify ({}): invalid SlotId({})", f.name, s.0))?;
                define_val(f, *d, st, defined)?;
            }
            IrOp::SlotSet(s, v) => {
                let st = *f
                    .slots
                    .get(s.0 as usize)
                    .ok_or_else(|| format!("IR verify ({}): invalid SlotId({})", f.name, s.0))?;
                let vt = check_val(f, *v, defined)?;
                if vt != st {
                    return Err(format!("IR verify ({}): SlotSet type {:?} != {:?}", f.name, vt, st));
                }
            }
            IrOp::Unary(d, _, a) => {
                if check_val(f, *a, defined)? == Ty::Void {
                    return Err(format!("IR verify ({}): unary operand cannot be Void", f.name));
                }
                let dt = f.vals.get(d.0 as usize).copied().unwrap_or(Ty::Void);
                if dt == Ty::Void {
                    return Err(format!("IR verify ({}): unary result cannot be Void", f.name));
                }
                define_val(f, *d, dt, defined)?;
            }
            IrOp::Binary(d, _, a, b) => {
                if check_val(f, *a, defined)? == Ty::Void || check_val(f, *b, defined)? == Ty::Void {
                    return Err(format!("IR verify ({}): binary operands cannot be Void", f.name));
                }
                let dt = f.vals.get(d.0 as usize).copied().unwrap_or(Ty::Void);
                if dt == Ty::Void {
                    return Err(format!("IR verify ({}): binary result cannot be Void", f.name));
                }
                define_val(f, *d, dt, defined)?;
            }
            IrOp::QMul { dst, a, b, frac_bits } => {
                if *frac_bits > 31 {
                    return Err(format!("IR verify ({}): qmul shift {} > 31", f.name, frac_bits));
                }
                if check_val(f, *a, defined)? != Ty::I32 || check_val(f, *b, defined)? != Ty::I32 {
                    return Err(format!("IR verify ({}): qmul operands must be I32", f.name));
                }
                define_val(f, *dst, Ty::I32, defined)?;
            }
            IrOp::Select { dst, cond, t_val, f_val } => {
                check_val(f, *cond, defined)?;
                let tt = check_val(f, *t_val, defined)?;
                let ft = check_val(f, *f_val, defined)?;
                if tt != ft {
                    return Err(format!("IR verify ({}): select branch types {:?} != {:?}", f.name, tt, ft));
                }
                define_val(f, *dst, tt, defined)?;
            }
            IrOp::Clamp { dst, x, lo, hi } => {
                for &v in [x, lo, hi] {
                    if check_val(f, v, defined)? != Ty::I32 {
                        return Err(format!("IR verify ({}): clamp operands must be I32", f.name));
                    }
                }
                define_val(f, *dst, Ty::I32, defined)?;
            }
            IrOp::SimdLane { dst, op, vec, lane, val } => {
                if check_val(f, *vec, defined)? != Ty::V128 {
                    return Err(format!("IR verify ({}): SimdLane vec must be V128", f.name));
                }
                let max_lane: u8 = match op {
                    LaneOp::I8x16ExtractS | LaneOp::I8x16ExtractU | LaneOp::I8x16Replace => 16,
                    LaneOp::I16x8ExtractS | LaneOp::I16x8ExtractU | LaneOp::I16x8Replace => 8,
                    LaneOp::I32x4Extract | LaneOp::I32x4Replace => 4,
                    LaneOp::I64x2Extract | LaneOp::I64x2Replace => 2,
                };
                if *lane >= max_lane {
                    return Err(format!(
                        "IR verify ({}): SimdLane {:?} lane {} out of bounds (0..{})",
                        f.name, op, lane, max_lane
                    ));
                }
                let is_replace = matches!(
                    op,
                    LaneOp::I8x16Replace
                        | LaneOp::I16x8Replace
                        | LaneOp::I32x4Replace
                        | LaneOp::I64x2Replace
                );
                if is_replace != val.is_some() {
                    return Err(format!(
                        "IR verify ({}): SimdLane {:?} requires val {}",
                        f.name,
                        op,
                        if is_replace { "Some" } else { "None" }
                    ));
                }
                if let Some(v) = val {
                    check_val(f, *v, defined)?;
                }
                let dt = f.vals.get(dst.0 as usize).copied().unwrap_or(Ty::Void);
                if dt == Ty::Void {
                    return Err(format!("IR verify ({}): SimdLane result cannot be Void", f.name));
                }
                define_val(f, *dst, dt, defined)?;
            }
            IrOp::SimdShuffle { dst, a, b, lanes } => {
                if check_val(f, *a, defined)? != Ty::V128 || check_val(f, *b, defined)? != Ty::V128 {
                    return Err(format!("IR verify ({}): SimdShuffle args must be V128", f.name));
                }
                if lanes.iter().any(|&l| l >= 32) {
                    return Err(format!("IR verify ({}): SimdShuffle lane >= 32", f.name));
                }
                define_val(f, *dst, Ty::V128, defined)?;
            }
            IrOp::Fwht8 { dst, src, .. } => {
                if check_val(f, *src, defined)? != Ty::V128 {
                    return Err(format!("IR verify ({}): Fwht8 operand must be V128", f.name));
                }
                define_val(f, *dst, Ty::V128, defined)?;
            }
            IrOp::Load { dst, buf, kind, addr, .. } => {
                check_seg_access(f, m, *buf, false)?;
                if check_val(f, *addr, defined)? != Ty::I32 {
                    return Err(format!("IR verify ({}): load addr must be I32", f.name));
                }
                define_val(f, *dst, kind.val_ty(), defined)?;
            }
            IrOp::Store { buf, kind, addr, val, .. } => {
                check_seg_access(f, m, *buf, true)?;
                if check_val(f, *addr, defined)? != Ty::I32 {
                    return Err(format!("IR verify ({}): store addr must be I32", f.name));
                }
                let vt = check_val(f, *val, defined)?;
                if vt != kind.val_ty() {
                    return Err(format!("IR verify ({}): store val {:?} != {:?}", f.name, vt, kind.val_ty()));
                }
            }
            IrOp::Call { dst, callee, args } => {
                let cf = m
                    .funcs
                    .get(callee.0 as usize)
                    .ok_or_else(|| format!("IR verify ({}): invalid callee FnId({})", f.name, callee.0))?;
                if args.len() != cf.params.len() {
                    return Err(format!("IR verify ({}): call '{}' arity mismatch", f.name, cf.name));
                }
                for (&a, &pt) in args.iter().zip(cf.params.iter()) {
                    let at = check_val(f, a, defined)?;
                    if at != pt {
                        return Err(format!("IR verify ({}): call '{}' arg {:?} != {:?}", f.name, cf.name, at, pt));
                    }
                }
                match (dst, cf.ret) {
                    (Some(d), rt) => define_val(f, *d, rt, defined)?,
                    (None, Ty::Void) => {}
                    (None, rt) => {
                        return Err(format!(
                            "IR verify ({}): call to '{}' returns {:?} but has no destination",
                            f.name, cf.name, rt
                        ));
                    }
                }
            }
            IrOp::If { dst, cond, then_blk, else_blk } => {
                if check_val(f, *cond, defined)? != Ty::I32 {
                    return Err(format!("IR verify ({}): if cond must be I32", f.name));
                }
                let mut d_then = defined.clone();
                verify_block(m, f, fi, then_blk, &mut d_then)?;
                let mut d_else = defined.clone();
                verify_block(m, f, fi, else_blk, &mut d_else)?;
                if let Some(d) = dst {
                    let dt = f.vals.get(d.0 as usize).copied().unwrap_or(Ty::Void);
                    match (then_blk.result, else_blk.result) {
                        (Some(tr), Some(er)) => {
                            let tt = check_val(f, tr, &d_then)?;
                            let et = check_val(f, er, &d_else)?;
                            if tt != dt || et != dt {
                                return Err(format!(
                                    "IR verify ({}): if branch result types ({:?}, {:?}) != dst {:?}",
                                    f.name, tt, et, dt
                                ));
                            }
                        }
                        _ => {
                            return Err(format!(
                                "IR verify ({}): value-producing If missing then/else result",
                                f.name
                            ));
                        }
                    }
                    define_val(f, *d, dt, defined)?;
                }
            }
            IrOp::While { cond_blk, cond_val, body, .. } => {
                let mut d_cond = defined.clone();
                verify_block(m, f, fi, cond_blk, &mut d_cond)?;
                if check_val(f, *cond_val, &d_cond)? != Ty::I32 {
                    return Err(format!("IR verify ({}): while cond must be I32", f.name));
                }
                let mut d_body = d_cond;
                verify_block(m, f, fi, body, &mut d_body)?;
            }
            IrOp::For { iv, start, end, step, body, .. } => {
                if *step <= 0 {
                    return Err(format!("IR verify ({}): For step must be > 0", f.name));
                }
                if f.slots.get(iv.0 as usize) != Some(&Ty::I32) {
                    return Err(format!("IR verify ({}): For iv must be I32 slot", f.name));
                }
                if check_val(f, *start, defined)? != Ty::I32 || check_val(f, *end, defined)? != Ty::I32 {
                    return Err(format!("IR verify ({}): For bounds must be I32", f.name));
                }
                let mut d_body = defined.clone();
                verify_block(m, f, fi, body, &mut d_body)?;
            }
            IrOp::Break | IrOp::Trap => {}
            IrOp::Return(opt) => match opt {
                Some(v) => {
                    let vt = check_val(f, *v, defined)?;
                    if vt != f.ret {
                        return Err(format!("IR verify ({}): return {:?} != {:?}", f.name, vt, f.ret));
                    }
                }
                None if f.ret != Ty::Void => {
                    return Err(format!(
                        "IR verify ({}): return without value in {:?} function",
                        f.name, f.ret
                    ));
                }
                None => {}
            },
        }
    }
    if let Some(r) = blk.result {
        check_val(f, r, defined)?;
    }
    Ok(())
}

// ============================================================================
// 2. Static WCET (Worst-Case Execution Time) Analysis
// ============================================================================

/// Returns `Some(max_ops)` if `fn_id` is provably total (no `While`, no recursion,
/// constant-bounded `For` loops), or `None` if unbounded.
pub fn compute_wcet(m: &IrModule, fn_id: FnId) -> Option<u64> {
    let mut visiting = HashSet::new();
    let mut memo = HashMap::new();
    wcet_fn(m, fn_id, &mut visiting, &mut memo)
}

fn wcet_fn(
    m: &IrModule,
    fn_id: FnId,
    visiting: &mut HashSet<FnId>,
    memo: &mut HashMap<FnId, Option<u64>>,
) -> Option<u64> {
    if let Some(&cached) = memo.get(&fn_id) {
        return cached;
    }
    if !visiting.insert(fn_id) {
        return None; // recursion
    }
    let f = m.funcs.get(fn_id.0 as usize)?;
    let mut consts = HashMap::new();
    let mut slot_consts = HashMap::new();
    let res = wcet_block(m, &f.body, &mut consts, &mut slot_consts, visiting, memo);
    visiting.remove(&fn_id);
    memo.insert(fn_id, res);
    res
}

fn wcet_block(
    m: &IrModule,
    blk: &IrBlock,
    consts: &mut HashMap<ValId, i32>,
    slot_consts: &mut HashMap<SlotId, i32>,
    visiting: &mut HashSet<FnId>,
    memo: &mut HashMap<FnId, Option<u64>>,
) -> Option<u64> {
    let mut total = 0u64;
    for op in &blk.ops {
        match op {
            IrOp::ConstI32(d, c) => {
                consts.insert(*d, *c);
                total = total.saturating_add(1);
            }
            IrOp::SlotGet(d, s) => {
                if let Some(&c) = slot_consts.get(s) {
                    consts.insert(*d, c);
                }
                total = total.saturating_add(1);
            }
            IrOp::SlotSet(s, v) => {
                if let Some(&c) = consts.get(v) {
                    slot_consts.insert(*s, c);
                } else {
                    slot_consts.remove(s);
                }
                total = total.saturating_add(1);
            }
            IrOp::While { .. } => return None,
            IrOp::For { iv, start, end, step, body, .. } => {
                if *step <= 0 {
                    return None;
                }
                let s = *consts.get(start)?;
                let e = *consts.get(end)?;
                // Guard against signed `i32` wraparound when `step > 1`
                if e > s && (e as i64) > (i32::MAX as i64) - (*step as i64) + 1 {
                    return None;
                }
                let mut mutated = HashSet::new();
                collect_mutated_slots(body, &mut mutated);
                if mutated.contains(iv) {
                    return None;
                }
                let iters = if e <= s {
                    0u64
                } else {
                    (((e as i64 - s as i64) + (*step as i64) - 1) / (*step as i64)) as u64
                };
                let mut inner_slots = slot_consts.clone();
                inner_slots.remove(iv);
                for ms in &mutated {
                    inner_slots.remove(ms);
                    slot_consts.remove(ms);
                }
                let body_cost = wcet_block(m, body, consts, &mut inner_slots, visiting, memo)?;
                total = total.saturating_add(4 + iters.saturating_mul(body_cost.saturating_add(3)));
                let has_break = block_has_break(body);
                if !has_break {
                    let exit_iv = (s as i64).saturating_add((iters as i64).saturating_mul(*step as i64));
                    if exit_iv >= i32::MIN as i64 && exit_iv <= i32::MAX as i64 {
                        slot_consts.insert(*iv, exit_iv as i32);
                    } else {
                        slot_consts.remove(iv);
                    }
                } else {
                    slot_consts.remove(iv);
                }
            }
            IrOp::If { then_blk, else_blk, .. } => {
                let mut st = slot_consts.clone();
                let mut se = slot_consts.clone();
                let t = wcet_block(m, then_blk, consts, &mut st, visiting, memo)?;
                let e = wcet_block(m, else_blk, consts, &mut se, visiting, memo)?;
                slot_consts.retain(|k, v| st.get(k) == Some(v) && se.get(k) == Some(v));
                total = total.saturating_add(2 + t.max(e));
            }
            IrOp::Call { callee, .. } => {
                let c = wcet_fn(m, *callee, visiting, memo)?;
                total = total.saturating_add(2 + c);
            }
            _ => total = total.saturating_add(1),
        }
    }
    Some(total)
}

// ============================================================================
// 3. Sound Bit-Level Abstract Domain (`Tnum` + Interval Product Domain)
// ============================================================================

const TNUM_U32_MASK: u64 = 0xFFFF_FFFF;

/// Formally verified tristate bitmask abstract value (Linux eBPF `tnum`, Vishwanathan et al. 2022).
/// Invariant: `(value & mask) == 0`, with bits above 31 cleared for 32-bit `I32` values.
///   - `mask` bit == 0 => bit is statically known to equal `value` bit.
///   - `mask` bit == 1 => bit is unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tnum {
    pub value: u64,
    pub mask: u64,
}

impl Tnum {
    pub const TOP_I32: Self = Self { value: 0, mask: TNUM_U32_MASK };

    #[inline]
    pub fn const_i32(v: i32) -> Self {
        Self { value: (v as u32) as u64, mask: 0 }
    }

    #[inline]
    pub fn unknown_bits(self) -> u32 {
        (self.mask & TNUM_U32_MASK).count_ones()
    }

    #[inline]
    pub fn is_const(self) -> bool {
        (self.mask & TNUM_U32_MASK) == 0
    }

    #[inline]
    pub fn and(self, b: Self) -> Self {
        let alpha = (self.value | self.mask) & TNUM_U32_MASK;
        let beta = (b.value | b.mask) & TNUM_U32_MASK;
        let v = (self.value & b.value) & TNUM_U32_MASK;
        Self { value: v, mask: (alpha & beta) & !v }
    }

    #[inline]
    pub fn or(self, b: Self) -> Self {
        let v = (self.value | b.value) & TNUM_U32_MASK;
        let mu = (self.mask | b.mask) & TNUM_U32_MASK;
        Self { value: v, mask: mu & !v }
    }

    #[inline]
    pub fn xor(self, b: Self) -> Self {
        let v = (self.value ^ b.value) & TNUM_U32_MASK;
        let mu = (self.mask | b.mask) & TNUM_U32_MASK;
        Self { value: v & !mu, mask: mu }
    }

    #[inline]
    pub fn shl(self, shift: u32) -> Self {
        let sh = shift & 31;
        Self {
            value: (self.value << sh) & TNUM_U32_MASK,
            mask: (self.mask << sh) & TNUM_U32_MASK,
        }
    }

    #[inline]
    pub fn shr_u(self, shift: u32) -> Self {
        let sh = shift & 31;
        Self {
            value: (self.value & TNUM_U32_MASK) >> sh,
            mask: (self.mask & TNUM_U32_MASK) >> sh,
        }
    }

    #[inline]
    pub fn shr_s(self, shift: u32) -> Self {
        let sh = shift & 31;
        if sh == 0 {
            return self;
        }
        let top = TNUM_U32_MASK ^ (TNUM_U32_MASK >> sh);
        let mut val = (self.value & TNUM_U32_MASK) >> sh;
        let mut msk = (self.mask & TNUM_U32_MASK) >> sh;
        if ((self.mask >> 31) & 1) != 0 {
            msk |= top;
        } else if ((self.value >> 31) & 1) != 0 {
            val |= top;
        }
        Self { value: val & !msk, mask: msk }
    }

    /// Exact sound `tnum_add` (Vishwanathan et al. 2022), masked to 32-bit `I32`.
    #[inline]
    pub fn add(self, b: Self) -> Self {
        let sm = self.mask.wrapping_add(b.mask);
        let sv = self.value.wrapping_add(b.value);
        let sigma = sm.wrapping_add(sv);
        let chi = sigma ^ sv;
        let mu = (chi | self.mask | b.mask) & TNUM_U32_MASK;
        Self { value: (sv & !mu) & TNUM_U32_MASK, mask: mu }
    }

    /// Exact sound `tnum_sub` (Linux `kernel/bpf/tnum.c`), masked to 32-bit `I32`.
    #[inline]
    pub fn sub(self, b: Self) -> Self {
        let dv = self.value.wrapping_sub(b.value);
        let alpha = dv.wrapping_add(self.mask);
        let beta = dv.wrapping_sub(b.mask);
        let chi = alpha ^ beta;
        let mu = (chi | self.mask | b.mask) & TNUM_U32_MASK;
        Self { value: (dv & !mu) & TNUM_U32_MASK, mask: mu }
    }

    #[inline]
    pub fn join(self, b: Self) -> Self {
        let diff = (self.value ^ b.value) & TNUM_U32_MASK;
        let mu = (self.mask | b.mask | diff) & TNUM_U32_MASK;
        Self { value: (self.value & !mu) & TNUM_U32_MASK, mask: mu }
    }

    pub fn from_interval(iv: Interval) -> Self {
        if iv.lo == iv.hi {
            return Self::const_i32(iv.lo as i32);
        }
        if iv.lo >= 0 && iv.hi <= i32::MAX as i64 {
            let hi = iv.hi as u64;
            let lo = iv.lo as u64;
            let diff = hi ^ lo;
            let vary_mask = if diff == 0 {
                0
            } else {
                (1u64 << (64 - diff.leading_zeros())) - 1
            };
            let mu = vary_mask & TNUM_U32_MASK;
            Self { value: (lo & !mu) & TNUM_U32_MASK, mask: mu }
        } else {
            Self::TOP_I32
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval {
    pub lo: i64,
    pub hi: i64,
}

impl Interval {
    pub const TOP_I32: Self = Self { lo: i32::MIN as i64, hi: i32::MAX as i64 };

    pub fn exact(v: i64) -> Self {
        Self { lo: v, hi: v }
    }

    pub fn join(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    pub fn in_range(self, min_lo: i64, max_hi: i64) -> bool {
        self.lo >= min_lo && self.hi <= max_hi
    }
}

/// Reduced product abstract state `(tnum, interval)` for `I32` SSA values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbsVal {
    pub tnum: Tnum,
    pub iv: Interval,
}

impl AbsVal {
    pub const TOP: Self = Self { tnum: Tnum::TOP_I32, iv: Interval::TOP_I32 };

    pub fn exact(v: i32) -> Self {
        Self {
            tnum: Tnum::const_i32(v),
            iv: Interval::exact(v as i64),
        }
    }

    pub fn reduce(mut tnum: Tnum, mut iv: Interval) -> Self {
        iv.lo = iv.lo.max(i32::MIN as i64);
        iv.hi = iv.hi.min(i32::MAX as i64);
        if iv.lo > iv.hi {
            iv = Interval::TOP_I32;
        }
        if iv.lo == iv.hi {
            tnum = Tnum::const_i32(iv.lo as i32);
        } else if iv.lo >= 0 {
            let t_iv = Tnum::from_interval(iv);
            let new_mask = tnum.mask & t_iv.mask;
            let new_val = (tnum.value | t_iv.value) & !new_mask;
            tnum = Tnum { value: new_val & TNUM_U32_MASK, mask: new_mask & TNUM_U32_MASK };
        }
        if tnum.is_const() {
            let c = (tnum.value as u32) as i32 as i64;
            iv = Interval::exact(c);
        } else if (tnum.mask & 0x8000_0000) == 0 {
            if (tnum.value & 0x8000_0000) == 0 {
                let t_lo = tnum.value as i64;
                let t_hi = (tnum.value | tnum.mask) as i64;
                if t_lo <= iv.hi && t_hi >= iv.lo {
                    iv.lo = iv.lo.max(t_lo);
                    iv.hi = iv.hi.min(t_hi);
                }
            } else {
                let t_lo = ((tnum.value as u32) as i32) as i64;
                let t_hi = (((tnum.value | tnum.mask) as u32) as i32) as i64;
                if t_lo <= iv.hi && t_hi >= iv.lo {
                    iv.lo = iv.lo.max(t_lo);
                    iv.hi = iv.hi.min(t_hi);
                }
            }
        }
        Self { tnum, iv }
    }

    pub fn join(self, other: Self) -> Self {
        Self::reduce(self.tnum.join(other.tnum), self.iv.join(other.iv))
    }
}

/// Computes the sound fused `(Tnum, Interval)` reduced-product analysis for all `I32` values in `f`.
pub fn analyze_tnum_intervals(f: &IrFunc) -> HashMap<ValId, AbsVal> {
    let mut vals = HashMap::new();
    let mut slots = HashMap::new();
    analyze_block_abs(f, &f.body, &mut vals, &mut slots);
    vals
}

/// Computes sound conservative signed intervals `[lo, hi]` for `I32` values in `f`,
/// backed by the fused `(Tnum, Interval)` reduced-product domain.
pub fn analyze_intervals(f: &IrFunc) -> HashMap<ValId, Interval> {
    analyze_tnum_intervals(f)
        .into_iter()
        .filter(|(_, a)| a.iv != Interval::TOP_I32)
        .map(|(k, a)| (k, a.iv))
        .collect()
}

fn block_has_break(blk: &IrBlock) -> bool {
    for op in &blk.ops {
        match op {
            IrOp::Break => return true,
            IrOp::If { then_blk, else_blk, .. } => {
                if block_has_break(then_blk) || block_has_break(else_blk) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn analyze_block_abs(
    f: &IrFunc,
    blk: &IrBlock,
    vals: &mut HashMap<ValId, AbsVal>,
    slots: &mut HashMap<SlotId, AbsVal>,
) {
    for op in &blk.ops {
        match op {
            IrOp::ConstI32(d, c) => {
                vals.insert(*d, AbsVal::exact(*c));
            }
            IrOp::SlotGet(d, s) => {
                if f.val_ty(*d) == Ty::I32 {
                    if let Some(&av) = slots.get(s) {
                        vals.insert(*d, av);
                    }
                }
            }
            IrOp::SlotSet(s, v) => {
                if f.slots.get(s.0 as usize) == Some(&Ty::I32) {
                    if let Some(&av) = vals.get(v) {
                        slots.insert(*s, av);
                    } else {
                        slots.remove(s);
                    }
                } else {
                    slots.remove(s);
                }
            }
            IrOp::Unary(d, uop, a) => {
                if f.val_ty(*d) != Ty::I32 || f.val_ty(*a) != Ty::I32 {
                    continue;
                }
                let aa = vals.get(a).copied().unwrap_or(AbsVal::TOP);
                let res = match uop {
                    UnOp::Neg => {
                        let t = Tnum::const_i32(0).sub(aa.tnum);
                        let iv = if aa.iv.lo > i32::MIN as i64 {
                            Interval { lo: -aa.iv.hi, hi: -aa.iv.lo }
                        } else {
                            Interval::TOP_I32
                        };
                        Some(AbsVal::reduce(t, iv))
                    }
                    UnOp::Abs => {
                        let iv = if aa.iv.lo > i32::MIN as i64 {
                            if aa.iv.lo >= 0 {
                                aa.iv
                            } else if aa.iv.hi <= 0 {
                                Interval { lo: -aa.iv.hi, hi: -aa.iv.lo }
                            } else {
                                Interval { lo: 0, hi: aa.iv.hi.max(-aa.iv.lo) }
                            }
                        } else {
                            Interval::TOP_I32
                        };
                        Some(AbsVal::reduce(Tnum::TOP_I32, iv))
                    }
                    UnOp::Clz | UnOp::Ctz | UnOp::Popcnt => {
                        Some(AbsVal::reduce(Tnum::TOP_I32, Interval { lo: 0, hi: 32 }))
                    }
                    _ => None,
                };
                if let Some(av) = res {
                    vals.insert(*d, av);
                }
            }
            IrOp::Binary(d, bop, a, b) => {
                if f.val_ty(*d) != Ty::I32 || f.val_ty(*a) != Ty::I32 || f.val_ty(*b) != Ty::I32 {
                    continue;
                }
                let aa = vals.get(a).copied().unwrap_or(AbsVal::TOP);
                let ab = vals.get(b).copied().unwrap_or(AbsVal::TOP);
                let res = match bop {
                    IrBinOp::Add => {
                        let t = aa.tnum.add(ab.tnum);
                        let lo = aa.iv.lo.saturating_add(ab.iv.lo);
                        let hi = aa.iv.hi.saturating_add(ab.iv.hi);
                        let iv = if lo >= i32::MIN as i64 && hi <= i32::MAX as i64 {
                            Interval { lo, hi }
                        } else {
                            Interval::TOP_I32
                        };
                        Some(AbsVal::reduce(t, iv))
                    }
                    IrBinOp::Sub => {
                        let t = aa.tnum.sub(ab.tnum);
                        let lo = aa.iv.lo.saturating_sub(ab.iv.hi);
                        let hi = aa.iv.hi.saturating_sub(ab.iv.lo);
                        let iv = if lo >= i32::MIN as i64 && hi <= i32::MAX as i64 {
                            Interval { lo, hi }
                        } else {
                            Interval::TOP_I32
                        };
                        Some(AbsVal::reduce(t, iv))
                    }
                    IrBinOp::SatAdd => {
                        let lo = (aa.iv.lo.saturating_add(ab.iv.lo)).clamp(i32::MIN as i64, i32::MAX as i64);
                        let hi = (aa.iv.hi.saturating_add(ab.iv.hi)).clamp(i32::MIN as i64, i32::MAX as i64);
                        let no_wrap = aa.iv.lo.saturating_add(ab.iv.lo) >= i32::MIN as i64
                            && aa.iv.hi.saturating_add(ab.iv.hi) <= i32::MAX as i64;
                        let t = if no_wrap { aa.tnum.add(ab.tnum) } else { Tnum::TOP_I32 };
                        Some(AbsVal::reduce(t, Interval { lo, hi }))
                    }
                    IrBinOp::SatSub => {
                        let lo = (aa.iv.lo.saturating_sub(ab.iv.hi)).clamp(i32::MIN as i64, i32::MAX as i64);
                        let hi = (aa.iv.hi.saturating_sub(ab.iv.lo)).clamp(i32::MIN as i64, i32::MAX as i64);
                        let no_wrap = aa.iv.lo.saturating_sub(ab.iv.hi) >= i32::MIN as i64
                            && aa.iv.hi.saturating_sub(ab.iv.lo) <= i32::MAX as i64;
                        let t = if no_wrap { aa.tnum.sub(ab.tnum) } else { Tnum::TOP_I32 };
                        Some(AbsVal::reduce(t, Interval { lo, hi }))
                    }
                    IrBinOp::And => {
                        let t = aa.tnum.and(ab.tnum);
                        let iv = if ab.iv.lo == ab.iv.hi && ab.iv.lo >= 0 {
                            Interval { lo: 0, hi: ab.iv.lo }
                        } else if aa.iv.lo == aa.iv.hi && aa.iv.lo >= 0 {
                            Interval { lo: 0, hi: aa.iv.lo }
                        } else {
                            Interval::TOP_I32
                        };
                        Some(AbsVal::reduce(t, iv))
                    }
                    IrBinOp::Or => {
                        let t = aa.tnum.or(ab.tnum);
                        Some(AbsVal::reduce(t, Interval::TOP_I32))
                    }
                    IrBinOp::Xor => {
                        let t = aa.tnum.xor(ab.tnum);
                        Some(AbsVal::reduce(t, Interval::TOP_I32))
                    }
                    IrBinOp::Shl if ab.iv.lo == ab.iv.hi && (0..32).contains(&ab.iv.lo) => {
                        let sh = ab.iv.lo as u32;
                        let t = aa.tnum.shl(sh);
                        let iv = if sh <= 16 {
                            let lo = aa.iv.lo << sh;
                            let hi = aa.iv.hi << sh;
                            if lo >= i32::MIN as i64 && hi <= i32::MAX as i64 {
                                Interval { lo, hi }
                            } else {
                                Interval::TOP_I32
                            }
                        } else {
                            Interval::TOP_I32
                        };
                        Some(AbsVal::reduce(t, iv))
                    }
                    IrBinOp::ShrS if ab.iv.lo == ab.iv.hi && (0..32).contains(&ab.iv.lo) => {
                        let sh = ab.iv.lo as u32;
                        let t = aa.tnum.shr_s(sh);
                        let iv = Interval { lo: aa.iv.lo >> sh, hi: aa.iv.hi >> sh };
                        Some(AbsVal::reduce(t, iv))
                    }
                    IrBinOp::ShrU if ab.iv.lo == ab.iv.hi && (0..32).contains(&ab.iv.lo) => {
                        let sh = ab.iv.lo as u32;
                        let t = aa.tnum.shr_u(sh);
                        let iv = if aa.iv.lo >= 0 {
                            Interval { lo: aa.iv.lo >> sh, hi: aa.iv.hi >> sh }
                        } else {
                            Interval::TOP_I32
                        };
                        Some(AbsVal::reduce(t, iv))
                    }
                    IrBinOp::MinS => {
                        let iv = Interval { lo: aa.iv.lo.min(ab.iv.lo), hi: aa.iv.hi.min(ab.iv.hi) };
                        Some(AbsVal::reduce(aa.tnum.join(ab.tnum), iv))
                    }
                    IrBinOp::MaxS => {
                        let iv = Interval { lo: aa.iv.lo.max(ab.iv.lo), hi: aa.iv.hi.max(ab.iv.hi) };
                        Some(AbsVal::reduce(aa.tnum.join(ab.tnum), iv))
                    }
                    IrBinOp::Eq
                    | IrBinOp::Ne
                    | IrBinOp::LtS
                    | IrBinOp::LeS
                    | IrBinOp::GtS
                    | IrBinOp::GeS
                    | IrBinOp::LtU
                    | IrBinOp::LeU
                    | IrBinOp::GtU
                    | IrBinOp::GeU => {
                        Some(AbsVal::reduce(Tnum { value: 0, mask: 1 }, Interval { lo: 0, hi: 1 }))
                    }
                    IrBinOp::Mul => {
                        let c1 = aa.iv.lo.saturating_mul(ab.iv.lo);
                        let c2 = aa.iv.lo.saturating_mul(ab.iv.hi);
                        let c3 = aa.iv.hi.saturating_mul(ab.iv.lo);
                        let c4 = aa.iv.hi.saturating_mul(ab.iv.hi);
                        let lo = c1.min(c2).min(c3).min(c4);
                        let hi = c1.max(c2).max(c3).max(c4);
                        if lo >= i32::MIN as i64 && hi <= i32::MAX as i64 {
                            Some(AbsVal::reduce(Tnum::TOP_I32, Interval { lo, hi }))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(av) = res {
                    vals.insert(*d, av);
                }
            }
            IrOp::QMul { dst, a, b, frac_bits } => {
                if let (Some(&aa), Some(&ab)) = (vals.get(a), vals.get(b)) {
                    let c1 = (aa.iv.lo.saturating_mul(ab.iv.lo)) >> frac_bits;
                    let c2 = (aa.iv.lo.saturating_mul(ab.iv.hi)) >> frac_bits;
                    let c3 = (aa.iv.hi.saturating_mul(ab.iv.lo)) >> frac_bits;
                    let c4 = (aa.iv.hi.saturating_mul(ab.iv.hi)) >> frac_bits;
                    let lo = c1.min(c2).min(c3).min(c4);
                    let hi = c1.max(c2).max(c3).max(c4);
                    if lo >= i32::MIN as i64 && hi <= i32::MAX as i64 {
                        vals.insert(*dst, AbsVal::reduce(Tnum::TOP_I32, Interval { lo, hi }));
                    }
                }
            }
            IrOp::Clamp { dst, x, lo, hi } => {
                let ilo = vals.get(lo).map(|a| a.iv).unwrap_or(Interval::TOP_I32);
                let ihi = vals.get(hi).map(|a| a.iv).unwrap_or(Interval::TOP_I32);
                let ix = vals.get(x).map(|a| a.iv).unwrap_or(Interval::TOP_I32);
                // Exact monotone bounds for `min(max(x, lo), hi)` across intervals:
                let out_lo = ix.lo.max(ilo.lo).min(ihi.lo);
                let out_hi = ix.hi.max(ilo.hi).min(ihi.hi);
                if out_lo <= out_hi {
                    vals.insert(*dst, AbsVal::reduce(Tnum::TOP_I32, Interval { lo: out_lo, hi: out_hi }));
                }
            }
            IrOp::Select { dst, t_val, f_val, .. } => {
                if f.val_ty(*dst) == Ty::I32 {
                    if let (Some(&at), Some(&af)) = (vals.get(t_val), vals.get(f_val)) {
                        vals.insert(*dst, at.join(af));
                    }
                }
            }
            IrOp::Load { dst, kind, .. } => match kind {
                MemKind::U8 => {
                    vals.insert(*dst, AbsVal::reduce(Tnum { value: 0, mask: 0xFF }, Interval { lo: 0, hi: 255 }));
                }
                MemKind::U16 => {
                    vals.insert(*dst, AbsVal::reduce(Tnum { value: 0, mask: 0xFFFF }, Interval { lo: 0, hi: 65535 }));
                }
                _ => {}
            },
            IrOp::SimdLane { dst, op, .. } => match op {
                LaneOp::I8x16ExtractS => {
                    vals.insert(*dst, AbsVal::reduce(Tnum::TOP_I32, Interval { lo: -128, hi: 127 }));
                }
                LaneOp::I8x16ExtractU => {
                    vals.insert(*dst, AbsVal::reduce(Tnum { value: 0, mask: 0xFF }, Interval { lo: 0, hi: 255 }));
                }
                LaneOp::I16x8ExtractS => {
                    vals.insert(*dst, AbsVal::reduce(Tnum::TOP_I32, Interval { lo: -32768, hi: 32767 }));
                }
                LaneOp::I16x8ExtractU => {
                    vals.insert(*dst, AbsVal::reduce(Tnum { value: 0, mask: 0xFFFF }, Interval { lo: 0, hi: 65535 }));
                }
                _ => {}
            },
            IrOp::For { iv, start, end, step, body, .. } => {
                let mut mutated = HashSet::new();
                collect_mutated_slots(body, &mut mutated);
                for s in &mutated {
                    slots.remove(s);
                }
                if !mutated.contains(iv) && *step > 0 {
                    if let (Some(&is), Some(&ie)) = (vals.get(start), vals.get(end)) {
                        // Guard against signed `i32` wraparound when `step > 1`
                        let no_wrap = ie.iv.hi <= (i32::MAX as i64) - (*step as i64) + 1;
                        if no_wrap && is.iv.lo <= ie.iv.hi.saturating_sub(1) {
                            let iv_range = Interval { lo: is.iv.lo, hi: ie.iv.hi - 1 };
                            slots.insert(*iv, AbsVal::reduce(Tnum::TOP_I32, iv_range));
                        }
                    }
                }
                analyze_block_abs(f, body, vals, slots);
                slots.remove(iv);
                for s in mutated {
                    slots.remove(&s);
                }
            }
            IrOp::While { cond_blk, body, .. } => {
                let mut mutated = HashSet::new();
                collect_mutated_slots(cond_blk, &mut mutated);
                collect_mutated_slots(body, &mut mutated);
                for s in &mutated {
                    slots.remove(s);
                }
                analyze_block_abs(f, cond_blk, vals, slots);
                analyze_block_abs(f, body, vals, slots);
                for s in mutated {
                    slots.remove(&s);
                }
            }
            IrOp::If { dst, then_blk, else_blk, .. } => {
                let mut st = slots.clone();
                let mut se = slots.clone();
                analyze_block_abs(f, then_blk, vals, &mut st);
                analyze_block_abs(f, else_blk, vals, &mut se);
                let keys: Vec<SlotId> = st.keys().chain(se.keys()).copied().collect();
                slots.clear();
                for k in keys {
                    if let (Some(&a), Some(&b)) = (st.get(&k), se.get(&k)) {
                        slots.insert(k, a.join(b));
                    }
                }
                if let Some(d) = dst {
                    if let (Some(tr), Some(er)) = (then_blk.result, else_blk.result) {
                        if let (Some(&a), Some(&b)) = (vals.get(&tr), vals.get(&er)) {
                            vals.insert(*d, a.join(b));
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

pub fn collect_mutated_slots(blk: &IrBlock, out: &mut HashSet<SlotId>) {
    for op in &blk.ops {
        match op {
            IrOp::SlotSet(s, _) => {
                out.insert(*s);
            }
            IrOp::If { then_blk, else_blk, .. } => {
                collect_mutated_slots(then_blk, out);
                collect_mutated_slots(else_blk, out);
            }
            IrOp::While { cond_blk, body, .. } => {
                collect_mutated_slots(cond_blk, out);
                collect_mutated_slots(body, out);
            }
            IrOp::For { iv, body, .. } => {
                out.insert(*iv);
                collect_mutated_slots(body, out);
            }
            _ => {}
        }
    }
}

// ============================================================================
// 4. Tier-0 Reference IR Interpreter (Three-Way Oracle + Zero-JIT Execution)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtVal {
    I32(i32),
    I64(i64),
    V128(i128),
    Void,
}

impl RtVal {
    pub fn as_i32(self) -> i32 {
        match self {
            RtVal::I32(v) => v,
            _ => panic!("expected I32"),
        }
    }
    pub fn as_i64(self) -> i64 {
        match self {
            RtVal::I64(v) => v,
            _ => panic!("expected I64"),
        }
    }
    pub fn as_v128(self) -> i128 {
        match self {
            RtVal::V128(v) => v,
            _ => panic!("expected V128"),
        }
    }
}

enum Flow {
    Normal(RtVal),
    Break,
    Return(RtVal),
}

pub struct Interpreter {
    pub mem: Vec<u8>,
    /// Optional execution step budget (`Some(n)` enforces bounded termination, e.g. in `comptime`).
    pub fuel: Option<usize>,
    call_depth: usize,
}

const INTERP_MAX_CALL_DEPTH: usize = 128;

impl Interpreter {
    pub fn new(m: &IrModule) -> Self {
        let pages = m.memory_pages.unwrap_or(0) as usize;
        Self { mem: vec![0u8; pages * 65536], fuel: None, call_depth: 0 }
    }

    pub fn new_with_fuel(m: &IrModule, fuel: usize) -> Self {
        let pages = m.memory_pages.unwrap_or(0) as usize;
        Self { mem: vec![0u8; pages * 65536], fuel: Some(fuel), call_depth: 0 }
    }

    pub fn call(&mut self, m: &IrModule, name: &str, args: &[RtVal]) -> Result<RtVal, String> {
        let fid = m
            .fn_by_name(name)
            .ok_or_else(|| format!("IR interp: unknown function '{name}'"))?;
        self.eval_fn(m, fid, args)
    }

    fn eval_fn(&mut self, m: &IrModule, fid: FnId, args: &[RtVal]) -> Result<RtVal, String> {
        if self.call_depth >= INTERP_MAX_CALL_DEPTH {
            return Err("IR interp: call stack depth exceeded (unbounded recursion)".into());
        }
        let f = &m.funcs[fid.0 as usize];
        if args.len() != f.params.len() {
            return Err(format!(
                "IR interp: function '{}' expects {} args, got {}",
                f.name,
                f.params.len(),
                args.len()
            ));
        }
        self.call_depth += 1;
        let mut slots = vec![RtVal::Void; f.slots.len()];
        for (i, &ty) in f.slots.iter().enumerate() {
            slots[i] = match ty {
                Ty::I32 => RtVal::I32(0),
                Ty::I64 => RtVal::I64(0),
                Ty::V128 => RtVal::V128(0),
                Ty::Void => RtVal::Void,
            };
        }
        for (i, &a) in args.iter().enumerate() {
            slots[i] = a;
        }
        let mut vals = vec![RtVal::Void; f.vals.len()];
        let res = self.eval_block(m, &f.body, &mut slots, &mut vals);
        self.call_depth -= 1;
        match res? {
            Flow::Normal(v) | Flow::Return(v) => Ok(v),
            Flow::Break => Err("IR interp: uncaught break".into()),
        }
    }

    #[inline]
    fn burn_fuel(&mut self) -> Result<(), String> {
        if let Some(ref mut f) = self.fuel {
            if *f == 0 {
                return Err("IR interp: fuel exhausted (non-terminating comptime or loop)".into());
            }
            *f -= 1;
        }
        Ok(())
    }

    fn eval_block(
        &mut self,
        m: &IrModule,
        blk: &IrBlock,
        slots: &mut [RtVal],
        vals: &mut [RtVal],
    ) -> Result<Flow, String> {
        for op in &blk.ops {
            self.burn_fuel()?;
            match op {
                IrOp::ConstI32(d, c) => vals[d.0 as usize] = RtVal::I32(*c),
                IrOp::ConstI64(d, c) => vals[d.0 as usize] = RtVal::I64(*c),
                IrOp::ConstV128(d, c) => vals[d.0 as usize] = RtVal::V128(*c),
                IrOp::SlotGet(d, s) => vals[d.0 as usize] = slots[s.0 as usize],
                IrOp::SlotSet(s, v) => slots[s.0 as usize] = vals[v.0 as usize],
                IrOp::Unary(d, uop, a) => {
                    vals[d.0 as usize] = eval_unary(*uop, vals[a.0 as usize]);
                }
                IrOp::Binary(d, bop, a, b) => {
                    vals[d.0 as usize] = eval_binary(*bop, vals[a.0 as usize], vals[b.0 as usize]);
                }
                IrOp::QMul { dst, a, b, frac_bits } => {
                    let va = vals[a.0 as usize].as_i32() as i64;
                    let vb = vals[b.0 as usize].as_i32() as i64;
                    vals[dst.0 as usize] = RtVal::I32(((va.wrapping_mul(vb)) >> *frac_bits) as i32);
                }
                IrOp::Select { dst, cond, t_val, f_val } => {
                    let c = vals[cond.0 as usize];
                    let tv = vals[t_val.0 as usize];
                    let fv = vals[f_val.0 as usize];
                    vals[dst.0 as usize] = match c {
                        RtVal::I32(k) => if k != 0 { tv } else { fv },
                        RtVal::V128(mask) => {
                            RtVal::V128((tv.as_v128() & mask) | (fv.as_v128() & !mask))
                        }
                        _ => return Err("IR interp: invalid select cond".into()),
                    };
                }
                IrOp::Clamp { dst, x, lo, hi } => {
                    let xv = vals[x.0 as usize].as_i32();
                    let lv = vals[lo.0 as usize].as_i32();
                    let hv = vals[hi.0 as usize].as_i32();
                    vals[dst.0 as usize] = RtVal::I32(xv.max(lv).min(hv));
                }
                IrOp::SimdLane { dst, op, vec, lane, val } => {
                    vals[dst.0 as usize] = eval_lane(*op, vals[vec.0 as usize].as_v128(), *lane, val.map(|v| vals[v.0 as usize]));
                }
                IrOp::SimdShuffle { dst, a, b, lanes } => {
                    let ba = vals[a.0 as usize].as_v128().to_le_bytes();
                    let bb = vals[b.0 as usize].as_v128().to_le_bytes();
                    let mut out = [0u8; 16];
                    for (i, &l) in lanes.iter().enumerate() {
                        out[i] = if l < 16 { ba[l as usize] } else { bb[(l - 16) as usize] };
                    }
                    vals[dst.0 as usize] = RtVal::V128(i128::from_le_bytes(out));
                }
                IrOp::Fwht8 { dst, src, checked } => {
                    let v = eval_fwht8_v128(vals[src.0 as usize].as_v128(), *checked)?;
                    vals[dst.0 as usize] = RtVal::V128(v);
                }
                IrOp::Load { dst, kind, addr, offset, .. } => {
                    let ea = (vals[addr.0 as usize].as_i32() as u32 as usize)
                        .checked_add(*offset as usize)
                        .ok_or_else(|| "IR interp: load address overflow".to_string())?;
                    vals[dst.0 as usize] = self.mem_load(*kind, ea)?;
                }
                IrOp::Store { kind, addr, offset, val, .. } => {
                    let ea = (vals[addr.0 as usize].as_i32() as u32 as usize)
                        .checked_add(*offset as usize)
                        .ok_or_else(|| "IR interp: store address overflow".to_string())?;
                    self.mem_store(*kind, ea, vals[val.0 as usize])?;
                }
                IrOp::Call { dst, callee, args } => {
                    let avals: Vec<RtVal> = args.iter().map(|v| vals[v.0 as usize]).collect();
                    let r = self.eval_fn(m, *callee, &avals)?;
                    if let Some(d) = dst {
                        vals[d.0 as usize] = r;
                    }
                }
                IrOp::If { dst, cond, then_blk, else_blk } => {
                    let branch = if vals[cond.0 as usize].as_i32() != 0 {
                        then_blk
                    } else {
                        else_blk
                    };
                    match self.eval_block(m, branch, slots, vals)? {
                        Flow::Normal(v) => {
                            if let Some(d) = dst {
                                vals[d.0 as usize] = v;
                            }
                        }
                        other => return Ok(other),
                    }
                }
                IrOp::While { cond_blk, cond_val, body, .. } => loop {
                    self.burn_fuel()?;
                    match self.eval_block(m, cond_blk, slots, vals)? {
                        Flow::Normal(_) => {}
                        Flow::Break => break,
                        Flow::Return(v) => return Ok(Flow::Return(v)),
                    }
                    if vals[cond_val.0 as usize].as_i32() == 0 {
                        break;
                    }
                    match self.eval_block(m, body, slots, vals)? {
                        Flow::Normal(_) => {}
                        Flow::Break => break,
                        Flow::Return(v) => return Ok(Flow::Return(v)),
                    }
                },
                IrOp::For { iv, start, end, step, body, .. } => {
                    slots[iv.0 as usize] = RtVal::I32(vals[start.0 as usize].as_i32());
                    let lim = vals[end.0 as usize].as_i32();
                    while slots[iv.0 as usize].as_i32() < lim {
                        self.burn_fuel()?;
                        match self.eval_block(m, body, slots, vals)? {
                            Flow::Normal(_) => {}
                            Flow::Break => break,
                            Flow::Return(v) => return Ok(Flow::Return(v)),
                        }
                        let cur = slots[iv.0 as usize].as_i32();
                        slots[iv.0 as usize] = RtVal::I32(cur.wrapping_add(*step));
                    }
                }
                IrOp::Break => return Ok(Flow::Break),
                IrOp::Return(opt) => {
                    let v = opt.map(|id| vals[id.0 as usize]).unwrap_or(RtVal::Void);
                    return Ok(Flow::Return(v));
                }
                IrOp::Trap => return Err("wasm trap: unreachable".into()),
            }
        }
        let res = blk.result.map(|id| vals[id.0 as usize]).unwrap_or(RtVal::Void);
        Ok(Flow::Normal(res))
    }

    fn mem_load(&self, kind: MemKind, ea: usize) -> Result<RtVal, String> {
        let need = match kind {
            MemKind::U8 => 1,
            MemKind::U16 => 2,
            MemKind::I32 | MemKind::V128Load32Splat => 4,
            MemKind::I64 | MemKind::V128Load64Splat => 8,
            MemKind::V128 => 16,
        };
        if ea + need > self.mem.len() {
            return Err("IR interp: out of bounds memory load".into());
        }
        let s = &self.mem[ea..ea + need];
        Ok(match kind {
            MemKind::U8 => RtVal::I32(s[0] as i32),
            MemKind::U16 => RtVal::I32(u16::from_le_bytes([s[0], s[1]]) as i32),
            MemKind::I32 => RtVal::I32(i32::from_le_bytes(s.try_into().unwrap())),
            MemKind::I64 => RtVal::I64(i64::from_le_bytes(s.try_into().unwrap())),
            MemKind::V128 => RtVal::V128(i128::from_le_bytes(s.try_into().unwrap())),
            MemKind::V128Load32Splat => {
                let v = i32::from_le_bytes(s.try_into().unwrap());
                RtVal::V128(splat_i32x4(v))
            }
            MemKind::V128Load64Splat => {
                let v = i64::from_le_bytes(s.try_into().unwrap());
                RtVal::V128(splat_i64x2(v))
            }
        })
    }

    fn mem_store(&mut self, kind: MemKind, ea: usize, val: RtVal) -> Result<(), String> {
        let bytes: Vec<u8> = match kind {
            MemKind::U8 => vec![val.as_i32() as u8],
            MemKind::U16 => (val.as_i32() as u16).to_le_bytes().to_vec(),
            MemKind::I32 => val.as_i32().to_le_bytes().to_vec(),
            MemKind::I64 => val.as_i64().to_le_bytes().to_vec(),
            MemKind::V128 => val.as_v128().to_le_bytes().to_vec(),
            _ => return Err("IR interp: invalid store MemKind".into()),
        };
        if ea + bytes.len() > self.mem.len() {
            return Err("IR interp: out of bounds memory store".into());
        }
        self.mem[ea..ea + bytes.len()].copy_from_slice(&bytes);
        Ok(())
    }
}

fn splat_i32x4(v: i32) -> i128 {
    let b = v.to_le_bytes();
    let mut o = [0u8; 16];
    for i in 0..4 { o[i * 4..i * 4 + 4].copy_from_slice(&b); }
    i128::from_le_bytes(o)
}
fn splat_i16x8(v: i16) -> i128 {
    let b = v.to_le_bytes();
    let mut o = [0u8; 16];
    for i in 0..8 { o[i * 2..i * 2 + 2].copy_from_slice(&b); }
    i128::from_le_bytes(o)
}
fn splat_i64x2(v: i64) -> i128 {
    let b = v.to_le_bytes();
    let mut o = [0u8; 16];
    o[0..8].copy_from_slice(&b);
    o[8..16].copy_from_slice(&b);
    i128::from_le_bytes(o)
}
fn map_i32x4(a: i128, b: i128, f: impl Fn(i32, i32) -> i32) -> i128 {
    let ba = a.to_le_bytes();
    let bb = b.to_le_bytes();
    let mut o = [0u8; 16];
    for i in 0..4 {
        let xa = i32::from_le_bytes(ba[i * 4..i * 4 + 4].try_into().unwrap());
        let xb = i32::from_le_bytes(bb[i * 4..i * 4 + 4].try_into().unwrap());
        o[i * 4..i * 4 + 4].copy_from_slice(&f(xa, xb).to_le_bytes());
    }
    i128::from_le_bytes(o)
}
fn map_i16x8(a: i128, b: i128, f: impl Fn(i16, i16) -> i16) -> i128 {
    let ba = a.to_le_bytes();
    let bb = b.to_le_bytes();
    let mut o = [0u8; 16];
    for i in 0..8 {
        let xa = i16::from_le_bytes(ba[i * 2..i * 2 + 2].try_into().unwrap());
        let xb = i16::from_le_bytes(bb[i * 2..i * 2 + 2].try_into().unwrap());
        o[i * 2..i * 2 + 2].copy_from_slice(&f(xa, xb).to_le_bytes());
    }
    i128::from_le_bytes(o)
}

fn eval_unary(op: UnOp, v: RtVal) -> RtVal {
    match op {
        UnOp::Neg => match v {
            RtVal::I32(x) => RtVal::I32(x.wrapping_neg()),
            RtVal::I64(x) => RtVal::I64(x.wrapping_neg()),
            _ => unreachable!(),
        },
        UnOp::Clz => match v {
            RtVal::I32(x) => RtVal::I32(x.leading_zeros() as i32),
            RtVal::I64(x) => RtVal::I64(x.leading_zeros() as i64),
            _ => unreachable!(),
        },
        UnOp::Ctz => match v {
            RtVal::I32(x) => RtVal::I32(x.trailing_zeros() as i32),
            RtVal::I64(x) => RtVal::I64(x.trailing_zeros() as i64),
            _ => unreachable!(),
        },
        UnOp::Popcnt => match v {
            RtVal::I32(x) => RtVal::I32(x.count_ones() as i32),
            RtVal::I64(x) => RtVal::I64(x.count_ones() as i64),
            _ => unreachable!(),
        },
        UnOp::Abs => match v {
            RtVal::I32(x) => RtVal::I32(x.wrapping_abs()),
            RtVal::I64(x) => RtVal::I64(x.wrapping_abs()),
            _ => unreachable!(),
        },
        UnOp::I64ExtendI32S => RtVal::I64(v.as_i32() as i64),
        UnOp::I64ExtendI32U => RtVal::I64(v.as_i32() as u32 as i64),
        UnOp::I32WrapI64 => RtVal::I32(v.as_i64() as i32),
        UnOp::V128Not => RtVal::V128(!v.as_v128()),
        UnOp::V128AnyTrue => RtVal::I32(if v.as_v128() != 0 { 1 } else { 0 }),
        UnOp::I8x16Splat => RtVal::V128(i128::from_le_bytes([v.as_i32() as u8; 16])),
        UnOp::I16x8Splat => RtVal::V128(splat_i16x8(v.as_i32() as i16)),
        UnOp::I32x4Splat => RtVal::V128(splat_i32x4(v.as_i32())),
        UnOp::I64x2Splat => RtVal::V128(splat_i64x2(v.as_i64())),
        UnOp::I32x4Abs => RtVal::V128(map_i32x4(v.as_v128(), 0, |x, _| x.wrapping_abs())),
        UnOp::I32x4Neg => RtVal::V128(map_i32x4(v.as_v128(), 0, |x, _| x.wrapping_neg())),
        UnOp::I32x4Bitmask => {
            let b = v.as_v128().to_le_bytes();
            let mut m = 0i32;
            for i in 0..4 {
                if (b[i * 4 + 3] & 0x80) != 0 { m |= 1 << i; }
            }
            RtVal::I32(m)
        }
        UnOp::I8x16Bitmask => {
            let b = v.as_v128().to_le_bytes();
            let mut m = 0i32;
            for i in 0..16 {
                if (b[i] & 0x80) != 0 { m |= 1 << i; }
            }
            RtVal::I32(m)
        }
        UnOp::I16x8ExtendLoI8x16S | UnOp::I16x8ExtendHiI8x16S | UnOp::I16x8ExtendLoI8x16U | UnOp::I16x8ExtendHiI8x16U => {
            let b = v.as_v128().to_le_bytes();
            let off = if matches!(op, UnOp::I16x8ExtendHiI8x16S | UnOp::I16x8ExtendHiI8x16U) { 8 } else { 0 };
            let signed = matches!(op, UnOp::I16x8ExtendLoI8x16S | UnOp::I16x8ExtendHiI8x16S);
            let mut o = [0u8; 16];
            for i in 0..8 {
                let val = if signed { (b[off + i] as i8) as i16 } else { b[off + i] as i16 };
                o[i * 2..i * 2 + 2].copy_from_slice(&val.to_le_bytes());
            }
            RtVal::V128(i128::from_le_bytes(o))
        }
        UnOp::I32x4ExtendLoU16 | UnOp::I32x4ExtendHiU16 => {
            let b = v.as_v128().to_le_bytes();
            let off = if matches!(op, UnOp::I32x4ExtendHiU16) { 8 } else { 0 };
            let mut o = [0u8; 16];
            for i in 0..4 {
                let u = u16::from_le_bytes([b[off + i * 2], b[off + i * 2 + 1]]) as i32;
                o[i * 4..i * 4 + 4].copy_from_slice(&u.to_le_bytes());
            }
            RtVal::V128(i128::from_le_bytes(o))
        }
        UnOp::I32x4ExtendLoI16x8S | UnOp::I32x4ExtendHiI16x8S => {
            let b = v.as_v128().to_le_bytes();
            let off = if matches!(op, UnOp::I32x4ExtendHiI16x8S) { 8 } else { 0 };
            let mut o = [0u8; 16];
            for i in 0..4 {
                let s = i16::from_le_bytes([b[off + i * 2], b[off + i * 2 + 1]]) as i32;
                o[i * 4..i * 4 + 4].copy_from_slice(&s.to_le_bytes());
            }
            RtVal::V128(i128::from_le_bytes(o))
        }
        UnOp::I16x8ExtAddPairwiseI8x16S => {
            let b = v.as_v128().to_le_bytes();
            let mut o = [0u8; 16];
            for i in 0..8 {
                let s = (b[2 * i] as i8 as i16).wrapping_add(b[2 * i + 1] as i8 as i16);
                o[i * 2..i * 2 + 2].copy_from_slice(&s.to_le_bytes());
            }
            RtVal::V128(i128::from_le_bytes(o))
        }
        UnOp::I32x4ExtAddPairwiseI16x8S => {
            let b = v.as_v128().to_le_bytes();
            let mut o = [0u8; 16];
            for i in 0..4 {
                let a0 = i16::from_le_bytes([b[4 * i], b[4 * i + 1]]) as i32;
                let a1 = i16::from_le_bytes([b[4 * i + 2], b[4 * i + 3]]) as i32;
                o[i * 4..i * 4 + 4].copy_from_slice(&a0.wrapping_add(a1).to_le_bytes());
            }
            RtVal::V128(i128::from_le_bytes(o))
        }
    }
}

fn eval_binary(op: IrBinOp, a: RtVal, b: RtVal) -> RtVal {
    match (a, b) {
        (RtVal::I32(x), RtVal::I32(y)) => RtVal::I32(match op {
            IrBinOp::Add => x.wrapping_add(y),
            IrBinOp::Sub => x.wrapping_sub(y),
            IrBinOp::Mul => x.wrapping_mul(y),
            IrBinOp::And => x & y,
            IrBinOp::Or => x | y,
            IrBinOp::Xor => x ^ y,
            IrBinOp::Shl => x.wrapping_shl(y as u32),
            IrBinOp::ShrS => x.wrapping_shr(y as u32),
            IrBinOp::ShrU => ((x as u32).wrapping_shr(y as u32)) as i32,
            IrBinOp::Rotl => x.rotate_left(y as u32),
            IrBinOp::Rotr => x.rotate_right(y as u32),
            IrBinOp::Eq => (x == y) as i32,
            IrBinOp::Ne => (x != y) as i32,
            IrBinOp::LtS => (x < y) as i32,
            IrBinOp::LeS => (x <= y) as i32,
            IrBinOp::GtS => (x > y) as i32,
            IrBinOp::GeS => (x >= y) as i32,
            IrBinOp::LtU => ((x as u32) < (y as u32)) as i32,
            IrBinOp::LeU => ((x as u32) <= (y as u32)) as i32,
            IrBinOp::GtU => ((x as u32) > (y as u32)) as i32,
            IrBinOp::GeU => ((x as u32) >= (y as u32)) as i32,
            IrBinOp::MinS => x.min(y),
            IrBinOp::MaxS => x.max(y),
            IrBinOp::SatAdd => x.saturating_add(y),
            IrBinOp::SatSub => x.saturating_sub(y),
            _ => unreachable!("invalid i32 binop {:?}", op),
        }),
        (RtVal::I64(x), RtVal::I64(y)) => match op {
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::LtS | IrBinOp::LeS | IrBinOp::GtS | IrBinOp::GeS
            | IrBinOp::LtU | IrBinOp::LeU | IrBinOp::GtU | IrBinOp::GeU => RtVal::I32(match op {
                IrBinOp::Eq => (x == y) as i32,
                IrBinOp::Ne => (x != y) as i32,
                IrBinOp::LtS => (x < y) as i32,
                IrBinOp::LeS => (x <= y) as i32,
                IrBinOp::GtS => (x > y) as i32,
                IrBinOp::GeS => (x >= y) as i32,
                IrBinOp::LtU => ((x as u64) < (y as u64)) as i32,
                IrBinOp::LeU => ((x as u64) <= (y as u64)) as i32,
                IrBinOp::GtU => ((x as u64) > (y as u64)) as i32,
                IrBinOp::GeU => ((x as u64) >= (y as u64)) as i32,
                _ => unreachable!(),
            }),
            _ => RtVal::I64(match op {
                IrBinOp::Add => x.wrapping_add(y),
                IrBinOp::Sub => x.wrapping_sub(y),
                IrBinOp::Mul => x.wrapping_mul(y),
                IrBinOp::And => x & y,
                IrBinOp::Or => x | y,
                IrBinOp::Xor => x ^ y,
                IrBinOp::Shl => x.wrapping_shl(y as u32),
                IrBinOp::ShrS => x.wrapping_shr(y as u32),
                IrBinOp::ShrU => ((x as u64).wrapping_shr(y as u32)) as i64,
                IrBinOp::Rotl => x.rotate_left(y as u32),
                IrBinOp::Rotr => x.rotate_right(y as u32),
                IrBinOp::MinS => x.min(y),
                IrBinOp::MaxS => x.max(y),
                _ => unreachable!("invalid i64 binop {:?}", op),
            }),
        },
        (RtVal::V128(x), RtVal::I32(sh)) => RtVal::V128(match op {
            IrBinOp::I32x4Shl => map_i32x4(x, 0, |v, _| v.wrapping_shl(sh as u32)),
            IrBinOp::I32x4ShrS => map_i32x4(x, 0, |v, _| v.wrapping_shr(sh as u32)),
            IrBinOp::I32x4ShrU => map_i32x4(x, 0, |v, _| ((v as u32).wrapping_shr(sh as u32)) as i32),
            IrBinOp::I16x8Shl => map_i16x8(x, 0, |v, _| v.wrapping_shl(sh as u32)),
            IrBinOp::I16x8ShrS => map_i16x8(x, 0, |v, _| v.wrapping_shr(sh as u32)),
            IrBinOp::I16x8ShrU => map_i16x8(x, 0, |v, _| ((v as u16).wrapping_shr(sh as u32)) as i16),
            IrBinOp::I8x16ShrU => {
                let mut o = x.to_le_bytes();
                let s = (sh as u32) & 7;
                for byte in &mut o { *byte >>= s; }
                i128::from_le_bytes(o)
            }
            IrBinOp::I64x2ShrS => {
                let b = x.to_le_bytes();
                let l0 = i64::from_le_bytes(b[0..8].try_into().unwrap()).wrapping_shr(sh as u32);
                let l1 = i64::from_le_bytes(b[8..16].try_into().unwrap()).wrapping_shr(sh as u32);
                let mut o = [0u8; 16];
                o[0..8].copy_from_slice(&l0.to_le_bytes());
                o[8..16].copy_from_slice(&l1.to_le_bytes());
                i128::from_le_bytes(o)
            }
            _ => unreachable!("invalid v128-shift op {:?}", op),
        }),
        (RtVal::V128(x), RtVal::V128(y)) => RtVal::V128(match op {
            IrBinOp::V128And => x & y,
            IrBinOp::V128AndNot => x & !y,
            IrBinOp::V128Or => x | y,
            IrBinOp::V128Xor => x ^ y,
            IrBinOp::I32x4Add => map_i32x4(x, y, i32::wrapping_add),
            IrBinOp::I32x4Sub => map_i32x4(x, y, i32::wrapping_sub),
            IrBinOp::I32x4Mul => map_i32x4(x, y, i32::wrapping_mul),
            IrBinOp::I32x4MinS => map_i32x4(x, y, i32::min),
            IrBinOp::I32x4MaxS => map_i32x4(x, y, i32::max),
            IrBinOp::U32x4Max => map_i32x4(x, y, |u, v| (u as u32).max(v as u32) as i32),
            IrBinOp::I32x4LtS => map_i32x4(x, y, |u, v| if u < v { -1 } else { 0 }),
            IrBinOp::I32x4LeS => map_i32x4(x, y, |u, v| if u <= v { -1 } else { 0 }),
            IrBinOp::I32x4GtS => map_i32x4(x, y, |u, v| if u > v { -1 } else { 0 }),
            IrBinOp::I16x8Add => map_i16x8(x, y, i16::wrapping_add),
            IrBinOp::I16x8Sub => map_i16x8(x, y, i16::wrapping_sub),
            IrBinOp::I16x8AddSatS => map_i16x8(x, y, i16::saturating_add),
            IrBinOp::I16x8SubSatS => map_i16x8(x, y, i16::saturating_sub),
            IrBinOp::I16x8MinS => map_i16x8(x, y, i16::min),
            IrBinOp::I16x8MaxS => map_i16x8(x, y, i16::max),
            IrBinOp::I16x8Q15MulrSatS => map_i16x8(x, y, |u, v| {
                let p = ((u as i32 * v as i32) + 0x4000) >> 15;
                p.clamp(i16::MIN as i32, i16::MAX as i32) as i16
            }),
            IrBinOp::I32x4DotI16x8S => {
                let ba = x.to_le_bytes();
                let bb = y.to_le_bytes();
                let mut o = [0u8; 16];
                for i in 0..4 {
                    let a0 = i16::from_le_bytes([ba[4 * i], ba[4 * i + 1]]) as i32;
                    let a1 = i16::from_le_bytes([ba[4 * i + 2], ba[4 * i + 3]]) as i32;
                    let b0 = i16::from_le_bytes([bb[4 * i], bb[4 * i + 1]]) as i32;
                    let b1 = i16::from_le_bytes([bb[4 * i + 2], bb[4 * i + 3]]) as i32;
                    o[4 * i..4 * i + 4].copy_from_slice(&a0.wrapping_mul(b0).wrapping_add(a1.wrapping_mul(b1)).to_le_bytes());
                }
                i128::from_le_bytes(o)
            }
            IrBinOp::I32x4Pack64 => {
                let ba = x.to_le_bytes();
                let bb = y.to_le_bytes();
                let mut o = [0u8; 16];
                o[0..4].copy_from_slice(&ba[0..4]);
                o[4..8].copy_from_slice(&ba[8..12]);
                o[8..12].copy_from_slice(&bb[0..4]);
                o[12..16].copy_from_slice(&bb[8..12]);
                i128::from_le_bytes(o)
            }
            IrBinOp::I64x2Add => {
                let ba = x.to_le_bytes();
                let bb = y.to_le_bytes();
                let mut o = [0u8; 16];
                for i in 0..2 {
                    let xa = i64::from_le_bytes(ba[i * 8..i * 8 + 8].try_into().unwrap());
                    let xb = i64::from_le_bytes(bb[i * 8..i * 8 + 8].try_into().unwrap());
                    o[i * 8..i * 8 + 8].copy_from_slice(&xa.wrapping_add(xb).to_le_bytes());
                }
                i128::from_le_bytes(o)
            }
            IrBinOp::I64x2GeS => {
                let ba = x.to_le_bytes();
                let bb = y.to_le_bytes();
                let mut o = [0u8; 16];
                for i in 0..2 {
                    let xa = i64::from_le_bytes(ba[i * 8..i * 8 + 8].try_into().unwrap());
                    let xb = i64::from_le_bytes(bb[i * 8..i * 8 + 8].try_into().unwrap());
                    let r: i64 = if xa >= xb { -1 } else { 0 };
                    o[i * 8..i * 8 + 8].copy_from_slice(&r.to_le_bytes());
                }
                i128::from_le_bytes(o)
            }
            IrBinOp::I64x2ExtMulLo | IrBinOp::I64x2ExtMulHi => {
                let ba = x.to_le_bytes();
                let bb = y.to_le_bytes();
                let base = if matches!(op, IrBinOp::I64x2ExtMulHi) { 2 } else { 0 };
                let mut o = [0u8; 16];
                for i in 0..2 {
                    let xa = i32::from_le_bytes(ba[(base + i) * 4..(base + i) * 4 + 4].try_into().unwrap()) as i64;
                    let xb = i32::from_le_bytes(bb[(base + i) * 4..(base + i) * 4 + 4].try_into().unwrap()) as i64;
                    o[i * 8..i * 8 + 8].copy_from_slice(&xa.wrapping_mul(xb).to_le_bytes());
                }
                i128::from_le_bytes(o)
            }
            IrBinOp::I8x16Swizzle => {
                let ba = x.to_le_bytes();
                let bb = y.to_le_bytes();
                let mut o = [0u8; 16];
                for i in 0..16 {
                    o[i] = if bb[i] < 16 { ba[bb[i] as usize] } else { 0 };
                }
                i128::from_le_bytes(o)
            }
            _ => {
                // Remaining byte/extmul ops
                let ba = x.to_le_bytes();
                let bb = y.to_le_bytes();
                let mut o = [0u8; 16];
                match op {
                    IrBinOp::I8x16Add => for i in 0..16 { o[i] = ba[i].wrapping_add(bb[i]); },
                    IrBinOp::I8x16Sub => for i in 0..16 { o[i] = ba[i].wrapping_sub(bb[i]); },
                    IrBinOp::I8x16AvgrU => for i in 0..16 { o[i] = ((ba[i] as u16 + bb[i] as u16 + 1) >> 1) as u8; },
                    IrBinOp::I8x16MinS => for i in 0..16 { o[i] = (ba[i] as i8).min(bb[i] as i8) as u8; },
                    IrBinOp::I8x16MaxS => for i in 0..16 { o[i] = (ba[i] as i8).max(bb[i] as i8) as u8; },
                    IrBinOp::I16x8NarrowI32x4S => {
                        for i in 0..4 {
                            let xa = i32::from_le_bytes(ba[i * 4..i * 4 + 4].try_into().unwrap());
                            let xb = i32::from_le_bytes(bb[i * 4..i * 4 + 4].try_into().unwrap());
                            let na = xa.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                            let nb = xb.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                            o[i * 2..i * 2 + 2].copy_from_slice(&na.to_le_bytes());
                            o[(i + 4) * 2..(i + 4) * 2 + 2].copy_from_slice(&nb.to_le_bytes());
                        }
                    }
                    IrBinOp::I8x16NarrowI16x8U => {
                        for i in 0..8 {
                            let xa = i16::from_le_bytes([ba[i * 2], ba[i * 2 + 1]]);
                            let xb = i16::from_le_bytes([bb[i * 2], bb[i * 2 + 1]]);
                            o[i] = xa.clamp(0, 255) as u8;
                            o[i + 8] = xb.clamp(0, 255) as u8;
                        }
                    }
                    IrBinOp::I16x8ExtMulLoI8x16S => {
                        for i in 0..8 {
                            let p = (ba[i] as i8 as i16).wrapping_mul(bb[i] as i8 as i16);
                            o[i * 2..i * 2 + 2].copy_from_slice(&p.to_le_bytes());
                        }
                    }
                    IrBinOp::I16x8ExtMulHiI8x16S => {
                        for i in 0..8 {
                            let p = (ba[i + 8] as i8 as i16).wrapping_mul(bb[i + 8] as i8 as i16);
                            o[i * 2..i * 2 + 2].copy_from_slice(&p.to_le_bytes());
                        }
                    }
                    IrBinOp::I16x8ExtMulLoI8x16U => {
                        for i in 0..8 {
                            let p = (ba[i] as u16).wrapping_mul(bb[i] as u16);
                            o[i * 2..i * 2 + 2].copy_from_slice(&p.to_le_bytes());
                        }
                    }
                    IrBinOp::I16x8ExtMulHiI8x16U => {
                        for i in 0..8 {
                            let p = (ba[i + 8] as u16).wrapping_mul(bb[i + 8] as u16);
                            o[i * 2..i * 2 + 2].copy_from_slice(&p.to_le_bytes());
                        }
                    }
                    IrBinOp::I32x4ExtMulLoI16x8S => {
                        for i in 0..4 {
                            let xa = i16::from_le_bytes([ba[i * 2], ba[i * 2 + 1]]) as i32;
                            let xb = i16::from_le_bytes([bb[i * 2], bb[i * 2 + 1]]) as i32;
                            o[i * 4..i * 4 + 4].copy_from_slice(&xa.wrapping_mul(xb).to_le_bytes());
                        }
                    }
                    IrBinOp::I32x4ExtMulHiI16x8S => {
                        for i in 0..4 {
                            let xa = i16::from_le_bytes([ba[(i + 4) * 2], ba[(i + 4) * 2 + 1]]) as i32;
                            let xb = i16::from_le_bytes([bb[(i + 4) * 2], bb[(i + 4) * 2 + 1]]) as i32;
                            o[i * 4..i * 4 + 4].copy_from_slice(&xa.wrapping_mul(xb).to_le_bytes());
                        }
                    }
                    IrBinOp::I32x4ExtMulLoI16x8U => {
                        for i in 0..4 {
                            let xa = u16::from_le_bytes([ba[i * 2], ba[i * 2 + 1]]) as u32;
                            let xb = u16::from_le_bytes([bb[i * 2], bb[i * 2 + 1]]) as u32;
                            o[i * 4..i * 4 + 4].copy_from_slice(&xa.wrapping_mul(xb).to_le_bytes());
                        }
                    }
                    IrBinOp::I32x4ExtMulHiI16x8U => {
                        for i in 0..4 {
                            let xa = u16::from_le_bytes([ba[(i + 4) * 2], ba[(i + 4) * 2 + 1]]) as u32;
                            let xb = u16::from_le_bytes([bb[(i + 4) * 2], bb[(i + 4) * 2 + 1]]) as u32;
                            o[i * 4..i * 4 + 4].copy_from_slice(&xa.wrapping_mul(xb).to_le_bytes());
                        }
                    }
                    _ => unreachable!("unimplemented v128 binop in Tier-0 interpreter: {:?}", op),
                }
                i128::from_le_bytes(o)
            }
        }),
        _ => unreachable!("mismatched operands for {:?}", op),
    }
}

fn eval_lane(op: LaneOp, v: i128, lane: u8, val: Option<RtVal>) -> RtVal {
    let mut b = v.to_le_bytes();
    let l = lane as usize;
    match op {
        LaneOp::I8x16ExtractS => RtVal::I32((b[l] as i8) as i32),
        LaneOp::I8x16ExtractU => RtVal::I32(b[l] as i32),
        LaneOp::I8x16Replace => { b[l] = val.unwrap().as_i32() as u8; RtVal::V128(i128::from_le_bytes(b)) }
        LaneOp::I16x8ExtractS => RtVal::I32(i16::from_le_bytes([b[2 * l], b[2 * l + 1]]) as i32),
        LaneOp::I16x8ExtractU => RtVal::I32(u16::from_le_bytes([b[2 * l], b[2 * l + 1]]) as i32),
        LaneOp::I16x8Replace => {
            b[2 * l..2 * l + 2].copy_from_slice(&(val.unwrap().as_i32() as i16).to_le_bytes());
            RtVal::V128(i128::from_le_bytes(b))
        }
        LaneOp::I32x4Extract => RtVal::I32(i32::from_le_bytes(b[4 * l..4 * l + 4].try_into().unwrap())),
        LaneOp::I32x4Replace => {
            b[4 * l..4 * l + 4].copy_from_slice(&val.unwrap().as_i32().to_le_bytes());
            RtVal::V128(i128::from_le_bytes(b))
        }
        LaneOp::I64x2Extract => RtVal::I64(i64::from_le_bytes(b[8 * l..8 * l + 8].try_into().unwrap())),
        LaneOp::I64x2Replace => {
            b[8 * l..8 * l + 8].copy_from_slice(&val.unwrap().as_i64().to_le_bytes());
            RtVal::V128(i128::from_le_bytes(b))
        }
    }
}

/// Evaluates the exact 3-stage `i16x8` Walsh-Hadamard butterfly (`H_8^2 = 8 I_8`).
/// When `checked == true`, returns an error (matching WASM `unreachable` trap) if any
/// input lane falls outside `[-4096, 4095]`.
pub fn eval_fwht8_v128(v: i128, checked: bool) -> Result<i128, String> {
    let b = v.to_le_bytes();
    let mut x = [0i16; 8];
    for i in 0..8 {
        x[i] = i16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
        if checked && (x[i] < -4096 || x[i] > 4095) {
            return Err(format!("IR interp: fwht8_i16x8 overflow guard trap on lane {i} = {}", x[i]));
        }
    }
    let a0 = x[0].wrapping_add(x[1]); let a1 = x[0].wrapping_sub(x[1]);
    let a2 = x[2].wrapping_add(x[3]); let a3 = x[2].wrapping_sub(x[3]);
    let a4 = x[4].wrapping_add(x[5]); let a5 = x[4].wrapping_sub(x[5]);
    let a6 = x[6].wrapping_add(x[7]); let a7 = x[6].wrapping_sub(x[7]);

    let b0 = a0.wrapping_add(a2); let b1 = a1.wrapping_add(a3);
    let b2 = a0.wrapping_sub(a2); let b3 = a1.wrapping_sub(a3);
    let b4 = a4.wrapping_add(a6); let b5 = a5.wrapping_add(a7);
    let b6 = a4.wrapping_sub(a6); let b7 = a5.wrapping_sub(a7);

    let out_lanes = [
        b0.wrapping_add(b4), b1.wrapping_add(b5), b2.wrapping_add(b6), b3.wrapping_add(b7),
        b0.wrapping_sub(b4), b1.wrapping_sub(b5), b2.wrapping_sub(b6), b3.wrapping_sub(b7),
    ];
    let mut ob = [0u8; 16];
    for i in 0..8 {
        ob[2 * i..2 * i + 2].copy_from_slice(&out_lanes[i].to_le_bytes());
    }
    Ok(i128::from_le_bytes(ob))
}

#[cfg(test)]
mod interp_simd_tests {
    use super::*;

    fn v128(hi: i64, lo: i64) -> RtVal {
        RtVal::V128((((hi as u64 as u128) << 64) | (lo as u64 as u128)) as i128)
    }

    fn lanes(v: RtVal) -> (i64, i64) {
        let out = v.as_v128();
        ((out >> 64) as i64, out as u64 as i64)
    }

    #[test]
    fn i64x2_ge_matches_signed_lane_semantics() {
        assert_eq!(lanes(eval_binary(IrBinOp::I64x2GeS, v128(5, -3), v128(5, 7))), (-1, 0));
        assert_eq!(
            lanes(eval_binary(IrBinOp::I64x2GeS, v128(i64::MIN, i64::MAX), v128(i64::MAX, i64::MIN))),
            (0, -1)
        );
    }
}
