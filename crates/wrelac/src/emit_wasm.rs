//! Single-Pass Typed IR -> Freestanding WebAssembly Emitter (`wrelac/src/emit_wasm.rs`).
//!
//! Replaces both `imp.rs` (1,742 LOC) and `wasm_emit.rs` (207 LOC) with a single
//! clean emitter operating directly on verified `ir::IrModule`:
//!   - Zero type inference or AST re-lifting
//!   - Constant rematerialization (0 locals wasted on constants)
//!   - Local-slot reuse & stack-elision peepholes (keeps values on the WASM operand stack)
//!   - Interval-driven `MemArg.offset` folding and `QMul` narrowing

use std::collections::{HashMap, HashSet};

use wasm_encoder::{
    BlockType, CodeSection, ExportKind, ExportSection, Function, FunctionSection, Instruction,
    MemArg, MemorySection, MemoryType, Module, TypeSection, ValType,
};

use crate::ir::*;

pub struct WasmEmitOutput {
    pub wasm_bytes: Vec<u8>,
    pub n_funcs: usize,
    pub total_insns: usize,
}

fn ty_to_valtype(t: Ty) -> Option<ValType> {
    match t {
        Ty::I32 => Some(ValType::I32),
        Ty::I64 => Some(ValType::I64),
        Ty::V128 => Some(ValType::V128),
        Ty::Void => None,
    }
}

fn ty_to_blocktype(t: Ty) -> BlockType {
    match t {
        Ty::I32 => BlockType::Result(ValType::I32),
        Ty::I64 => BlockType::Result(ValType::I64),
        Ty::V128 => BlockType::Result(ValType::V128),
        Ty::Void => BlockType::Empty,
    }
}

fn mem_arg(align: u32, offset: u64) -> MemArg {
    let eff_align = if offset == 0 {
        align
    } else {
        align.min(offset.trailing_zeros())
    };
    MemArg {
        offset,
        align: eff_align,
        memory_index: 0,
    }
}

pub fn emit_ir_module(m: &IrModule, optimize_peepholes: bool) -> Result<WasmEmitOutput, String> {
    let mut types = TypeSection::new();
    let mut funcs = FunctionSection::new();
    let mut exports = ExportSection::new();
    let mut code = CodeSection::new();

    for (fi, f) in m.funcs.iter().enumerate() {
        let p_tys: Vec<ValType> = f.params.iter().filter_map(|&t| ty_to_valtype(t)).collect();
        let r_tys: Vec<ValType> = ty_to_valtype(f.ret).into_iter().collect();
        types.ty().function(p_tys, r_tys);
        funcs.function(fi as u32);
        if f.exported {
            exports.export(&f.name, ExportKind::Func, fi as u32);
        }
    }

    let has_mem = m.memory_pages.unwrap_or(0) > 0;
    if has_mem {
        exports.export("memory", ExportKind::Memory, 0);
    }

    let mut total_insns = 0usize;
    for f in &m.funcs {
        let mut fc = FnEmitter::new(f, optimize_peepholes);
        fc.emit_block(&f.body, f.ret)?;
        fc.insns.push(Instruction::End);

        let final_insns = if optimize_peepholes {
            peephole_stack(fc.insns, f.slots.len() as u32)
        } else {
            fc.insns
        };
        total_insns += final_insns.len();

        let mut wf = Function::new_with_locals_types(fc.extra_locals);
        for insn in &final_insns {
            wf.instruction(insn);
        }
        code.function(&wf);
    }

    let mut module = Module::new();
    module.section(&types);
    module.section(&funcs);
    if has_mem {
        let mut mems = MemorySection::new();
        mems.memory(MemoryType {
            minimum: m.memory_pages.unwrap_or(1) as u64,
            maximum: None,
            memory64: false,
            shared: false,
            page_size_log2: None,
        });
        module.section(&mems);
    }
    module.section(&exports);
    module.section(&code);

    Ok(WasmEmitOutput {
        wasm_bytes: module.finish(),
        n_funcs: m.funcs.len(),
        total_insns,
    })
}

/// Peephole stack-elision pass:
///   - `LocalSet(x); LocalGet(x)` when `x` is a temporary SSA local with only 1 get -> drop both!
///   - `LocalSet(x); LocalGet(x)` otherwise -> `LocalTee(x)`!
///   - Drop identity `I32Const(0); I32Add|I32Or|I32Xor|I32Shl|I32ShrS|I32ShrU`
fn peephole_stack(insns: Vec<Instruction<'static>>, first_tmp_local: u32) -> Vec<Instruction<'static>> {
    let mut get_counts: HashMap<u32, usize> = HashMap::new();
    let mut set_counts: HashMap<u32, usize> = HashMap::new();
    for insn in &insns {
        match *insn {
            Instruction::LocalGet(k) => *get_counts.entry(k).or_insert(0) += 1,
            Instruction::LocalSet(k) | Instruction::LocalTee(k) => *set_counts.entry(k).or_insert(0) += 1,
            _ => {}
        }
    }

    let mut out = Vec::with_capacity(insns.len());
    let mut i = 0;
    while i < insns.len() {
        if i + 1 < insns.len() {
            if let (Instruction::LocalSet(a), Instruction::LocalGet(b)) = (&insns[i], &insns[i + 1]) {
                if a == b {
                    if *a >= first_tmp_local
                        && get_counts.get(a).copied().unwrap_or(0) == 1
                        && set_counts.get(a).copied().unwrap_or(0) == 1
                    {
                        // Value stays directly on the WASM operand stack!
                        i += 2;
                        continue;
                    }
                    out.push(Instruction::LocalTee(*a));
                    i += 2;
                    continue;
                }
            }
            if matches!(insns[i], Instruction::I32Const(0))
                && matches!(
                    insns[i + 1],
                    Instruction::I32Add
                        | Instruction::I32Or
                        | Instruction::I32Xor
                        | Instruction::I32Shl
                        | Instruction::I32ShrS
                        | Instruction::I32ShrU
                )
            {
                i += 2;
                continue;
            }
        }
        out.push(insns[i].clone());
        i += 1;
    }
    out
}

enum ValLoc {
    Local(u32),
    ConstI32(i32),
    ConstI64(i64),
    ConstV128(i128),
}

struct FnEmitter<'a> {
    f: &'a IrFunc,
    optimize: bool,
    intervals: HashMap<ValId, Interval>,
    /// Const-add decomposition `v = base + k` (k > 0) for `MemArg.offset` folding
    addr_add_const: HashMap<ValId, (ValId, u32)>,
    n_params: u32,
    extra_locals: Vec<ValType>,
    val_locs: HashMap<ValId, ValLoc>,
    loop_break_depths: Vec<u32>,
    depth: u32,
    insns: Vec<Instruction<'static>>,
}

impl<'a> FnEmitter<'a> {
    fn new(f: &'a IrFunc, optimize: bool) -> Self {
        let mut extra_locals = Vec::new();
        for &ty in &f.slots[f.params.len()..] {
            extra_locals.push(ty_to_valtype(ty).unwrap_or(ValType::I32));
        }
        let intervals = if optimize {
            analyze_intervals(f)
        } else {
            HashMap::new()
        };
        Self {
            f,
            optimize,
            intervals,
            addr_add_const: HashMap::new(),
            n_params: f.params.len() as u32,
            extra_locals,
            val_locs: HashMap::new(),
            loop_break_depths: Vec::new(),
            depth: 0,
            insns: Vec::new(),
        }
    }

    fn alloc_tmp(&mut self, ty: Ty) -> u32 {
        let idx = self.n_params + self.extra_locals.len() as u32;
        self.extra_locals.push(ty_to_valtype(ty).expect("cannot alloc void local"));
        idx
    }

    fn bind_val(&mut self, id: ValId) {
        let ty = self.f.val_ty(id);
        let loc = self.alloc_tmp(ty);
        self.val_locs.insert(id, ValLoc::Local(loc));
        self.insns.push(Instruction::LocalSet(loc));
    }

    fn push_val(&mut self, id: ValId) -> Result<(), String> {
        match self.val_locs.get(&id) {
            Some(ValLoc::Local(idx)) => self.insns.push(Instruction::LocalGet(*idx)),
            Some(ValLoc::ConstI32(c)) => self.insns.push(Instruction::I32Const(*c)),
            Some(ValLoc::ConstI64(c)) => self.insns.push(Instruction::I64Const(*c)),
            Some(ValLoc::ConstV128(c)) => self.insns.push(Instruction::V128Const(*c)),
            None => return Err(format!("emit_wasm ({}): unbound ValId({})", self.f.name, id.0)),
        }
        Ok(())
    }

    fn resolve_mem_addr(&self, addr: ValId, offset: u32) -> (ValId, u64) {
        if !self.optimize {
            return (addr, offset as u64);
        }
        let mut cur = addr;
        let mut off = offset as u64;
        let mut seen = HashSet::new();
        while seen.insert(cur) {
            if let Some(&(base, k)) = self.addr_add_const.get(&cur) {
                if let Some(&iv) = self.intervals.get(&base) {
                    if iv.lo >= 0 && iv.hi <= 0x3FFF_FFFF && off + (k as u64) <= 0x3FFF_FFFF {
                        cur = base;
                        off += k as u64;
                        continue;
                    }
                }
            }
            break;
        }
        (cur, off)
    }

    fn emit_block(&mut self, blk: &IrBlock, want: Ty) -> Result<(), String> {
        for op in &blk.ops {
            self.emit_op(op)?;
        }
        if let Some(res) = blk.result {
            if want != Ty::Void {
                self.push_val(res)?;
            }
        } else if want != Ty::Void {
            self.insns.push(Instruction::Unreachable);
        }
        Ok(())
    }

    fn emit_op(&mut self, op: &IrOp) -> Result<(), String> {
        match op {
            IrOp::ConstI32(d, c) => {
                self.val_locs.insert(*d, ValLoc::ConstI32(*c));
            }
            IrOp::ConstI64(d, c) => {
                self.val_locs.insert(*d, ValLoc::ConstI64(*c));
            }
            IrOp::ConstV128(d, c) => {
                self.val_locs.insert(*d, ValLoc::ConstV128(*c));
            }
            IrOp::SlotGet(d, s) => {
                self.insns.push(Instruction::LocalGet(s.0));
                self.bind_val(*d);
            }
            IrOp::SlotSet(s, v) => {
                self.push_val(*v)?;
                self.insns.push(Instruction::LocalSet(s.0));
            }
            IrOp::Unary(d, uop, a) => {
                let at = self.f.val_ty(*a);
                match uop {
                    UnOp::Neg => {
                        if at == Ty::I64 {
                            self.insns.push(Instruction::I64Const(0));
                            self.push_val(*a)?;
                            self.insns.push(Instruction::I64Sub);
                        } else {
                            self.insns.push(Instruction::I32Const(0));
                            self.push_val(*a)?;
                            self.insns.push(Instruction::I32Sub);
                        }
                    }
                    UnOp::Abs => {
                        let lx = self.alloc_tmp(at);
                        self.push_val(*a)?;
                        self.insns.push(Instruction::LocalTee(lx));
                        if at == Ty::I64 {
                            self.insns.push(Instruction::I64Const(0));
                            self.insns.push(Instruction::LocalGet(lx));
                            self.insns.push(Instruction::I64Sub);
                            self.insns.push(Instruction::LocalGet(lx));
                            self.insns.push(Instruction::I64Const(0));
                            self.insns.push(Instruction::I64GeS);
                        } else {
                            self.insns.push(Instruction::I32Const(0));
                            self.insns.push(Instruction::LocalGet(lx));
                            self.insns.push(Instruction::I32Sub);
                            self.insns.push(Instruction::LocalGet(lx));
                            self.insns.push(Instruction::I32Const(0));
                            self.insns.push(Instruction::I32GeS);
                        }
                        self.insns.push(Instruction::Select);
                    }
                    _ => {
                        self.push_val(*a)?;
                        let insn = match uop {
                            UnOp::Clz => if at == Ty::I64 { Instruction::I64Clz } else { Instruction::I32Clz },
                            UnOp::Ctz => if at == Ty::I64 { Instruction::I64Ctz } else { Instruction::I32Ctz },
                            UnOp::Popcnt => if at == Ty::I64 { Instruction::I64Popcnt } else { Instruction::I32Popcnt },
                            UnOp::I64ExtendI32S => Instruction::I64ExtendI32S,
                            UnOp::I64ExtendI32U => Instruction::I64ExtendI32U,
                            UnOp::I32WrapI64 => Instruction::I32WrapI64,
                            UnOp::V128Not => Instruction::V128Not,
                            UnOp::V128AnyTrue => Instruction::V128AnyTrue,
                            UnOp::I8x16Splat => Instruction::I8x16Splat,
                            UnOp::I8x16Bitmask => Instruction::I8x16Bitmask,
                            UnOp::I16x8Splat => Instruction::I16x8Splat,
                            UnOp::I16x8ExtendLoI8x16S => Instruction::I16x8ExtendLowI8x16S,
                            UnOp::I16x8ExtendHiI8x16S => Instruction::I16x8ExtendHighI8x16S,
                            UnOp::I16x8ExtendLoI8x16U => Instruction::I16x8ExtendLowI8x16U,
                            UnOp::I16x8ExtendHiI8x16U => Instruction::I16x8ExtendHighI8x16U,
                            UnOp::I16x8ExtAddPairwiseI8x16S => Instruction::I16x8ExtAddPairwiseI8x16S,
                            UnOp::I32x4Splat => Instruction::I32x4Splat,
                            UnOp::I32x4Abs => Instruction::I32x4Abs,
                            UnOp::I32x4Neg => Instruction::I32x4Neg,
                            UnOp::I32x4Bitmask => Instruction::I32x4Bitmask,
                            UnOp::I32x4ExtendLoU16 => Instruction::I32x4ExtendLowI16x8U,
                            UnOp::I32x4ExtendHiU16 => Instruction::I32x4ExtendHighI16x8U,
                            UnOp::I32x4ExtendLoI16x8S => Instruction::I32x4ExtendLowI16x8S,
                            UnOp::I32x4ExtendHiI16x8S => Instruction::I32x4ExtendHighI16x8S,
                            UnOp::I32x4ExtAddPairwiseI16x8S => Instruction::I32x4ExtAddPairwiseI16x8S,
                            UnOp::I64x2Splat => Instruction::I64x2Splat,
                            UnOp::Neg | UnOp::Abs => unreachable!(),
                        };
                        self.insns.push(insn);
                    }
                }
                self.bind_val(*d);
            }
            IrOp::Binary(d, bop, a, b) => {
                if *bop == IrBinOp::Add && self.f.val_ty(*a) == Ty::I32 {
                    if let Some(ValLoc::ConstI32(k)) = self.val_locs.get(b) {
                        if *k > 0 && *k <= 0x0FFF_FFFF {
                            self.addr_add_const.insert(*d, (*a, *k as u32));
                        }
                    }
                }
                self.emit_binary(*d, *bop, *a, *b)?;
            }
            IrOp::QMul { dst, a, b, frac_bits } => {
                // Narrow to 32-bit multiply when interval analysis proves no 32-bit overflow!
                let fits_i32 = self.optimize
                    && match (self.intervals.get(a), self.intervals.get(b)) {
                        (Some(&ia), Some(&ib)) => {
                            let max_a = ia.lo.unsigned_abs().max(ia.hi.unsigned_abs());
                            let max_b = ib.lo.unsigned_abs().max(ib.hi.unsigned_abs());
                            max_a.saturating_mul(max_b) <= i32::MAX as u64
                        }
                        _ => false,
                    };
                if fits_i32 {
                    self.push_val(*a)?;
                    self.push_val(*b)?;
                    self.insns.push(Instruction::I32Mul);
                    if *frac_bits > 0 {
                        self.insns.push(Instruction::I32Const(*frac_bits as i32));
                        self.insns.push(Instruction::I32ShrS);
                    }
                } else {
                    self.push_val(*a)?;
                    self.insns.push(Instruction::I64ExtendI32S);
                    self.push_val(*b)?;
                    self.insns.push(Instruction::I64ExtendI32S);
                    self.insns.push(Instruction::I64Mul);
                    if *frac_bits > 0 {
                        self.insns.push(Instruction::I64Const(*frac_bits as i64));
                        self.insns.push(Instruction::I64ShrS);
                    }
                    self.insns.push(Instruction::I32WrapI64);
                }
                self.bind_val(*dst);
            }
            IrOp::Select { dst, cond, t_val, f_val } => {
                self.push_val(*t_val)?;
                self.push_val(*f_val)?;
                self.push_val(*cond)?;
                if self.f.val_ty(*cond) == Ty::V128 {
                    self.insns.push(Instruction::V128Bitselect);
                } else {
                    self.insns.push(Instruction::Select);
                }
                self.bind_val(*dst);
            }
            IrOp::Clamp { dst, x, lo, hi } => {
                let lx = self.alloc_tmp(Ty::I32);
                let llo = self.alloc_tmp(Ty::I32);
                let lhi = self.alloc_tmp(Ty::I32);
                self.push_val(*x)?;
                self.insns.push(Instruction::LocalSet(lx));
                self.push_val(*lo)?;
                self.insns.push(Instruction::LocalSet(llo));
                self.push_val(*hi)?;
                self.insns.push(Instruction::LocalSet(lhi));
                self.insns.push(Instruction::LocalGet(lx));
                self.insns.push(Instruction::LocalGet(llo));
                self.insns.push(Instruction::LocalGet(lx));
                self.insns.push(Instruction::LocalGet(llo));
                self.insns.push(Instruction::I32GtS);
                self.insns.push(Instruction::Select);
                self.insns.push(Instruction::LocalTee(lx));
                self.insns.push(Instruction::LocalGet(lhi));
                self.insns.push(Instruction::LocalGet(lx));
                self.insns.push(Instruction::LocalGet(lhi));
                self.insns.push(Instruction::I32LtS);
                self.insns.push(Instruction::Select);
                self.bind_val(*dst);
            }
            IrOp::SimdLane { dst, op, vec, lane, val } => {
                self.push_val(*vec)?;
                if let Some(v) = val {
                    self.push_val(*v)?;
                }
                self.insns.push(match op {
                    LaneOp::I8x16ExtractS => Instruction::I8x16ExtractLaneS(*lane),
                    LaneOp::I8x16ExtractU => Instruction::I8x16ExtractLaneU(*lane),
                    LaneOp::I8x16Replace => Instruction::I8x16ReplaceLane(*lane),
                    LaneOp::I16x8ExtractS => Instruction::I16x8ExtractLaneS(*lane),
                    LaneOp::I16x8ExtractU => Instruction::I16x8ExtractLaneU(*lane),
                    LaneOp::I16x8Replace => Instruction::I16x8ReplaceLane(*lane),
                    LaneOp::I32x4Extract => Instruction::I32x4ExtractLane(*lane),
                    LaneOp::I32x4Replace => Instruction::I32x4ReplaceLane(*lane),
                    LaneOp::I64x2Extract => Instruction::I64x2ExtractLane(*lane),
                    LaneOp::I64x2Replace => Instruction::I64x2ReplaceLane(*lane),
                });
                self.bind_val(*dst);
            }
            IrOp::SimdShuffle { dst, a, b, lanes } => {
                self.push_val(*a)?;
                self.push_val(*b)?;
                self.insns.push(Instruction::I8x16Shuffle(*lanes));
                self.bind_val(*dst);
            }
            IrOp::Fwht8 { dst, src, checked } => {
                // 3-stage 8-lane i16x8 Walsh-Hadamard butterfly (H_8^2 = 8 I_8), 0 floats / 0 div.
                let lv = self.alloc_tmp(Ty::V128);
                let la = self.alloc_tmp(Ty::V128);
                let lb = self.alloc_tmp(Ty::V128);
                self.push_val(*src)?;
                self.insns.push(Instruction::LocalSet(lv));

                // Optional overflow guard: trap if any input lane falls outside [-4096, 4095]
                if *checked {
                    let mut lo_bytes = [0u8; 16];
                    let mut hi_bytes = [0u8; 16];
                    for i in 0..8 {
                        lo_bytes[i * 2..i * 2 + 2].copy_from_slice(&(-4096i16).to_le_bytes());
                        hi_bytes[i * 2..i * 2 + 2].copy_from_slice(&(4095i16).to_le_bytes());
                    }
                    self.insns.push(Instruction::LocalGet(lv));
                    self.insns.push(Instruction::V128Const(i128::from_le_bytes(lo_bytes)));
                    self.insns.push(Instruction::I16x8LtS);
                    self.insns.push(Instruction::LocalGet(lv));
                    self.insns.push(Instruction::V128Const(i128::from_le_bytes(hi_bytes)));
                    self.insns.push(Instruction::I16x8GtS);
                    self.insns.push(Instruction::V128Or);
                    self.insns.push(Instruction::V128AnyTrue);
                    self.insns.push(Instruction::If(BlockType::Empty));
                    self.insns.push(Instruction::Unreachable);
                    self.insns.push(Instruction::End);
                }

                // Stage 1: stride 1 — pairs (0,1),(2,3),(4,5),(6,7)
                let s1_a = [0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13];
                let s1_b = [2, 3, 2, 3, 6, 7, 6, 7, 10, 11, 10, 11, 14, 15, 14, 15];
                let s1_m = [0, 1, 18, 19, 4, 5, 22, 23, 8, 9, 26, 27, 12, 13, 30, 31];
                // Stage 2: stride 2 — pairs (0,2),(1,3),(4,6),(5,7)
                let s2_a = [0, 1, 2, 3, 0, 1, 2, 3, 8, 9, 10, 11, 8, 9, 10, 11];
                let s2_b = [4, 5, 6, 7, 4, 5, 6, 7, 12, 13, 14, 15, 12, 13, 14, 15];
                let s2_m = [0, 1, 2, 3, 20, 21, 22, 23, 8, 9, 10, 11, 28, 29, 30, 31];
                // Stage 3: stride 4 — pairs (0,4),(1,5),(2,6),(3,7)
                let s3_a = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7];
                let s3_b = [8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15];
                let s3_m = [0, 1, 2, 3, 4, 5, 6, 7, 24, 25, 26, 27, 28, 29, 30, 31];

                for &(pa, pb, pm) in &[(s1_a, s1_b, s1_m), (s2_a, s2_b, s2_m), (s3_a, s3_b, s3_m)] {
                    self.insns.push(Instruction::LocalGet(lv));
                    self.insns.push(Instruction::LocalGet(lv));
                    self.insns.push(Instruction::I8x16Shuffle(pa));
                    self.insns.push(Instruction::LocalSet(la));
                    self.insns.push(Instruction::LocalGet(lv));
                    self.insns.push(Instruction::LocalGet(lv));
                    self.insns.push(Instruction::I8x16Shuffle(pb));
                    self.insns.push(Instruction::LocalSet(lb));
                    self.insns.push(Instruction::LocalGet(la));
                    self.insns.push(Instruction::LocalGet(lb));
                    self.insns.push(Instruction::I16x8Add);
                    self.insns.push(Instruction::LocalGet(la));
                    self.insns.push(Instruction::LocalGet(lb));
                    self.insns.push(Instruction::I16x8Sub);
                    self.insns.push(Instruction::I8x16Shuffle(pm));
                    self.insns.push(Instruction::LocalSet(lv));
                }
                self.insns.push(Instruction::LocalGet(lv));
                self.bind_val(*dst);
            }
            IrOp::Load { dst, kind, addr, offset, .. } => {
                let (base, off) = self.resolve_mem_addr(*addr, *offset);
                self.push_val(base)?;
                let ma = mem_arg(kind.align_log2(), off);
                self.insns.push(match kind {
                    MemKind::U8 => Instruction::I32Load8U(ma),
                    MemKind::U16 => Instruction::I32Load16U(ma),
                    MemKind::I32 => Instruction::I32Load(ma),
                    MemKind::I64 => Instruction::I64Load(ma),
                    MemKind::V128 => Instruction::V128Load(ma),
                    MemKind::V128Load32Splat => Instruction::V128Load32Splat(ma),
                    MemKind::V128Load64Splat => Instruction::V128Load64Splat(ma),
                });
                self.bind_val(*dst);
            }
            IrOp::Store { kind, addr, offset, val, .. } => {
                let (base, off) = self.resolve_mem_addr(*addr, *offset);
                self.push_val(base)?;
                self.push_val(*val)?;
                let ma = mem_arg(kind.align_log2(), off);
                self.insns.push(match kind {
                    MemKind::U8 => Instruction::I32Store8(ma),
                    MemKind::U16 => Instruction::I32Store16(ma),
                    MemKind::I32 => Instruction::I32Store(ma),
                    MemKind::I64 => Instruction::I64Store(ma),
                    MemKind::V128 => Instruction::V128Store(ma),
                    _ => return Err("emit_wasm: invalid Store MemKind".into()),
                });
            }
            IrOp::Call { dst, callee, args } => {
                for &a in args {
                    self.push_val(a)?;
                }
                self.insns.push(Instruction::Call(callee.0));
                if let Some(d) = dst {
                    self.bind_val(*d);
                }
            }
            IrOp::If { dst, cond, then_blk, else_blk } => {
                let bt_ty = dst.map(|d| self.f.val_ty(d)).unwrap_or(Ty::Void);
                self.push_val(*cond)?;
                self.insns.push(Instruction::If(ty_to_blocktype(bt_ty)));
                self.depth += 1;
                self.emit_block(then_blk, bt_ty)?;
                if !else_blk.ops.is_empty() || else_blk.result.is_some() || bt_ty != Ty::Void {
                    self.insns.push(Instruction::Else);
                    self.emit_block(else_blk, bt_ty)?;
                }
                self.insns.push(Instruction::End);
                self.depth -= 1;
                if let Some(d) = dst {
                    self.bind_val(*d);
                }
            }
            IrOp::While { cond_blk, cond_val, body, .. } => {
                self.insns.push(Instruction::Block(BlockType::Empty));
                self.depth += 1;
                let break_depth = self.depth;
                self.loop_break_depths.push(break_depth);
                self.insns.push(Instruction::Loop(BlockType::Empty));
                self.depth += 1;
                self.emit_block(cond_blk, Ty::Void)?;
                self.push_val(*cond_val)?;
                self.insns.push(Instruction::I32Eqz);
                self.insns.push(Instruction::BrIf(1));
                self.emit_block(body, Ty::Void)?;
                self.insns.push(Instruction::Br(0));
                self.insns.push(Instruction::End);
                self.depth -= 1;
                self.insns.push(Instruction::End);
                self.depth -= 1;
                self.loop_break_depths.pop();
            }
            IrOp::For { iv, start, end, step, body, .. } => {
                let end_loc = self.alloc_tmp(Ty::I32);
                self.push_val(*start)?;
                self.insns.push(Instruction::LocalSet(iv.0));
                self.push_val(*end)?;
                self.insns.push(Instruction::LocalSet(end_loc));

                self.insns.push(Instruction::Block(BlockType::Empty));
                self.depth += 1;
                let break_depth = self.depth;
                self.loop_break_depths.push(break_depth);
                self.insns.push(Instruction::Loop(BlockType::Empty));
                self.depth += 1;

                self.insns.push(Instruction::LocalGet(iv.0));
                self.insns.push(Instruction::LocalGet(end_loc));
                self.insns.push(Instruction::I32GeS);
                self.insns.push(Instruction::BrIf(1));

                self.emit_block(body, Ty::Void)?;

                self.insns.push(Instruction::LocalGet(iv.0));
                self.insns.push(Instruction::I32Const(*step));
                self.insns.push(Instruction::I32Add);
                self.insns.push(Instruction::LocalSet(iv.0));
                self.insns.push(Instruction::Br(0));

                self.insns.push(Instruction::End);
                self.depth -= 1;
                self.insns.push(Instruction::End);
                self.depth -= 1;
                self.loop_break_depths.pop();
            }
            IrOp::Break => {
                let target = *self
                    .loop_break_depths
                    .last()
                    .ok_or_else(|| "emit_wasm: break outside loop".to_string())?;
                self.insns.push(Instruction::Br(self.depth - target));
            }
            IrOp::Return(opt) => {
                if let Some(v) = opt {
                    self.push_val(*v)?;
                }
                self.insns.push(Instruction::Return);
            }
            IrOp::Trap => {
                self.insns.push(Instruction::Unreachable);
            }
        }
        Ok(())
    }

    fn emit_binary(&mut self, dst: ValId, bop: IrBinOp, a: ValId, b: ValId) -> Result<(), String> {
        let at = self.f.val_ty(a);
        match bop {
            IrBinOp::MinS | IrBinOp::MaxS => {
                let la = self.alloc_tmp(at);
                let lb = self.alloc_tmp(at);
                self.push_val(a)?;
                self.insns.push(Instruction::LocalTee(la));
                self.push_val(b)?;
                self.insns.push(Instruction::LocalTee(lb));
                self.insns.push(Instruction::LocalGet(la));
                self.insns.push(Instruction::LocalGet(lb));
                self.insns.push(match (at, bop) {
                    (Ty::I32, IrBinOp::MinS) => Instruction::I32LtS,
                    (Ty::I32, IrBinOp::MaxS) => Instruction::I32GtS,
                    (Ty::I64, IrBinOp::MinS) => Instruction::I64LtS,
                    (Ty::I64, IrBinOp::MaxS) => Instruction::I64GtS,
                    _ => unreachable!(),
                });
                self.insns.push(Instruction::Select);
                self.bind_val(dst);
                return Ok(());
            }
            IrBinOp::SatAdd | IrBinOp::SatSub => {
                let s = self.alloc_tmp(Ty::I64);
                self.push_val(a)?;
                self.insns.push(Instruction::I64ExtendI32S);
                self.push_val(b)?;
                self.insns.push(Instruction::I64ExtendI32S);
                self.insns.push(if bop == IrBinOp::SatAdd { Instruction::I64Add } else { Instruction::I64Sub });
                self.insns.push(Instruction::LocalTee(s));
                self.insns.push(Instruction::I64Const(i32::MAX as i64));
                self.insns.push(Instruction::LocalGet(s));
                self.insns.push(Instruction::I64Const(i32::MAX as i64));
                self.insns.push(Instruction::I64LtS);
                self.insns.push(Instruction::Select);
                self.insns.push(Instruction::LocalTee(s));
                self.insns.push(Instruction::I64Const(i32::MIN as i64));
                self.insns.push(Instruction::LocalGet(s));
                self.insns.push(Instruction::I64Const(i32::MIN as i64));
                self.insns.push(Instruction::I64GtS);
                self.insns.push(Instruction::Select);
                self.insns.push(Instruction::I32WrapI64);
                self.bind_val(dst);
                return Ok(());
            }
            _ => {}
        }

        self.push_val(a)?;
        self.push_val(b)?;
        let insn = match (at, bop) {
            (Ty::I32, IrBinOp::Add) => Instruction::I32Add,
            (Ty::I32, IrBinOp::Sub) => Instruction::I32Sub,
            (Ty::I32, IrBinOp::Mul) => Instruction::I32Mul,
            (Ty::I32, IrBinOp::And) => Instruction::I32And,
            (Ty::I32, IrBinOp::Or) => Instruction::I32Or,
            (Ty::I32, IrBinOp::Xor) => Instruction::I32Xor,
            (Ty::I32, IrBinOp::Shl) => Instruction::I32Shl,
            (Ty::I32, IrBinOp::ShrS) => Instruction::I32ShrS,
            (Ty::I32, IrBinOp::ShrU) => Instruction::I32ShrU,
            (Ty::I32, IrBinOp::Rotl) => Instruction::I32Rotl,
            (Ty::I32, IrBinOp::Rotr) => Instruction::I32Rotr,
            (Ty::I32, IrBinOp::Eq) => Instruction::I32Eq,
            (Ty::I32, IrBinOp::Ne) => Instruction::I32Ne,
            (Ty::I32, IrBinOp::LtS) => Instruction::I32LtS,
            (Ty::I32, IrBinOp::LeS) => Instruction::I32LeS,
            (Ty::I32, IrBinOp::GtS) => Instruction::I32GtS,
            (Ty::I32, IrBinOp::GeS) => Instruction::I32GeS,
            (Ty::I32, IrBinOp::LtU) => Instruction::I32LtU,
            (Ty::I32, IrBinOp::LeU) => Instruction::I32LeU,
            (Ty::I32, IrBinOp::GtU) => Instruction::I32GtU,
            (Ty::I32, IrBinOp::GeU) => Instruction::I32GeU,
            (Ty::I64, IrBinOp::Add) => Instruction::I64Add,
            (Ty::I64, IrBinOp::Sub) => Instruction::I64Sub,
            (Ty::I64, IrBinOp::Mul) => Instruction::I64Mul,
            (Ty::I64, IrBinOp::And) => Instruction::I64And,
            (Ty::I64, IrBinOp::Or) => Instruction::I64Or,
            (Ty::I64, IrBinOp::Xor) => Instruction::I64Xor,
            (Ty::I64, IrBinOp::Shl) => Instruction::I64Shl,
            (Ty::I64, IrBinOp::ShrS) => Instruction::I64ShrS,
            (Ty::I64, IrBinOp::ShrU) => Instruction::I64ShrU,
            (Ty::I64, IrBinOp::Rotl) => Instruction::I64Rotl,
            (Ty::I64, IrBinOp::Rotr) => Instruction::I64Rotr,
            (Ty::I64, IrBinOp::Eq) => Instruction::I64Eq,
            (Ty::I64, IrBinOp::Ne) => Instruction::I64Ne,
            (Ty::I64, IrBinOp::LtS) => Instruction::I64LtS,
            (Ty::I64, IrBinOp::LeS) => Instruction::I64LeS,
            (Ty::I64, IrBinOp::GtS) => Instruction::I64GtS,
            (Ty::I64, IrBinOp::GeS) => Instruction::I64GeS,
            (Ty::I64, IrBinOp::LtU) => Instruction::I64LtU,
            (Ty::I64, IrBinOp::LeU) => Instruction::I64LeU,
            (Ty::I64, IrBinOp::GtU) => Instruction::I64GtU,
            (Ty::I64, IrBinOp::GeU) => Instruction::I64GeU,
            (_, IrBinOp::V128And) => Instruction::V128And,
            (_, IrBinOp::V128AndNot) => Instruction::V128AndNot,
            (_, IrBinOp::V128Or) => Instruction::V128Or,
            (_, IrBinOp::V128Xor) => Instruction::V128Xor,
            (_, IrBinOp::I8x16Swizzle) => Instruction::I8x16Swizzle,
            (_, IrBinOp::I8x16Add) => Instruction::I8x16Add,
            (_, IrBinOp::I8x16Sub) => Instruction::I8x16Sub,
            (_, IrBinOp::I8x16AvgrU) => Instruction::I8x16AvgrU,
            (_, IrBinOp::I8x16MinS) => Instruction::I8x16MinS,
            (_, IrBinOp::I8x16MaxS) => Instruction::I8x16MaxS,
            (_, IrBinOp::I8x16ShrU) => Instruction::I8x16ShrU,
            (_, IrBinOp::I8x16NarrowI16x8U) => Instruction::I8x16NarrowI16x8U,
            (_, IrBinOp::I16x8Add) => Instruction::I16x8Add,
            (_, IrBinOp::I16x8Sub) => Instruction::I16x8Sub,
            (_, IrBinOp::I16x8AddSatS) => Instruction::I16x8AddSatS,
            (_, IrBinOp::I16x8SubSatS) => Instruction::I16x8SubSatS,
            (_, IrBinOp::I16x8MinS) => Instruction::I16x8MinS,
            (_, IrBinOp::I16x8MaxS) => Instruction::I16x8MaxS,
            (_, IrBinOp::I16x8Shl) => Instruction::I16x8Shl,
            (_, IrBinOp::I16x8ShrS) => Instruction::I16x8ShrS,
            (_, IrBinOp::I16x8ShrU) => Instruction::I16x8ShrU,
            (_, IrBinOp::I16x8NarrowI32x4S) => Instruction::I16x8NarrowI32x4S,
            (_, IrBinOp::I16x8Q15MulrSatS) => Instruction::I16x8Q15MulrSatS,
            (_, IrBinOp::I16x8ExtMulLoI8x16S) => Instruction::I16x8ExtMulLowI8x16S,
            (_, IrBinOp::I16x8ExtMulHiI8x16S) => Instruction::I16x8ExtMulHighI8x16S,
            (_, IrBinOp::I16x8ExtMulLoI8x16U) => Instruction::I16x8ExtMulLowI8x16U,
            (_, IrBinOp::I16x8ExtMulHiI8x16U) => Instruction::I16x8ExtMulHighI8x16U,
            (_, IrBinOp::I32x4Add) => Instruction::I32x4Add,
            (_, IrBinOp::I32x4Sub) => Instruction::I32x4Sub,
            (_, IrBinOp::I32x4Mul) => Instruction::I32x4Mul,
            (_, IrBinOp::I32x4Shl) => Instruction::I32x4Shl,
            (_, IrBinOp::I32x4ShrS) => Instruction::I32x4ShrS,
            (_, IrBinOp::I32x4ShrU) => Instruction::I32x4ShrU,
            (_, IrBinOp::I32x4MinS) => Instruction::I32x4MinS,
            (_, IrBinOp::I32x4MaxS) => Instruction::I32x4MaxS,
            (_, IrBinOp::U32x4Max) => Instruction::I32x4MaxU,
            (_, IrBinOp::I32x4LtS) => Instruction::I32x4LtS,
            (_, IrBinOp::I32x4LeS) => Instruction::I32x4LeS,
            (_, IrBinOp::I32x4GtS) => Instruction::I32x4GtS,
            (_, IrBinOp::I32x4Pack64) => Instruction::I8x16Shuffle([
                0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27,
            ]),
            (_, IrBinOp::I32x4DotI16x8S) => Instruction::I32x4DotI16x8S,
            (_, IrBinOp::I32x4ExtMulLoI16x8S) => Instruction::I32x4ExtMulLowI16x8S,
            (_, IrBinOp::I32x4ExtMulHiI16x8S) => Instruction::I32x4ExtMulHighI16x8S,
            (_, IrBinOp::I32x4ExtMulLoI16x8U) => Instruction::I32x4ExtMulLowI16x8U,
            (_, IrBinOp::I32x4ExtMulHiI16x8U) => Instruction::I32x4ExtMulHighI16x8U,
            (_, IrBinOp::I64x2ExtMulLo) => Instruction::I64x2ExtMulLowI32x4S,
            (_, IrBinOp::I64x2ExtMulHi) => Instruction::I64x2ExtMulHighI32x4S,
            (_, IrBinOp::I64x2Add) => Instruction::I64x2Add,
            (_, IrBinOp::I64x2ShrS) => Instruction::I64x2ShrS,
            (_, IrBinOp::I64x2GeS) => Instruction::I64x2GeS,
            _ => return Err(format!("emit_wasm: unsupported binary op ({at:?}, {bop:?})")),
        };
        self.insns.push(insn);
        self.bind_val(dst);
        Ok(())
    }
}
