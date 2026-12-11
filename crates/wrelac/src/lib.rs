//! `wrelac` — Deterministic integer-only WebAssembly compiler for `.Wrela`.
//!
//! Compiles `.Wrela` source files (from disk or an in-memory VFS) through a unified
//! typed Region-SSA IR (`ir.rs`) directly into freestanding `.wasm` modules with:
//!   - 0 floating-point operations (scalar or SIMD)
//!   - 0 hardware division/remainder instructions
//!   - 0 relaxed-SIMD / non-deterministic instructions
//!   - 0 hermeticity violations (`memory.grow`, mutable globals, `call_indirect`)
//!   - 0 external imports (no C, Clang, LLVM, or Binaryen)

pub mod ast;
pub mod ast_schema;
pub mod audit;
pub mod builtins;
pub mod comptime;
pub mod desugar;
pub mod diff;
pub mod effects;
pub mod egraph;
pub mod emit_wasm;
pub mod ir;
pub mod ir_opt;
pub mod layout;
pub mod lower_ir;
pub mod micro;
pub mod parser;
pub mod reversible;
pub mod slice;
pub mod spec_db;

use std::collections::HashMap;
use std::path::Path;

use ast::Program;
use audit::{audit_wasm, AuditReport};
use desugar::{desugar_to_core, BufferLayout, MemoryLayout};
use diff::{synthesize_adjoint_funcs, synthesize_bounds_funcs, synthesize_diff_funcs};
use egraph::{expr_dag_stats, IrExpr, Profile};
use emit_wasm::emit_ir_module;
use ir::{verify_module, IrFunc, IrModule, IrOp, Ty, ValId};
use ir_opt::{optimize_ir_module_with_flags, OptFlags, OptStats};
use lower_ir::lower_core_to_ir;
use parser::{load_program, load_program_in_memory, parse_source};
pub use parser::bundle_program_source;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptLevel {
    /// Reference unoptimized lowering (skips IR optimizer, `egg`, and WASM peepholes).
    O0,
    /// Full optimization pipeline (`ir_opt.rs`, `egg` i32/v128 e-graphs, SIMD vectorization, and stack peepholes).
    O2,
}

#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub profile: Profile,
    pub opt_level: OptLevel,
    pub bounds_checked: bool,
    pub run_audit: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            profile: Profile::Cpu,
            opt_level: OptLevel::O2,
            bounds_checked: false,
            run_audit: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PureKernelStat {
    pub name: String,
    pub base_ops: usize,
    pub base_muls: usize,
    pub base_cost: usize,
    pub opt_ops: usize,
    pub opt_muls: usize,
    pub opt_cost: usize,
    pub wasm_ops: usize,
}

#[derive(Debug, Clone)]
pub struct CompileOutput {
    pub wasm_bytes: Vec<u8>,
    pub n_funcs: usize,
    pub total_insns: usize,
    pub layout: MemoryLayout,
    pub buffers: Vec<BufferLayout>,
    pub total_mem_bytes: u32,
    pub opt_stats: OptStats,
    pub egraph_hits: usize,
    pub egraph_muls_saved: usize,
    pub pure_kernels: Vec<PureKernelStat>,
    pub audit: Option<AuditReport>,
}

/// Counts pure `i32` DAG stats `(ops, muls, cost)` for a straight-line exported function.
fn pure_fn_dag_stats(f: &IrFunc) -> Option<(usize, usize, usize)> {
    if f.ret != Ty::I32 || f.params.iter().any(|&t| t != Ty::I32) {
        return None;
    }
    let root = f.body.result?;
    let mut defs: HashMap<ValId, &IrOp> = HashMap::new();
    for op in &f.body.ops {
        match op {
            IrOp::ConstI32(d, _) | IrOp::SlotGet(d, _) | IrOp::Unary(d, _, _) | IrOp::Binary(d, _, _, _) => {
                defs.insert(*d, op);
            }
            IrOp::SlotSet(..) => {}
            _ => return None,
        }
    }
    fn build(
        v: ValId,
        defs: &HashMap<ValId, &IrOp>,
        slot_vals: &HashMap<u32, ValId>,
        f: &IrFunc,
        depth: usize,
    ) -> Option<IrExpr> {
        if depth > 48 {
            return None;
        }
        match defs.get(&v)? {
            IrOp::ConstI32(_, c) => Some(IrExpr::Const(*c)),
            IrOp::SlotGet(_, s) => {
                if (s.0 as usize) < f.params.len() {
                    Some(IrExpr::Var(s.0 as usize))
                } else if let Some(&sv) = slot_vals.get(&s.0) {
                    build(sv, defs, slot_vals, f, depth + 1)
                } else {
                    Some(IrExpr::Var(s.0 as usize))
                }
            }
            IrOp::Unary(_, ir::UnOp::Neg, a) => Some(IrExpr::Sub(
                Box::new(IrExpr::Const(0)),
                Box::new(build(*a, defs, slot_vals, f, depth + 1)?),
            )),
            IrOp::Binary(_, b, a, x) => {
                let la = build(*a, defs, slot_vals, f, depth + 1)?;
                let lb = build(*x, defs, slot_vals, f, depth + 1)?;
                match b {
                    ir::IrBinOp::Add => Some(IrExpr::Add(Box::new(la), Box::new(lb))),
                    ir::IrBinOp::Sub => Some(IrExpr::Sub(Box::new(la), Box::new(lb))),
                    ir::IrBinOp::Mul => Some(IrExpr::Mul(Box::new(la), Box::new(lb))),
                    ir::IrBinOp::And => Some(IrExpr::BitAnd(Box::new(la), Box::new(lb))),
                    ir::IrBinOp::Or => Some(IrExpr::BitOr(Box::new(la), Box::new(lb))),
                    ir::IrBinOp::Xor => Some(IrExpr::BitXor(Box::new(la), Box::new(lb))),
                    ir::IrBinOp::Shl => match lb {
                        IrExpr::Const(k) => Some(IrExpr::Shl(Box::new(la), (k as u32) & 31)),
                        _ => None,
                    },
                    ir::IrBinOp::ShrS => match lb {
                        IrExpr::Const(k) => Some(IrExpr::ShrS(Box::new(la), (k as u32) & 31)),
                        _ => None,
                    },
                    ir::IrBinOp::ShrU => match lb {
                        IrExpr::Const(k) => Some(IrExpr::ShrU(Box::new(la), (k as u32) & 31)),
                        _ => None,
                    },
                    _ => None,
                }
            }
            _ => None,
        }
    }
    let mut slot_vals = HashMap::new();
    for op in &f.body.ops {
        if let IrOp::SlotSet(s, v) = op {
            slot_vals.insert(s.0, *v);
        }
    }
    let expr = build(root, &defs, &slot_vals, f, 0)?;
    Some(expr_dag_stats(&expr))
}

/// Lowers and verifies a `.Wrela` `Program` into an `IrModule` (before/after optimization).
pub fn lower_to_ir(prog: &Program, opts: &CompileOptions) -> Result<(IrModule, OptStats), String> {
    lower_to_ir_with_flags(prog, opts, OptFlags::default())
}

/// Lowers and verifies a `.Wrela` `Program` into an `IrModule` with explicit per-pass `OptFlags`.
pub fn lower_to_ir_with_flags(
    prog: &Program,
    opts: &CompileOptions,
    flags: OptFlags,
) -> Result<(IrModule, OptStats), String> {
    let expanded = comptime::expand_ast_comptime(prog)?;
    effects::check_program_effects(&expanded)?;
    let diff_fns: Vec<String> = expanded
        .fns
        .iter()
        .filter(|f| f.diff_hint)
        .map(|f| f.name.clone())
        .collect();
    let desugared = desugar_to_core(&expanded, opts.bounds_checked)?;
    let mut ir_mod = lower_core_to_ir(&desugared.core, &desugared.layout)?;
    if !diff_fns.is_empty() {
        synthesize_diff_funcs(&mut ir_mod, &diff_fns)?;
    }
    synthesize_bounds_funcs(&mut ir_mod)?;
    synthesize_adjoint_funcs(&mut ir_mod)?;
    reversible::synthesize_reversible_steps(&mut ir_mod)?;
    verify_module(&ir_mod)?;

    let opt_stats = if opts.opt_level == OptLevel::O2 {
        let s = optimize_ir_module_with_flags(&mut ir_mod, opts.profile, flags, opts.bounds_checked)?;
        verify_module(&ir_mod)?;
        s
    } else {
        OptStats::default()
    };
    let n_resolved = comptime::resolve_inline_ir_queries(&mut ir_mod)?;
    comptime::verify_ir_comptime_asserts(&expanded, &ir_mod)?;
    if n_resolved > 0 {
        ir_opt::post_comptime_cleanup(&mut ir_mod, opts.opt_level == OptLevel::O2);
        verify_module(&ir_mod)?;
    }
    Ok((ir_mod, opt_stats))
}

/// Compiles a verified `IrModule` directly to audited freestanding WASM (used by both
/// surface `.Wrela` and `Wrela-Micro` Tier-1 lowering).
pub fn compile_ir_module(
    ir_mod: IrModule,
    opts: &CompileOptions,
) -> Result<CompileOutput, String> {
    compile_ir_module_with_flags(ir_mod, opts, OptFlags::default())
}

pub fn compile_ir_module_with_flags(
    ir_mod: IrModule,
    opts: &CompileOptions,
    flags: OptFlags,
) -> Result<CompileOutput, String> {
    compile_ir_module_with_flags_and_asserts(ir_mod, opts, flags, &Program::default())
}

fn compile_ir_module_with_flags_and_asserts(
    mut ir_mod: IrModule,
    opts: &CompileOptions,
    flags: OptFlags,
    prog_for_asserts: &Program,
) -> Result<CompileOutput, String> {
    verify_module(&ir_mod)?;
    let is_pure_mod = ir_mod.buffers.is_empty() && ir_mod.memory_pages.is_none();

    // Snapshot pre-egraph pure kernel stats (after inlining non-query helpers if any)
    let mut base_stats: HashMap<String, (usize, usize, usize)> = HashMap::new();
    if is_pure_mod {
        // Inline non-exported helpers cleanly in `ir_mod` when pure stateless module
        // (NEVER inline `__wrela_ir_q__*` Stage-2 reflection stubs!)
        for f in &mut ir_mod.funcs {
            if !f.exported && !f.name.starts_with("__wrela_ir_q__") {
                f.inline_hint = true;
            }
        }
        let mut inlined_pre = ir_mod.clone();
        ir_opt::inline_only_for_stats(&mut inlined_pre);
        for f in &inlined_pre.funcs {
            if f.exported {
                if let Some(st) = pure_fn_dag_stats(f) {
                    base_stats.insert(f.name.clone(), st);
                }
            }
        }
    }

    let optimize = opts.opt_level == OptLevel::O2;
    let opt_stats = if optimize {
        let s = optimize_ir_module_with_flags(&mut ir_mod, opts.profile, flags, opts.bounds_checked)?;
        verify_module(&ir_mod)?;
        s
    } else {
        OptStats::default()
    };
    let n_resolved = comptime::resolve_inline_ir_queries(&mut ir_mod)?;
    comptime::verify_ir_comptime_asserts(prog_for_asserts, &ir_mod)?;
    if n_resolved > 0 {
        ir_opt::post_comptime_cleanup(&mut ir_mod, optimize);
        verify_module(&ir_mod)?;
    }

    let mut pure_kernels = Vec::new();
    if is_pure_mod && !base_stats.is_empty() {
        for f in &ir_mod.funcs {
            if f.exported {
                if let Some(&(b_ops, b_muls, b_cost)) = base_stats.get(&f.name) {
                    let (o_ops, o_muls, o_cost) = pure_fn_dag_stats(f).unwrap_or((b_ops, b_muls, b_cost));
                    pure_kernels.push(PureKernelStat {
                        name: f.name.clone(),
                        base_ops: b_ops,
                        base_muls: b_muls,
                        base_cost: b_cost,
                        opt_ops: o_ops,
                        opt_muls: o_muls,
                        opt_cost: o_cost,
                        wasm_ops: 0,
                    });
                }
            }
        }
    }

    let emitted = emit_ir_module(&ir_mod, optimize)?;
    let audit = if opts.run_audit {
        let rep = audit_wasm(&emitted.wasm_bytes)?;
        if !rep.is_compliant() {
            return Err(format!(
                "WASM audit failed: fp={}, div={}, nondet={}, hermetic={}, imports={:?}, ops={:?}",
                rep.forbidden_fp,
                rep.forbidden_div,
                rep.forbidden_nondet,
                rep.forbidden_hermetic,
                rep.imports,
                rep.forbidden_ops
            ));
        }
        Some(rep)
    } else {
        None
    };

    let layout = ir_mod.layout;
    let buffers = layout.buffers.clone();
    let total_mem_bytes = layout.total_mem_bytes;
    let egraph_hits = opt_stats.egraph_hits;
    let egraph_muls_saved = opt_stats.egraph_muls_saved;

    Ok(CompileOutput {
        wasm_bytes: emitted.wasm_bytes,
        n_funcs: emitted.n_funcs,
        total_insns: emitted.total_insns,
        layout,
        buffers,
        total_mem_bytes,
        opt_stats,
        egraph_hits,
        egraph_muls_saved,
        pure_kernels,
        audit,
    })
}

pub fn compile_program(prog: &Program, opts: &CompileOptions) -> Result<CompileOutput, String> {
    compile_program_with_flags(prog, opts, OptFlags::default())
}

pub fn compile_program_with_flags(
    prog: &Program,
    opts: &CompileOptions,
    flags: OptFlags,
) -> Result<CompileOutput, String> {
    let expanded = comptime::expand_ast_comptime(prog)?;
    effects::check_program_effects(&expanded)?;
    let diff_fns: Vec<String> = expanded
        .fns
        .iter()
        .filter(|f| f.diff_hint)
        .map(|f| f.name.clone())
        .collect();
    let desugared = desugar_to_core(&expanded, opts.bounds_checked)?;
    let mut ir_mod = lower_core_to_ir(&desugared.core, &desugared.layout)?;
    if !diff_fns.is_empty() {
        synthesize_diff_funcs(&mut ir_mod, &diff_fns)?;
    }
    synthesize_bounds_funcs(&mut ir_mod)?;
    synthesize_adjoint_funcs(&mut ir_mod)?;
    reversible::synthesize_reversible_steps(&mut ir_mod)?;
    let out = compile_ir_module_with_flags_and_asserts(ir_mod, opts, flags, &expanded)?;
    Ok(out)
}

pub fn compile_file(path: &Path, opts: &CompileOptions) -> Result<CompileOutput, String> {
    compile_file_with_flags(path, opts, OptFlags::default())
}

pub fn compile_file_with_flags(
    path: &Path,
    opts: &CompileOptions,
    flags: OptFlags,
) -> Result<CompileOutput, String> {
    let prog = load_program(path)?;
    compile_program_with_flags(&prog, opts, flags)
}

pub fn compile_source(
    src: &str,
    name: &str,
    opts: &CompileOptions,
) -> Result<CompileOutput, String> {
    compile_source_with_flags(src, name, opts, OptFlags::default())
}

pub fn compile_source_with_flags(
    src: &str,
    name: &str,
    opts: &CompileOptions,
    flags: OptFlags,
) -> Result<CompileOutput, String> {
    let prog = parse_source(src, name)?;
    compile_program_with_flags(&prog, opts, flags)
}

/// Parse, desugar, lower, and (if `-O2`) optimize a `.Wrela` source string into a verified `IrModule`.
pub fn compile_source_to_ir(
    src: &str,
    name: &str,
    opts: &CompileOptions,
) -> Result<IrModule, String> {
    let prog = parse_source(src, name)?;
    let (ir_mod, _) = lower_to_ir(&prog, opts)?;
    Ok(ir_mod)
}

/// Compile a `.Wrela` entry source completely in memory using a virtual filesystem map
/// for `use "..."` resolution — zero filesystem I/O (designed for host + nested inner sandboxes).
pub fn compile_in_memory(
    entry_name: &str,
    entry_src: &str,
    vfs: &HashMap<String, String>,
    opts: &CompileOptions,
) -> Result<CompileOutput, String> {
    let prog = load_program_in_memory(entry_name, entry_src, vfs)?;
    compile_program(&prog, opts)
}
