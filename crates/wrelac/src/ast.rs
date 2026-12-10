//! Abstract Syntax Tree for Wrela (`.Wrela`).
//!
//! Pure integer / fixed-point / SIMD128 language targeting freestanding
//! WebAssembly with zero floating-point operations, zero hardware division or
//! remainder, and zero external imports.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    pub file: String,
    pub line: u32,
    pub col: u32,
}

impl Span {
    pub fn new(file: impl Into<String>, line: u32, col: u32) -> Self {
        Self {
            file: file.into(),
            line,
            col,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.line > 0
    }

    pub fn format_prefix(&self) -> String {
        if self.is_valid() {
            format!("{}:{}:{}", self.file, self.line, self.col)
        } else if !self.file.is_empty() {
            self.file.clone()
        } else {
            "<unknown>".into()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ownership {
    Copy,   // Freely copyable and droppable (default)
    Affine, // Non-copyable (at-most-once use), droppable
    Linear, // Non-copyable and non-droppable (must be consumed exactly once)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FnKind {
    Normal,
    Reversible, // Janus-style bijective statements (`^=`, `+=`, `-=`, odd `*=`, `swap`); synthesizes `inv_<name>`
    Consume,    // Explicitly consumes/destructures `linear` struct parameters
    Init,       // Initialization function allowed to populate `table buffer` segments
    Pure,       // Zero memory reads/writes; may only call `@pure` functions
    Step,       // Simulation step: reads input/table/state/scratch, mutates state/scratch; NO output writes, NO eval access
    Observe,    // Observer-pure: reads state/input/table/scratch, writes output/scratch; NO state writes, NO eval access
    Eval,       // Host-only evaluation: reads state/input/table/output/eval/scratch, writes eval/scratch; NO state/output writes
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BufferSegment {
    State,
    Input,
    Table,
    Output,
    Eval,
    Scratch,
}

impl BufferSegment {
    pub fn as_str(&self) -> &'static str {
        match self {
            BufferSegment::State => "state",
            BufferSegment::Input => "input",
            BufferSegment::Table => "table",
            BufferSegment::Output => "output",
            BufferSegment::Eval => "eval",
            BufferSegment::Scratch => "scratch",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RevOpKind {
    XorEq,
    AddEq,
    SubEq,
    MulEq,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Type {
    I32,
    I64,
    V128,
    U8,
    U16,
    Fix16, // Auto-widening Q16 fixed-point (i32): `a * b` lowers to `i32((i64(a) * i64(b)) >> 16)`
    Q15,   // Unit-range [-1, +1) Q15 fixed-point (i32 storage or i16x8 SIMD): `a * b` -> `(a*b) >> 15`
    Q12,   // Q12 fixed-point (i32): `a * b` -> `i32((i64(a) * i64(b)) >> 12)`
    Bam16, // Binary Angular Measurement mod 2^16 (explicit wrapping angle in i32)
    Void,
    Struct(String),
    Ref(Box<Type>),      // Read-only borrow `&T`
    RefMut(Box<Type>),   // Exclusive mutable borrow `&mut T`
    Slice(Box<Type>),    // Read-only typed buffer slice `&[T]` (lowers to i32 base address)
    SliceMut(Box<Type>), // Exclusive mutable typed buffer slice `&mut [T]` (lowers to i32 base address)
}

impl Type {
    pub fn fixed_frac_bits(&self) -> Option<u32> {
        match self {
            Type::Fix16 => Some(16),
            Type::Q15 => Some(15),
            Type::Q12 => Some(12),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SoaDef {
    pub segment: BufferSegment,
    pub name: String,
    pub len: Expr,
    pub fields: Vec<(String, Type)>,
    pub align: Option<u32>,
    pub span: Span,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct StructDef {
    pub ownership: Ownership,
    pub name: String,
    pub fields: Vec<(String, Type)>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct EnumVariant {
    pub name: String,
    pub fields: Vec<Type>,
}

#[derive(Debug, Clone)]
pub struct EnumDef {
    pub ownership: Ownership,
    pub name: String,
    pub variants: Vec<EnumVariant>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct MatchArm {
    pub enum_name: String,
    pub variant: String,
    pub bindings: Vec<String>,
    pub body: Block,
}

#[derive(Debug, Clone)]
pub struct ConstDef {
    pub name: String,
    pub ty: Type,
    pub expr: Expr,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct BufferDef {
    pub segment: BufferSegment,
    pub name: String,
    pub dims: Vec<Expr>,
    pub elem_ty: Type,
    pub align: Option<u32>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    ShrS, // >>  (signed arithmetic shift right)
    ShrU, // >>> (unsigned logical shift right)
    Eq,
    Ne,
    LtS,
    LeS,
    GtS,
    GeS,
    LogAnd,
    LogOr,
}

#[derive(Debug, Clone)]
pub enum Expr {
    Int(i64),
    Var(String),
    Neg(Box<Expr>),
    Ref(Box<Expr>),    // &x (shared read-only borrow)
    RefMut(Box<Expr>), // &mut x (exclusive mutable borrow)
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
    StructLit(String, Vec<(String, Expr)>),
    EnumLit(String, String, Vec<Expr>),
    Field(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    IfExpr {
        cond: Box<Expr>,
        then_blk: Block,
        else_blk: Block,
    },
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
    },
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Let {
        name: String,
        ty: Option<Type>,
        expr: Expr,
    },
    Assign {
        name: String,
        expr: Expr,
    },
    AssignPlace {
        target: Expr,
        expr: Expr,
    },
    RevOp {
        op: RevOpKind,
        target: Expr,
        rhs: Expr,
    },
    Swap {
        a: Expr,
        b: Expr,
    },
    If {
        cond: Expr,
        then_blk: Block,
        else_blk: Option<Block>,
    },
    While {
        cond: Expr,
        body: Block,
        unroll: Option<u32>,
    },
    For {
        var: String,
        start: Expr,
        end: Expr,
        body: Block,
        parallel: bool,
        unroll: Option<u32>,
    },
    /// Compile-time field unrolling: `comptime_for f in @fields(StructOrSoa) { ... }`.
    ComptimeFor {
        var: String,
        target: String,
        body: Block,
    },
    Break,
    Return(Option<Expr>),
    ExprStmt(Expr),
}

#[derive(Debug, Clone)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub tail: Option<Box<Expr>>,
}

/// Orthogonal, opt-in algebraic and circuit capability flags verified on `IrFunc`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CircuitCaps {
    /// `@comb`: acyclic, branchless (`Select`), zero `state` writes.
    pub comb: bool,
    /// `@linear`: ring `+`, `-`, `*const`, `fwht8`, constant shifts (no `min`/`max`/data branches).
    pub linear: bool,
    /// `@tropical`: `min`, `max`, `abs`, `clamp`, `+` (non-overflowing), compare.
    pub tropical: bool,
    /// `@lut4`: pure sub-DAG with <= 4 unknown input bits and 8-bit output.
    pub lut4: bool,
    /// `@reversible_step`: total reversibility on `(S, H)` via Feistel + minimal entropy stack `H`.
    pub reversible_step: bool,
    /// `@fuse_ticks(K)`: multi-tick temporal fusion over `K` fixed substeps (`2 <= K <= 8`).
    pub fuse_ticks: Option<u32>,
    /// `@slice(out1, out2, ...)`: emit a COI-sliced query entry point for the named output buffers.
    pub slice_outputs: Vec<String>,
    /// `@bounds_fn`: synthesize a single-step interval bound kernel `bounds_<name>`.
    pub bounds_fn: bool,
    /// `@adjoint`: synthesize a reverse-mode `i64` (Q32) adjoint kernel `adjoint_<name>`.
    pub adjoint: bool,
    /// `comptime fn`: executable at compile time via `ir::Interpreter`.
    pub comptime_fn: bool,
}

#[derive(Debug, Clone)]
pub struct FnDef {
    pub exported: bool,
    pub inline_hint: bool,
    pub diff_hint: bool,
    pub kind: FnKind,
    pub caps: CircuitCaps,
    pub name: String,
    pub params: Vec<(String, Type)>,
    pub ret: Type,
    pub body: Block,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ComptimeAssert {
    pub cond: Expr,
    pub msg: String,
    pub span: Span,
}

#[derive(Debug, Clone, Default)]
pub struct Program {
    pub imports: Vec<String>,
    pub memory_pages: Option<u32>,
    pub consts: Vec<ConstDef>,
    pub buffers: Vec<BufferDef>,
    pub soas: Vec<SoaDef>,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    pub fns: Vec<FnDef>,
    pub comptime_asserts: Vec<ComptimeAssert>,
}
