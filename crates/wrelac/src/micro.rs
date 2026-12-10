//! `Wrela-Micro` — Compact Dual-Tier Typed Synthesis IR (`wrelac/src/micro.rs`).
//!
//! A closed, total, stack-typed postfix simulation expression ISA (~31 opcodes) designed
//! for direct neural program synthesis, online calibration, and 3D keypad authoring:
//!   - **By-construction validity:** `is_valid_next_op` and `MicroDecodeState::is_valid_next_op`
//!     enforce stack safety, `(L, T, M)` physical dimensional consistency, and canonical
//!     redundancy pruning (0% syntax/type/dimension errors).
//!   - **Tier 0 (`eval_tier0` / `rollout_tier0` / `fingerprint_tier0`):** Zero-compile Rust
//!     evaluator (~20 ns/step, ~80 ns 4-probe fingerprint) + dual-number parameter fitting
//!     (`fit_params_dual`) matching `diff.rs` Q16 dual semantics.
//!   - **Tier 1 (`lower_micro_to_ir` -> `compile_ir_module`):** Direct lowering into `ir::IrModule`
//!     -> `ir_opt` (`egg`) -> freestanding audited WASM (`0 FP / 0 DIV / 0 imports`) with
//!     **0 LSB bit-exact parity** against Tier 0!

use serde::{Deserialize, Serialize};

use crate::ast::{BufferSegment, FnKind, Type};
use crate::desugar::{BufferLayout, MemoryLayout, SegmentRange};
use crate::ir::*;

/// Number of free scalar Q16 parameter slots (`PushParam(0..8)`).
pub const MICRO_NUM_PARAMS: usize = 8;

/// Physical dimension exponents `(L, T, M)` for dimensional analysis in `Wrela-Micro`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Dim(pub i8, pub i8, pub i8);

impl Dim {
    pub const SCALAR: Self = Self(0, 0, 0);
    pub const LENGTH: Self = Self(1, 0, 0);
    pub const VELOCITY: Self = Self(1, -1, 0);
    pub const ACCEL: Self = Self(1, -2, 0);
    pub const MASS: Self = Self(0, 0, 1);
    pub const INV_T: Self = Self(0, -1, 0);
    pub const INV_T2: Self = Self(0, -2, 0);
    pub const FORCE: Self = Self(1, -2, 1);

    /// Product of two physical quantities (`Q16Mul`), returning `None` if exponents exceed `[-4, 4]`.
    pub const fn mul(self, rhs: Self) -> Option<Self> {
        let l = self.0 as i16 + rhs.0 as i16;
        let t = self.1 as i16 + rhs.1 as i16;
        let m = self.2 as i16 + rhs.2 as i16;
        if l < -4 || l > 4 || t < -4 || t > 4 || m < -4 || m > 4 {
            None
        } else {
            Some(Self(l as i8, t as i8, m as i8))
        }
    }
}

/// Stack slot dimension tag: either a concrete `(L, T, M)` dimension or polymorphic zero (`PushConst(0)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DimTag {
    Exact(Dim),
    /// Exact zero constant (`0`) can conform to any physical dimension in comparisons/additions.
    Zero,
}

impl DimTag {
    pub const fn unify(self, rhs: Self) -> Option<Self> {
        match (self, rhs) {
            (DimTag::Zero, other) | (other, DimTag::Zero) => Some(other),
            (DimTag::Exact(a), DimTag::Exact(b)) => {
                if a.0 == b.0 && a.1 == b.1 && a.2 == b.2 {
                    Some(DimTag::Exact(a))
                } else {
                    None
                }
            }
        }
    }

    pub const fn matches_exact(self, target: Dim) -> bool {
        match self {
            DimTag::Zero => true,
            DimTag::Exact(d) => d.0 == target.0 && d.1 == target.1 && d.2 == target.2,
        }
    }

    pub const fn mul(self, rhs: Self) -> Option<Self> {
        match (self, rhs) {
            (DimTag::Zero, _) | (_, DimTag::Zero) => Some(DimTag::Zero),
            (DimTag::Exact(a), DimTag::Exact(b)) => match a.mul(b) {
                Some(d) => Some(DimTag::Exact(d)),
                None => None,
            },
        }
    }
}

/// Default physical dimensions for the 8 free scalar parameter slots `Param(0..8)`:
///   - `0, 1`: Acceleration (`L T^-2`, e.g. gravity, constant wind/thrust)
///   - `2, 3`: Inverse time (`T^-1`, e.g. linear velocity drag `vy * p2 -> ACCEL`)
///   - `4, 5`: Inverse time squared (`T^-2`, e.g. spring stiffness `x * p4 -> ACCEL`)
///   - `6, 7`: Dimensionless scalar (`1`, e.g. thermal/logic ratios)
pub const DEFAULT_PARAM_DIMS: [Dim; MICRO_NUM_PARAMS] = [
    Dim::ACCEL,
    Dim::ACCEL,
    Dim::INV_T,
    Dim::INV_T,
    Dim::INV_T2,
    Dim::INV_T2,
    Dim::SCALAR,
    Dim::SCALAR,
];

/// Fixed Q16 simulation state tuple read by `Wrela-Micro` expressions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MicroState {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub vx: i32,
    pub vy: i32,
    pub vz: i32,
    pub mass: i32,
    pub temp: i32,
    pub charge: i32,
}

impl MicroState {
    pub fn to_array(self) -> [i32; 9] {
        [
            self.x, self.y, self.z, self.vx, self.vy, self.vz, self.mass, self.temp, self.charge,
        ]
    }
}

/// Output force/flux/logic deltas accumulated by a `Wrela-Micro` program.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MicroDeltas {
    pub ax: i32,
    pub ay: i32,
    pub az: i32,
    pub d_heat: i32,
    pub gate: i32,
}

impl MicroDeltas {
    pub fn to_array(self) -> [i32; 5] {
        [self.ax, self.ay, self.az, self.d_heat, self.gate]
    }
}

/// Closed, total, fixed-point stack-RPN simulation opcode set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MicroOp {
    // Nullary state/constant pushes (+1 stack)
    PushX,
    PushY,
    PushZ,
    PushVx,
    PushVy,
    PushVz,
    PushMass,
    PushTemp,
    PushCharge,
    PushConst(i32),
    PushParam(u8),
    // Unary fixed-point ops (0 stack, req >= 1)
    Neg,
    Abs,
    Shr1,
    Shr2,
    Shr4,
    Shr5,
    // Binary fixed-point / comparison ops (-1 stack, req >= 2)
    Add,
    Sub,
    Q16Mul,
    Min,
    Max,
    SatAdd,
    SatSub,
    StepGt, // (a > b) ? 65536 : 0
    // Ternary ops (-2 stack, req >= 3)
    Select, // (cond != 0) ? t : f  (stack: cond, t, f -> res)
    Clamp,  // clamp(x, lo, hi)      (stack: x, lo, hi -> res)
    // Effect sinks (-1 stack, req >= 1)
    AddAx,
    AddAy,
    AddAz,
    AddHeat,
    SetGate,
}

impl MicroOp {
    /// Minimum stack depth required before executing this opcode.
    pub const fn min_stack(self) -> usize {
        match self {
            MicroOp::PushX
            | MicroOp::PushY
            | MicroOp::PushZ
            | MicroOp::PushVx
            | MicroOp::PushVy
            | MicroOp::PushVz
            | MicroOp::PushMass
            | MicroOp::PushTemp
            | MicroOp::PushCharge
            | MicroOp::PushConst(_)
            | MicroOp::PushParam(_) => 0,
            MicroOp::Neg
            | MicroOp::Abs
            | MicroOp::Shr1
            | MicroOp::Shr2
            | MicroOp::Shr4
            | MicroOp::Shr5
            | MicroOp::AddAx
            | MicroOp::AddAy
            | MicroOp::AddAz
            | MicroOp::AddHeat
            | MicroOp::SetGate => 1,
            MicroOp::Add
            | MicroOp::Sub
            | MicroOp::Q16Mul
            | MicroOp::Min
            | MicroOp::Max
            | MicroOp::SatAdd
            | MicroOp::SatSub
            | MicroOp::StepGt => 2,
            MicroOp::Select | MicroOp::Clamp => 3,
        }
    }

    /// Net stack depth change (`+1`, `0`, `-1`, `-2`).
    pub const fn stack_delta(self) -> isize {
        match self {
            MicroOp::PushX
            | MicroOp::PushY
            | MicroOp::PushZ
            | MicroOp::PushVx
            | MicroOp::PushVy
            | MicroOp::PushVz
            | MicroOp::PushMass
            | MicroOp::PushTemp
            | MicroOp::PushCharge
            | MicroOp::PushConst(_)
            | MicroOp::PushParam(_) => 1,
            MicroOp::Neg
            | MicroOp::Abs
            | MicroOp::Shr1
            | MicroOp::Shr2
            | MicroOp::Shr4
            | MicroOp::Shr5 => 0,
            MicroOp::Add
            | MicroOp::Sub
            | MicroOp::Q16Mul
            | MicroOp::Min
            | MicroOp::Max
            | MicroOp::SatAdd
            | MicroOp::SatSub
            | MicroOp::StepGt
            | MicroOp::AddAx
            | MicroOp::AddAy
            | MicroOp::AddAz
            | MicroOp::AddHeat
            | MicroOp::SetGate => -1,
            MicroOp::Select | MicroOp::Clamp => -2,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MicroProg {
    pub ops: Vec<MicroOp>,
}

impl MicroProg {
    pub fn new(ops: Vec<MicroOp>) -> Self {
        Self { ops }
    }

    /// Validates that `self` never underflows the stack, uses valid param indices,
    /// and terminates with empty stack (clean sinks).
    pub fn validate(&self) -> Result<(), String> {
        let mut depth: isize = 0;
        for (i, &op) in self.ops.iter().enumerate() {
            if let MicroOp::PushParam(p) = op {
                if (p as usize) >= MICRO_NUM_PARAMS {
                    return Err(format!(
                        "Wrela-Micro param index out of bounds at op {i}: Param({p}) >= {MICRO_NUM_PARAMS}"
                    ));
                }
            }
            if (depth as usize) < op.min_stack() {
                return Err(format!(
                    "Wrela-Micro stack underflow at op {i} ({op:?}): depth={depth}, need={}",
                    op.min_stack()
                ));
            }
            depth += op.stack_delta();
            if depth > 64 {
                return Err(format!("Wrela-Micro stack overflow at op {i}: depth={depth}"));
            }
        }
        if depth != 0 {
            return Err(format!(
                "Wrela-Micro program left {depth} unconsumed value(s) on stack"
            ));
        }
        Ok(())
    }

    /// Validates both stack discipline and strict `(L, T, M)` dimensional consistency.
    pub fn validate_dimensional(&self, param_dims: &[Dim; MICRO_NUM_PARAMS]) -> Result<(), String> {
        let mut st = MicroDecodeState::new(*param_dims, false);
        let total = self.ops.len();
        for (i, &op) in self.ops.iter().enumerate() {
            let rem = total - i;
            if !st.is_valid_next_op(op, rem) {
                return Err(format!(
                    "Wrela-Micro dimensional/stack violation at op {i} ({op:?}) with stack_depth={}",
                    st.depth()
                ));
            }
            st.push_op(op)?;
        }
        if st.depth() != 0 {
            return Err(format!(
                "Wrela-Micro program left {} unconsumed value(s) on stack",
                st.depth()
            ));
        }
        Ok(())
    }
}

/// Abstract stack item tracked during dimensionally-typed & canonical decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MicroStackItem {
    pub dim: DimTag,
    pub last_op: MicroOp,
    /// Structural hash of the sub-expression tree for canonical commutative ordering & identity pruning.
    pub expr_hash: u64,
    pub is_zero: bool,
    pub is_one_q16: bool,
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn op_tag(op: MicroOp) -> u64 {
    match op {
        MicroOp::PushX => 1,
        MicroOp::PushY => 2,
        MicroOp::PushZ => 3,
        MicroOp::PushVx => 4,
        MicroOp::PushVy => 5,
        MicroOp::PushVz => 6,
        MicroOp::PushMass => 7,
        MicroOp::PushTemp => 8,
        MicroOp::PushCharge => 9,
        MicroOp::PushConst(c) => 10u64.wrapping_add((c as u32 as u64) << 8),
        MicroOp::PushParam(p) => 11u64.wrapping_add((p as u64) << 8),
        MicroOp::Neg => 12,
        MicroOp::Abs => 13,
        MicroOp::Shr1 => 14,
        MicroOp::Shr2 => 15,
        MicroOp::Shr4 => 16,
        MicroOp::Shr5 => 17,
        MicroOp::Add => 18,
        MicroOp::Sub => 19,
        MicroOp::Q16Mul => 20,
        MicroOp::Min => 21,
        MicroOp::Max => 22,
        MicroOp::SatAdd => 23,
        MicroOp::SatSub => 24,
        MicroOp::StepGt => 25,
        MicroOp::Select => 26,
        MicroOp::Clamp => 27,
        MicroOp::AddAx => 28,
        MicroOp::AddAy => 29,
        MicroOp::AddAz => 30,
        MicroOp::AddHeat => 31,
        MicroOp::SetGate => 32,
    }
}

/// Stateful decoder enforcing stack safety, `(L, T, M)` dimensional analysis,
/// and optional canonical algebraic redundancy pruning.
#[derive(Debug, Clone)]
pub struct MicroDecodeState {
    pub param_dims: [Dim; MICRO_NUM_PARAMS],
    pub canonical_pruning: bool,
    stack: Vec<MicroStackItem>,
}

impl MicroDecodeState {
    pub fn new(param_dims: [Dim; MICRO_NUM_PARAMS], canonical_pruning: bool) -> Self {
        Self {
            param_dims,
            canonical_pruning,
            stack: Vec::with_capacity(16),
        }
    }

    pub fn depth(&self) -> usize {
        self.stack.len()
    }

    pub fn stack(&self) -> &[MicroStackItem] {
        &self.stack
    }

    /// Computes the resulting `MicroStackItem` (if any) when `op` is legal in the current state,
    /// or `None` if `op` violates stack bounds, `(L, T, M)` dimensional consistency, or canonical pruning.
    fn check_op(&self, op: MicroOp, remaining_tokens: usize) -> Option<Option<MicroStackItem>> {
        if !is_valid_next_op(op, self.stack.len(), remaining_tokens) {
            return None;
        }
        let sp = self.stack.len();
        match op {
            MicroOp::PushX | MicroOp::PushY | MicroOp::PushZ => Some(Some(MicroStackItem {
                dim: DimTag::Exact(Dim::LENGTH),
                last_op: op,
                expr_hash: mix64(op_tag(op)),
                is_zero: false,
                is_one_q16: false,
            })),
            MicroOp::PushVx | MicroOp::PushVy | MicroOp::PushVz => Some(Some(MicroStackItem {
                dim: DimTag::Exact(Dim::VELOCITY),
                last_op: op,
                expr_hash: mix64(op_tag(op)),
                is_zero: false,
                is_one_q16: false,
            })),
            MicroOp::PushMass => Some(Some(MicroStackItem {
                dim: DimTag::Exact(Dim::MASS),
                last_op: op,
                expr_hash: mix64(op_tag(op)),
                is_zero: false,
                is_one_q16: false,
            })),
            MicroOp::PushTemp | MicroOp::PushCharge => Some(Some(MicroStackItem {
                dim: DimTag::Exact(Dim::SCALAR),
                last_op: op,
                expr_hash: mix64(op_tag(op)),
                is_zero: false,
                is_one_q16: false,
            })),
            MicroOp::PushConst(c) => Some(Some(MicroStackItem {
                dim: if c == 0 { DimTag::Zero } else { DimTag::Exact(Dim::SCALAR) },
                last_op: op,
                expr_hash: mix64(op_tag(op)),
                is_zero: c == 0,
                is_one_q16: c == 65536,
            })),
            MicroOp::PushParam(p) => {
                if (p as usize) >= MICRO_NUM_PARAMS {
                    return None;
                }
                Some(Some(MicroStackItem {
                    dim: DimTag::Exact(self.param_dims[p as usize]),
                    last_op: op,
                    expr_hash: mix64(op_tag(op)),
                    is_zero: false,
                    is_one_q16: false,
                }))
            }
            MicroOp::Neg => {
                let a = self.stack[sp - 1];
                if self.canonical_pruning && (a.is_zero || matches!(a.last_op, MicroOp::Neg)) {
                    return None;
                }
                Some(Some(MicroStackItem {
                    dim: a.dim,
                    last_op: op,
                    expr_hash: mix64(op_tag(op) ^ a.expr_hash.rotate_left(7)),
                    is_zero: a.is_zero,
                    is_one_q16: false,
                }))
            }
            MicroOp::Abs => {
                let a = self.stack[sp - 1];
                if self.canonical_pruning
                    && (a.is_zero || matches!(a.last_op, MicroOp::Abs | MicroOp::Neg))
                {
                    return None;
                }
                Some(Some(MicroStackItem {
                    dim: a.dim,
                    last_op: op,
                    expr_hash: mix64(op_tag(op) ^ a.expr_hash.rotate_left(11)),
                    is_zero: a.is_zero,
                    is_one_q16: a.is_one_q16,
                }))
            }
            MicroOp::Shr1 | MicroOp::Shr2 | MicroOp::Shr4 | MicroOp::Shr5 => {
                let a = self.stack[sp - 1];
                if self.canonical_pruning && a.is_zero {
                    return None;
                }
                Some(Some(MicroStackItem {
                    dim: a.dim,
                    last_op: op,
                    expr_hash: mix64(op_tag(op) ^ a.expr_hash.rotate_left(5)),
                    is_zero: a.is_zero,
                    is_one_q16: false,
                }))
            }
            MicroOp::Add | MicroOp::SatAdd => {
                let a = self.stack[sp - 2];
                let b = self.stack[sp - 1];
                let dim = a.dim.unify(b.dim)?;
                if self.canonical_pruning {
                    if a.is_zero || b.is_zero {
                        return None;
                    }
                    // Canonical commutative ordering eliminates (a + b) vs (b + a) duplicates
                    if a.expr_hash > b.expr_hash {
                        return None;
                    }
                }
                Some(Some(MicroStackItem {
                    dim,
                    last_op: op,
                    expr_hash: mix64(op_tag(op) ^ a.expr_hash.rotate_left(3) ^ b.expr_hash.rotate_left(17)),
                    is_zero: a.is_zero && b.is_zero,
                    is_one_q16: false,
                }))
            }
            MicroOp::Sub | MicroOp::SatSub => {
                let a = self.stack[sp - 2];
                let b = self.stack[sp - 1];
                let dim = a.dim.unify(b.dim)?;
                if self.canonical_pruning {
                    if b.is_zero || a.expr_hash == b.expr_hash {
                        return None;
                    }
                }
                Some(Some(MicroStackItem {
                    dim,
                    last_op: op,
                    expr_hash: mix64(op_tag(op) ^ a.expr_hash.rotate_left(3) ^ b.expr_hash.rotate_left(19)),
                    is_zero: a.expr_hash == b.expr_hash,
                    is_one_q16: false,
                }))
            }
            MicroOp::Min | MicroOp::Max => {
                let a = self.stack[sp - 2];
                let b = self.stack[sp - 1];
                let dim = a.dim.unify(b.dim)?;
                if self.canonical_pruning {
                    if a.expr_hash >= b.expr_hash {
                        return None;
                    }
                }
                Some(Some(MicroStackItem {
                    dim,
                    last_op: op,
                    expr_hash: mix64(op_tag(op) ^ a.expr_hash.rotate_left(5) ^ b.expr_hash.rotate_left(23)),
                    is_zero: a.is_zero && b.is_zero,
                    is_one_q16: a.is_one_q16 && b.is_one_q16,
                }))
            }
            MicroOp::Q16Mul => {
                let a = self.stack[sp - 2];
                let b = self.stack[sp - 1];
                let dim = a.dim.mul(b.dim)?;
                if self.canonical_pruning {
                    if a.is_zero || b.is_zero || a.is_one_q16 || b.is_one_q16 {
                        return None;
                    }
                    if a.expr_hash > b.expr_hash {
                        return None;
                    }
                }
                Some(Some(MicroStackItem {
                    dim,
                    last_op: op,
                    expr_hash: mix64(op_tag(op) ^ a.expr_hash.rotate_left(9) ^ b.expr_hash.rotate_left(29)),
                    is_zero: a.is_zero || b.is_zero,
                    is_one_q16: a.is_one_q16 && b.is_one_q16,
                }))
            }
            MicroOp::StepGt => {
                let a = self.stack[sp - 2];
                let b = self.stack[sp - 1];
                let _ = a.dim.unify(b.dim)?;
                if self.canonical_pruning && a.expr_hash == b.expr_hash {
                    return None;
                }
                Some(Some(MicroStackItem {
                    dim: DimTag::Exact(Dim::SCALAR),
                    last_op: op,
                    expr_hash: mix64(op_tag(op) ^ a.expr_hash.rotate_left(13) ^ b.expr_hash.rotate_left(31)),
                    is_zero: false,
                    is_one_q16: false,
                }))
            }
            MicroOp::Select => {
                let c = self.stack[sp - 3];
                let t = self.stack[sp - 2];
                let f = self.stack[sp - 1];
                if !c.dim.matches_exact(Dim::SCALAR) {
                    return None;
                }
                let dim = t.dim.unify(f.dim)?;
                if self.canonical_pruning && (c.is_zero || t.expr_hash == f.expr_hash) {
                    return None;
                }
                Some(Some(MicroStackItem {
                    dim,
                    last_op: op,
                    expr_hash: mix64(
                        op_tag(op)
                            ^ c.expr_hash.rotate_left(3)
                            ^ t.expr_hash.rotate_left(13)
                            ^ f.expr_hash.rotate_left(27),
                    ),
                    is_zero: t.is_zero && f.is_zero,
                    is_one_q16: false,
                }))
            }
            MicroOp::Clamp => {
                let x = self.stack[sp - 3];
                let lo = self.stack[sp - 2];
                let hi = self.stack[sp - 1];
                let d1 = x.dim.unify(lo.dim)?;
                let dim = d1.unify(hi.dim)?;
                if self.canonical_pruning && (x.expr_hash == lo.expr_hash || x.expr_hash == hi.expr_hash) {
                    return None;
                }
                Some(Some(MicroStackItem {
                    dim,
                    last_op: op,
                    expr_hash: mix64(
                        op_tag(op)
                            ^ x.expr_hash.rotate_left(5)
                            ^ lo.expr_hash.rotate_left(15)
                            ^ hi.expr_hash.rotate_left(25),
                    ),
                    is_zero: x.is_zero && lo.is_zero && hi.is_zero,
                    is_one_q16: false,
                }))
            }
            MicroOp::AddAx | MicroOp::AddAy | MicroOp::AddAz => {
                let a = self.stack[sp - 1];
                if !a.dim.matches_exact(Dim::ACCEL) {
                    return None;
                }
                if self.canonical_pruning && a.is_zero {
                    return None;
                }
                Some(None)
            }
            MicroOp::AddHeat | MicroOp::SetGate => {
                let a = self.stack[sp - 1];
                if !a.dim.matches_exact(Dim::SCALAR) {
                    return None;
                }
                if self.canonical_pruning && op == MicroOp::AddHeat && a.is_zero {
                    return None;
                }
                Some(None)
            }
        }
    }

    pub fn is_valid_next_op(&self, op: MicroOp, remaining_tokens: usize) -> bool {
        self.check_op(op, remaining_tokens).is_some()
    }

    /// Computes a boolean validity mask over a candidate vocabulary for masked neural decoding.
    pub fn valid_op_mask(&self, vocab: &[MicroOp], remaining_tokens: usize) -> Vec<bool> {
        vocab
            .iter()
            .map(|&op| self.is_valid_next_op(op, remaining_tokens))
            .collect()
    }

    pub fn push_op(&mut self, op: MicroOp) -> Result<(), String> {
        let Some(res) = self.check_op(op, usize::MAX / 4) else {
            return Err(format!("invalid MicroOp {op:?} at stack_depth={}", self.stack.len()));
        };
        let pop_n = op.min_stack();
        let new_len = self.stack.len() - pop_n;
        self.stack.truncate(new_len);
        if let Some(item) = res {
            self.stack.push(item);
        }
        Ok(())
    }
}

/// Standard candidate opcode vocabulary (39 tokens: 9 state vars, 4 constants, 8 params,
/// 6 unary, 8 binary, 2 ternary, 5 sinks) for masked synthesis benchmarking.
pub fn default_micro_vocab() -> Vec<MicroOp> {
    vec![
        MicroOp::PushX,
        MicroOp::PushY,
        MicroOp::PushZ,
        MicroOp::PushVx,
        MicroOp::PushVy,
        MicroOp::PushVz,
        MicroOp::PushMass,
        MicroOp::PushTemp,
        MicroOp::PushCharge,
        MicroOp::PushConst(0),
        MicroOp::PushConst(65536),
        MicroOp::PushConst(-65536),
        MicroOp::PushConst(32768),
        MicroOp::PushParam(0),
        MicroOp::PushParam(1),
        MicroOp::PushParam(2),
        MicroOp::PushParam(3),
        MicroOp::PushParam(4),
        MicroOp::PushParam(5),
        MicroOp::PushParam(6),
        MicroOp::PushParam(7),
        MicroOp::Neg,
        MicroOp::Abs,
        MicroOp::Shr1,
        MicroOp::Shr2,
        MicroOp::Shr4,
        MicroOp::Shr5,
        MicroOp::Add,
        MicroOp::Sub,
        MicroOp::Q16Mul,
        MicroOp::Min,
        MicroOp::Max,
        MicroOp::SatAdd,
        MicroOp::SatSub,
        MicroOp::StepGt,
        MicroOp::Select,
        MicroOp::Clamp,
        MicroOp::AddAx,
        MicroOp::AddAy,
        MicroOp::AddAz,
        MicroOp::AddHeat,
        MicroOp::SetGate,
    ]
}

/// Returns whether `op` is legal given current `stack_depth` and `remaining_tokens`
/// (including `op` itself) so autoregressive neural decoding achieves 0% syntax/stack errors
/// and 0% deadlocks.
pub fn is_valid_next_op(op: MicroOp, stack_depth: usize, remaining_tokens: usize) -> bool {
    if let MicroOp::PushParam(p) = op {
        if (p as usize) >= MICRO_NUM_PARAMS {
            return false;
        }
    }
    if remaining_tokens == 0 || stack_depth < op.min_stack() {
        return false;
    }
    let next_depth = (stack_depth as isize + op.stack_delta()) as usize;
    if next_depth > 64 {
        return false;
    }
    // Exact necessary & sufficient reachability to depth 0 in `rem_after` tokens:
    //   - `rem_after == 0`: must already be at `next_depth == 0`.
    //   - `rem_after == 1`: final token MUST be a sink (`delta = -1`), so `next_depth == 1`.
    //   - `rem_after >= 2`: at most `rem_after - 1` ternary ops (`-2`) + 1 sink (`-1`) => `2*rem_after - 1`.
    let rem_after = remaining_tokens - 1;
    match rem_after {
        0 => next_depth == 0,
        1 => next_depth == 1,
        _ => next_depth <= rem_after.saturating_mul(2).saturating_sub(1),
    }
}

#[inline]
fn q16_mul(a: i32, b: i32) -> i32 {
    (((a as i64).wrapping_mul(b as i64)) >> 16) as i32
}

/// Tier-0 zero-compile bit-exact Q16 evaluator (~20 ns/call) with zero params.
pub fn eval_tier0(prog: &MicroProg, st: &MicroState) -> Result<MicroDeltas, String> {
    eval_tier0_with_params(prog, st, &[0; MICRO_NUM_PARAMS])
}

/// Tier-0 zero-compile bit-exact Q16 evaluator with 8 scalar Q16 parameter slots `Param(0..8)`.
pub fn eval_tier0_with_params(
    prog: &MicroProg,
    st: &MicroState,
    params: &[i32; MICRO_NUM_PARAMS],
) -> Result<MicroDeltas, String> {
    let mut stack = [0i32; 64];
    let mut sp = 0usize;
    let mut out = MicroDeltas::default();

    for &op in &prog.ops {
        if sp < op.min_stack() {
            return Err(format!("Wrela-Micro Tier-0 underflow on {op:?}"));
        }
        if (sp as isize + op.stack_delta()) > 64 {
            return Err(format!("Wrela-Micro Tier-0 stack overflow on {op:?}"));
        }
        match op {
            MicroOp::PushX => { stack[sp] = st.x; sp += 1; }
            MicroOp::PushY => { stack[sp] = st.y; sp += 1; }
            MicroOp::PushZ => { stack[sp] = st.z; sp += 1; }
            MicroOp::PushVx => { stack[sp] = st.vx; sp += 1; }
            MicroOp::PushVy => { stack[sp] = st.vy; sp += 1; }
            MicroOp::PushVz => { stack[sp] = st.vz; sp += 1; }
            MicroOp::PushMass => { stack[sp] = st.mass; sp += 1; }
            MicroOp::PushTemp => { stack[sp] = st.temp; sp += 1; }
            MicroOp::PushCharge => { stack[sp] = st.charge; sp += 1; }
            MicroOp::PushConst(c) => { stack[sp] = c; sp += 1; }
            MicroOp::PushParam(p) => {
                if (p as usize) >= MICRO_NUM_PARAMS {
                    return Err(format!("Wrela-Micro Tier-0 param out of range: {p}"));
                }
                stack[sp] = params[p as usize];
                sp += 1;
            }
            MicroOp::Neg => stack[sp - 1] = stack[sp - 1].wrapping_neg(),
            MicroOp::Abs => stack[sp - 1] = stack[sp - 1].wrapping_abs(),
            MicroOp::Shr1 => stack[sp - 1] >>= 1,
            MicroOp::Shr2 => stack[sp - 1] >>= 2,
            MicroOp::Shr4 => stack[sp - 1] >>= 4,
            MicroOp::Shr5 => stack[sp - 1] >>= 5,
            MicroOp::Add => { sp -= 1; stack[sp - 1] = stack[sp - 1].wrapping_add(stack[sp]); }
            MicroOp::Sub => { sp -= 1; stack[sp - 1] = stack[sp - 1].wrapping_sub(stack[sp]); }
            MicroOp::Q16Mul => { sp -= 1; stack[sp - 1] = q16_mul(stack[sp - 1], stack[sp]); }
            MicroOp::Min => { sp -= 1; stack[sp - 1] = stack[sp - 1].min(stack[sp]); }
            MicroOp::Max => { sp -= 1; stack[sp - 1] = stack[sp - 1].max(stack[sp]); }
            MicroOp::SatAdd => { sp -= 1; stack[sp - 1] = stack[sp - 1].saturating_add(stack[sp]); }
            MicroOp::SatSub => { sp -= 1; stack[sp - 1] = stack[sp - 1].saturating_sub(stack[sp]); }
            MicroOp::StepGt => {
                sp -= 1;
                stack[sp - 1] = if stack[sp - 1] > stack[sp] { 65536 } else { 0 };
            }
            MicroOp::Select => {
                let f = stack[sp - 1];
                let t = stack[sp - 2];
                let c = stack[sp - 3];
                sp -= 2;
                stack[sp - 1] = if c != 0 { t } else { f };
            }
            MicroOp::Clamp => {
                let hi = stack[sp - 1];
                let lo = stack[sp - 2];
                let x = stack[sp - 3];
                sp -= 2;
                stack[sp - 1] = x.max(lo).min(hi);
            }
            MicroOp::AddAx => { sp -= 1; out.ax = out.ax.wrapping_add(stack[sp]); }
            MicroOp::AddAy => { sp -= 1; out.ay = out.ay.wrapping_add(stack[sp]); }
            MicroOp::AddAz => { sp -= 1; out.az = out.az.wrapping_add(stack[sp]); }
            MicroOp::AddHeat => { sp -= 1; out.d_heat = out.d_heat.wrapping_add(stack[sp]); }
            MicroOp::SetGate => { sp -= 1; out.gate = stack[sp]; }
        }
    }
    if sp != 0 {
        return Err(format!("Wrela-Micro Tier-0 program left {sp} unconsumed value(s) on stack"));
    }
    Ok(out)
}

/// 4 diverse deterministic probe states for ~80 ns behavioral fingerprinting and deduplication.
pub const FINGERPRINT_PROBES: [MicroState; 4] = [
    MicroState {
        x: 65536, y: 131072, z: -32768,
        vx: 49152, vy: -98304, vz: 16384,
        mass: 65536, temp: 24576, charge: 16384,
    },
    MicroState {
        x: -163840, y: 32768, z: 98304,
        vx: -81920, vy: 65536, vz: -49152,
        mass: 131072, temp: -16384, charge: -32768,
    },
    MicroState {
        x: 196608, y: -65536, z: 16384,
        vx: 16384, vy: 114688, vz: 81920,
        mass: 32768, temp: 65536, charge: 0,
    },
    MicroState {
        x: 0, y: 262144, z: -131072,
        vx: -114688, vy: -16384, vz: 32768,
        mass: 98304, temp: 49152, charge: 65536,
    },
];

/// Default diverse non-zero probe parameters for fingerprinting parameterized programs.
pub const FINGERPRINT_PARAMS: [i32; MICRO_NUM_PARAMS] = [
    -642252, // ~ -9.80 Q16
    19661,   // ~  0.30 Q16
    -32768,  // ~ -0.50 Q16
    13107,   // ~  0.20 Q16
    -131072, // ~ -2.00 Q16
    49152,   // ~  0.75 Q16
    65536,   //    1.00 Q16
    -26214,  // ~ -0.40 Q16
];

/// Fast 4-probe behavioral 128-bit fingerprint (~80 ns) to deduplicate functionally equivalent
/// `Wrela-Micro` candidates before running expensive multi-tick rollouts.
pub fn fingerprint_tier0(prog: &MicroProg, params: &[i32; MICRO_NUM_PARAMS]) -> Result<u128, String> {
    let mut h0: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h1: u64 = 0x9e37_79b9_7f4a_7c15;
    for (pi, probe) in FINGERPRINT_PROBES.iter().enumerate() {
        let d = eval_tier0_with_params(prog, probe, params)?;
        for (di, &val) in d.to_array().iter().enumerate() {
            let v = (val as u32 as u64) ^ (((pi * 8 + di) as u64) << 32);
            h0 = mix64(h0 ^ v);
            h1 = mix64(h1.wrapping_add(v.wrapping_mul(0x517c_c1b7_2722_0a95)));
        }
    }
    Ok(((h1 as u128) << 64) | (h0 as u128))
}

/// Forward-mode Q16 dual-number evaluator (`diff.rs`-consistent) computing `(deltas, d_deltas / d_param[wrt])`.
pub fn eval_tier0_dual_param(
    prog: &MicroProg,
    st: &MicroState,
    params: &[i32; MICRO_NUM_PARAMS],
    wrt_param: usize,
) -> Result<(MicroDeltas, MicroDeltas), String> {
    if wrt_param >= MICRO_NUM_PARAMS {
        return Err(format!("wrt_param {wrt_param} out of range"));
    }
    let mut sv = [0i32; 64];
    let mut sd = [0i32; 64];
    let mut sp = 0usize;
    let mut ov = MicroDeltas::default();
    let mut od = MicroDeltas::default();

    for &op in &prog.ops {
        if sp < op.min_stack() {
            return Err(format!("Wrela-Micro dual underflow on {op:?}"));
        }
        if (sp as isize + op.stack_delta()) > 64 {
            return Err(format!("Wrela-Micro dual stack overflow on {op:?}"));
        }
        match op {
            MicroOp::PushX => { sv[sp] = st.x; sd[sp] = 0; sp += 1; }
            MicroOp::PushY => { sv[sp] = st.y; sd[sp] = 0; sp += 1; }
            MicroOp::PushZ => { sv[sp] = st.z; sd[sp] = 0; sp += 1; }
            MicroOp::PushVx => { sv[sp] = st.vx; sd[sp] = 0; sp += 1; }
            MicroOp::PushVy => { sv[sp] = st.vy; sd[sp] = 0; sp += 1; }
            MicroOp::PushVz => { sv[sp] = st.vz; sd[sp] = 0; sp += 1; }
            MicroOp::PushMass => { sv[sp] = st.mass; sd[sp] = 0; sp += 1; }
            MicroOp::PushTemp => { sv[sp] = st.temp; sd[sp] = 0; sp += 1; }
            MicroOp::PushCharge => { sv[sp] = st.charge; sd[sp] = 0; sp += 1; }
            MicroOp::PushConst(c) => { sv[sp] = c; sd[sp] = 0; sp += 1; }
            MicroOp::PushParam(p) => {
                if (p as usize) >= MICRO_NUM_PARAMS {
                    return Err(format!("param out of range: {p}"));
                }
                sv[sp] = params[p as usize];
                sd[sp] = if (p as usize) == wrt_param { 65536 } else { 0 };
                sp += 1;
            }
            MicroOp::Neg => {
                sv[sp - 1] = sv[sp - 1].wrapping_neg();
                sd[sp - 1] = sd[sp - 1].wrapping_neg();
            }
            MicroOp::Abs => {
                let neg = sv[sp - 1] < 0;
                sv[sp - 1] = sv[sp - 1].wrapping_abs();
                if neg {
                    sd[sp - 1] = sd[sp - 1].wrapping_neg();
                }
            }
            MicroOp::Shr1 => { sv[sp - 1] >>= 1; sd[sp - 1] >>= 1; }
            MicroOp::Shr2 => { sv[sp - 1] >>= 2; sd[sp - 1] >>= 2; }
            MicroOp::Shr4 => { sv[sp - 1] >>= 4; sd[sp - 1] >>= 4; }
            MicroOp::Shr5 => { sv[sp - 1] >>= 5; sd[sp - 1] >>= 5; }
            MicroOp::Add => {
                sp -= 1;
                sv[sp - 1] = sv[sp - 1].wrapping_add(sv[sp]);
                sd[sp - 1] = sd[sp - 1].wrapping_add(sd[sp]);
            }
            MicroOp::Sub => {
                sp -= 1;
                sv[sp - 1] = sv[sp - 1].wrapping_sub(sv[sp]);
                sd[sp - 1] = sd[sp - 1].wrapping_sub(sd[sp]);
            }
            MicroOp::Q16Mul => {
                sp -= 1;
                let (av, ad, bv, bd) = (sv[sp - 1], sd[sp - 1], sv[sp], sd[sp]);
                sv[sp - 1] = q16_mul(av, bv);
                sd[sp - 1] = q16_mul(av, bd).wrapping_add(q16_mul(ad, bv));
            }
            MicroOp::Min => {
                sp -= 1;
                if sv[sp] < sv[sp - 1] {
                    sv[sp - 1] = sv[sp];
                    sd[sp - 1] = sd[sp];
                }
            }
            MicroOp::Max => {
                sp -= 1;
                if sv[sp] > sv[sp - 1] {
                    sv[sp - 1] = sv[sp];
                    sd[sp - 1] = sd[sp];
                }
            }
            MicroOp::SatAdd => {
                sp -= 1;
                let s = (sv[sp - 1] as i64) + (sv[sp] as i64);
                let clamped = s < i32::MIN as i64 || s > i32::MAX as i64;
                sv[sp - 1] = sv[sp - 1].saturating_add(sv[sp]);
                sd[sp - 1] = if clamped { 0 } else { sd[sp - 1].wrapping_add(sd[sp]) };
            }
            MicroOp::SatSub => {
                sp -= 1;
                let s = (sv[sp - 1] as i64) - (sv[sp] as i64);
                let clamped = s < i32::MIN as i64 || s > i32::MAX as i64;
                sv[sp - 1] = sv[sp - 1].saturating_sub(sv[sp]);
                sd[sp - 1] = if clamped { 0 } else { sd[sp - 1].wrapping_sub(sd[sp]) };
            }
            MicroOp::StepGt => {
                sp -= 1;
                sv[sp - 1] = if sv[sp - 1] > sv[sp] { 65536 } else { 0 };
                sd[sp - 1] = 0;
            }
            MicroOp::Select => {
                let (fv, fd) = (sv[sp - 1], sd[sp - 1]);
                let (tv, td) = (sv[sp - 2], sd[sp - 2]);
                let cv = sv[sp - 3];
                sp -= 2;
                if cv != 0 {
                    sv[sp - 1] = tv;
                    sd[sp - 1] = td;
                } else {
                    sv[sp - 1] = fv;
                    sd[sp - 1] = fd;
                }
            }
            MicroOp::Clamp => {
                // Exact 2-step dual semantics of `x.max(lo).min(hi)` (matches `eval_tier0_with_params` even when `lo > hi`):
                let (hiv, hid) = (sv[sp - 1], sd[sp - 1]);
                let (lov, lod) = (sv[sp - 2], sd[sp - 2]);
                let (xv, xd) = (sv[sp - 3], sd[sp - 3]);
                sp -= 2;
                let (mv, md) = if xv >= lov { (xv, xd) } else { (lov, lod) };
                if mv <= hiv {
                    sv[sp - 1] = mv;
                    sd[sp - 1] = md;
                } else {
                    sv[sp - 1] = hiv;
                    sd[sp - 1] = hid;
                }
            }
            MicroOp::AddAx => { sp -= 1; ov.ax = ov.ax.wrapping_add(sv[sp]); od.ax = od.ax.wrapping_add(sd[sp]); }
            MicroOp::AddAy => { sp -= 1; ov.ay = ov.ay.wrapping_add(sv[sp]); od.ay = od.ay.wrapping_add(sd[sp]); }
            MicroOp::AddAz => { sp -= 1; ov.az = ov.az.wrapping_add(sv[sp]); od.az = od.az.wrapping_add(sd[sp]); }
            MicroOp::AddHeat => { sp -= 1; ov.d_heat = ov.d_heat.wrapping_add(sv[sp]); od.d_heat = od.d_heat.wrapping_add(sd[sp]); }
            MicroOp::SetGate => { sp -= 1; ov.gate = sv[sp]; od.gate = sd[sp]; }
        }
    }
    if sp != 0 {
        return Err(format!("Wrela-Micro dual program left {sp} unconsumed value(s) on stack"));
    }
    Ok((ov, od))
}

/// Fits the active `Param(u8)` slots in `prog` using forward-mode dual-number gradients
/// (`eval_tier0_dual_param`) against observed `(state, target_deltas)` pairs.
/// Returns `(fitted_params, initial_mse, final_mse)`.
pub fn fit_params_dual(
    prog: &MicroProg,
    samples: &[(MicroState, MicroDeltas)],
    init_params: [i32; MICRO_NUM_PARAMS],
    steps: usize,
    lr_f64: f64,
) -> Result<([i32; MICRO_NUM_PARAMS], f64, f64), String> {
    if samples.is_empty() {
        return Ok((init_params, 0.0, 0.0));
    }
    let mut active = [false; MICRO_NUM_PARAMS];
    for &op in &prog.ops {
        if let MicroOp::PushParam(p) = op {
            if (p as usize) < MICRO_NUM_PARAMS {
                active[p as usize] = true;
            }
        }
    }
    let mse_of = |p: &[i32; MICRO_NUM_PARAMS]| -> Result<f64, String> {
        let mut sum = 0.0f64;
        for (st, target) in samples {
            let pred = eval_tier0_with_params(prog, st, p)?;
            let pa = pred.to_array();
            let ta = target.to_array();
            for k in 0..5 {
                let err = (pa[k] as i64 - ta[k] as i64) as f64 / 65536.0;
                sum += err * err;
            }
        }
        Ok(sum / (samples.len() * 5) as f64)
    };

    let init_mse = mse_of(&init_params)?;
    let mut pf = [0.0f64; MICRO_NUM_PARAMS];
    let mut m1 = [0.0f64; MICRO_NUM_PARAMS];
    let mut m2 = [0.0f64; MICRO_NUM_PARAMS];
    for i in 0..MICRO_NUM_PARAMS {
        pf[i] = init_params[i] as f64 / 65536.0;
    }
    let mut cur_params = init_params;
    let beta1 = 0.85f64;
    let beta2 = 0.99f64;
    let eps = 1e-8f64;
    for step in 1..=steps {
        let mut grad = [0.0f64; MICRO_NUM_PARAMS];
        for p_idx in 0..MICRO_NUM_PARAMS {
            if !active[p_idx] {
                continue;
            }
            let mut g_sum = 0.0f64;
            for (st, target) in samples {
                let (pred, dpred) = eval_tier0_dual_param(prog, st, &cur_params, p_idx)?;
                let pa = pred.to_array();
                let da = dpred.to_array();
                let ta = target.to_array();
                for k in 0..5 {
                    let err = (pa[k] as i64 - ta[k] as i64) as f64 / 65536.0;
                    let dk = da[k] as f64 / 65536.0;
                    g_sum += 2.0 * err * dk;
                }
            }
            grad[p_idx] = g_sum / (samples.len() * 5) as f64;
        }
        let b1_corr = 1.0 - beta1.powi(step as i32);
        let b2_corr = 1.0 - beta2.powi(step as i32);
        let prog_frac = (step - 1) as f64 / (steps.max(1) as f64);
        let lr_t = lr_f64 * 0.5 * (1.0 + (std::f64::consts::PI * prog_frac).cos());
        for p_idx in 0..MICRO_NUM_PARAMS {
            if active[p_idx] && grad[p_idx].is_finite() {
                m1[p_idx] = beta1 * m1[p_idx] + (1.0 - beta1) * grad[p_idx];
                m2[p_idx] = beta2 * m2[p_idx] + (1.0 - beta2) * grad[p_idx] * grad[p_idx];
                let mh = m1[p_idx] / b1_corr;
                let vh = m2[p_idx] / b2_corr;
                let next_p = pf[p_idx] - lr_t * mh / (vh.sqrt() + eps);
                if next_p.is_finite() {
                    pf[p_idx] = next_p;
                    cur_params[p_idx] = (pf[p_idx] * 65536.0)
                        .round()
                        .clamp(i32::MIN as f64, i32::MAX as f64) as i32;
                }
            }
        }
    }
    let final_mse = mse_of(&cur_params)?;
    Ok((cur_params, init_mse, final_mse))
}

/// Tier-0 multi-tick Q16 physics integration rollout (`dt = 1/32 s`, bounce floor `floor_y`).
pub fn rollout_tier0(
    prog: &MicroProg,
    st: &mut MicroState,
    ticks: u32,
    floor_y: i32,
) -> Result<(), String> {
    rollout_tier0_with_params(prog, st, &[0; MICRO_NUM_PARAMS], ticks, floor_y)
}

/// Tier-0 multi-tick Q16 physics integration rollout with 8 scalar Q16 parameter slots.
pub fn rollout_tier0_with_params(
    prog: &MicroProg,
    st: &mut MicroState,
    params: &[i32; MICRO_NUM_PARAMS],
    ticks: u32,
    floor_y: i32,
) -> Result<(), String> {
    for _ in 0..ticks {
        let d = eval_tier0_with_params(prog, st, params)?;
        st.vx = st.vx.wrapping_add(d.ax >> 5);
        st.vy = st.vy.wrapping_add(d.ay >> 5);
        st.vz = st.vz.wrapping_add(d.az >> 5);
        st.x = st.x.wrapping_add(st.vx >> 5);
        st.y = st.y.wrapping_add(st.vy >> 5);
        st.z = st.z.wrapping_add(st.vz >> 5);
        st.temp = st.temp.wrapping_add(d.d_heat >> 5);
        if st.y < floor_y {
            st.y = floor_y;
            if st.vy < 0 {
                st.vy = (st.vy >> 1).wrapping_neg();
            }
        }
    }
    Ok(())
}

/// Tier-1 direct lowering: `MicroProg -> ir::IrModule` (zero text serialization!).
/// Uses zero-initialized parameter values; see `lower_micro_to_ir_with_params` for baked `Param(u8)` values.
pub fn lower_micro_to_ir(prog: &MicroProg) -> Result<IrModule, String> {
    lower_micro_to_ir_with_params(prog, &[0; MICRO_NUM_PARAMS])
}

/// Tier-1 direct lowering with baked Q16 scalar parameter values `params[0..8]`.
/// Exports:
///   - `eval_micro()`: reads `micro_in[0..9]`, writes `micro_out[0..5]` (`ax, ay, az, d_heat, gate`)
///   - `rollout_micro(ticks: i32, floor_y: i32)`: integrates `micro_state[0..9]` for `ticks` steps!
pub fn lower_micro_to_ir_with_params(
    prog: &MicroProg,
    params: &[i32; MICRO_NUM_PARAMS],
) -> Result<IrModule, String> {
    prog.validate()?;

    let state_base = 4096u32;
    let state_len = 9 * 4u32;
    let input_base = 4160u32;
    let input_len = 9 * 4u32;
    let output_base = 4224u32;
    let output_len = 5 * 4u32;

    let buf_layouts = vec![
        BufferLayout {
            segment: BufferSegment::State,
            name: "micro_state".into(),
            base: state_base,
            dims: vec![9],
            strides: vec![4],
            elem_ty: Type::I32,
            elem_size: 4,
            total_bytes: state_len,
        },
        BufferLayout {
            segment: BufferSegment::Input,
            name: "micro_in".into(),
            base: input_base,
            dims: vec![9],
            strides: vec![4],
            elem_ty: Type::I32,
            elem_size: 4,
            total_bytes: input_len,
        },
        BufferLayout {
            segment: BufferSegment::Output,
            name: "micro_out".into(),
            base: output_base,
            dims: vec![5],
            strides: vec![4],
            elem_ty: Type::I32,
            elem_size: 4,
            total_bytes: output_len,
        },
    ];

    let ir_bufs: Vec<IrBufMeta> = buf_layouts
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

    let layout = MemoryLayout {
        total_mem_bytes: output_base + output_len,
        memory_pages: 1,
        state: SegmentRange { base: state_base, len: state_len },
        input: SegmentRange { base: input_base, len: input_len },
        table: SegmentRange::default(),
        output: SegmentRange { base: output_base, len: output_len },
        eval: SegmentRange::default(),
        scratch: SegmentRange::default(),
        buffers: buf_layouts,
        soas: Vec::new(),
    };

    // Helper: emit `prog` given 9 state ValIds, returning 5 output delta ValIds
    let emit_micro_body = |f: &mut IrFunc, ops: &mut Vec<IrOp>, st_vals: [ValId; 9]| -> [ValId; 5] {
        let mut stack: Vec<ValId> = Vec::new();
        let z0 = f.fresh_val(Ty::I32);
        ops.push(IrOp::ConstI32(z0, 0));
        let mut out_vals = [z0; 5];

        for &op in &prog.ops {
            match op {
                MicroOp::PushX => stack.push(st_vals[0]),
                MicroOp::PushY => stack.push(st_vals[1]),
                MicroOp::PushZ => stack.push(st_vals[2]),
                MicroOp::PushVx => stack.push(st_vals[3]),
                MicroOp::PushVy => stack.push(st_vals[4]),
                MicroOp::PushVz => stack.push(st_vals[5]),
                MicroOp::PushMass => stack.push(st_vals[6]),
                MicroOp::PushTemp => stack.push(st_vals[7]),
                MicroOp::PushCharge => stack.push(st_vals[8]),
                MicroOp::PushConst(c) => {
                    let v = f.fresh_val(Ty::I32);
                    ops.push(IrOp::ConstI32(v, c));
                    stack.push(v);
                }
                MicroOp::PushParam(p) => {
                    let v = f.fresh_val(Ty::I32);
                    ops.push(IrOp::ConstI32(v, params[p as usize]));
                    stack.push(v);
                }
                MicroOp::Neg | MicroOp::Abs => {
                    let a = stack.pop().unwrap();
                    let d = f.fresh_val(Ty::I32);
                    let u = if op == MicroOp::Neg { UnOp::Neg } else { UnOp::Abs };
                    ops.push(IrOp::Unary(d, u, a));
                    stack.push(d);
                }
                MicroOp::Shr1 | MicroOp::Shr2 | MicroOp::Shr4 | MicroOp::Shr5 => {
                    let a = stack.pop().unwrap();
                    let sh = match op {
                        MicroOp::Shr1 => 1,
                        MicroOp::Shr2 => 2,
                        MicroOp::Shr4 => 4,
                        MicroOp::Shr5 => 5,
                        _ => unreachable!(),
                    };
                    let ck = f.fresh_val(Ty::I32);
                    let d = f.fresh_val(Ty::I32);
                    ops.push(IrOp::ConstI32(ck, sh));
                    ops.push(IrOp::Binary(d, IrBinOp::ShrS, a, ck));
                    stack.push(d);
                }
                MicroOp::Add | MicroOp::Sub | MicroOp::Min | MicroOp::Max | MicroOp::SatAdd | MicroOp::SatSub => {
                    let b = stack.pop().unwrap();
                    let a = stack.pop().unwrap();
                    let d = f.fresh_val(Ty::I32);
                    let bop = match op {
                        MicroOp::Add => IrBinOp::Add,
                        MicroOp::Sub => IrBinOp::Sub,
                        MicroOp::Min => IrBinOp::MinS,
                        MicroOp::Max => IrBinOp::MaxS,
                        MicroOp::SatAdd => IrBinOp::SatAdd,
                        MicroOp::SatSub => IrBinOp::SatSub,
                        _ => unreachable!(),
                    };
                    ops.push(IrOp::Binary(d, bop, a, b));
                    stack.push(d);
                }
                MicroOp::Q16Mul => {
                    let b = stack.pop().unwrap();
                    let a = stack.pop().unwrap();
                    let d = f.fresh_val(Ty::I32);
                    ops.push(IrOp::QMul { dst: d, a, b, frac_bits: 16 });
                    stack.push(d);
                }
                MicroOp::StepGt => {
                    let b = stack.pop().unwrap();
                    let a = stack.pop().unwrap();
                    let cmp = f.fresh_val(Ty::I32);
                    let c1 = f.fresh_val(Ty::I32);
                    let c0 = f.fresh_val(Ty::I32);
                    let d = f.fresh_val(Ty::I32);
                    ops.push(IrOp::Binary(cmp, IrBinOp::GtS, a, b));
                    ops.push(IrOp::ConstI32(c1, 65536));
                    ops.push(IrOp::ConstI32(c0, 0));
                    ops.push(IrOp::Select { dst: d, cond: cmp, t_val: c1, f_val: c0 });
                    stack.push(d);
                }
                MicroOp::Select => {
                    let fv = stack.pop().unwrap();
                    let tv = stack.pop().unwrap();
                    let cv = stack.pop().unwrap();
                    let d = f.fresh_val(Ty::I32);
                    ops.push(IrOp::Select { dst: d, cond: cv, t_val: tv, f_val: fv });
                    stack.push(d);
                }
                MicroOp::Clamp => {
                    let hi = stack.pop().unwrap();
                    let lo = stack.pop().unwrap();
                    let x = stack.pop().unwrap();
                    let d = f.fresh_val(Ty::I32);
                    ops.push(IrOp::Clamp { dst: d, x, lo, hi });
                    stack.push(d);
                }
                MicroOp::AddAx | MicroOp::AddAy | MicroOp::AddAz | MicroOp::AddHeat => {
                    let idx = match op {
                        MicroOp::AddAx => 0,
                        MicroOp::AddAy => 1,
                        MicroOp::AddAz => 2,
                        MicroOp::AddHeat => 3,
                        _ => unreachable!(),
                    };
                    let v = stack.pop().unwrap();
                    let d = f.fresh_val(Ty::I32);
                    ops.push(IrOp::Binary(d, IrBinOp::Add, out_vals[idx], v));
                    out_vals[idx] = d;
                }
                MicroOp::SetGate => {
                    out_vals[4] = stack.pop().unwrap();
                }
            }
        }
        out_vals
    };

    // Function 0: `@observe export fn eval_micro()`
    let mut f_eval = IrFunc::new("eval_micro".into(), true, false, FnKind::Observe, vec![], Ty::Void);
    {
        let mut ops = Vec::new();
        let mut st_vals = [ValId(0); 9];
        for i in 0..9u32 {
            let a = f_eval.fresh_val(Ty::I32);
            let v = f_eval.fresh_val(Ty::I32);
            ops.push(IrOp::ConstI32(a, (input_base + i * 4) as i32));
            ops.push(IrOp::Load { dst: v, buf: Some(BufId(1)), kind: MemKind::I32, addr: a, offset: 0 });
            st_vals[i as usize] = v;
        }
        let deltas = emit_micro_body(&mut f_eval, &mut ops, st_vals);
        for i in 0..5u32 {
            let a = f_eval.fresh_val(Ty::I32);
            ops.push(IrOp::ConstI32(a, (output_base + i * 4) as i32));
            ops.push(IrOp::Store { buf: Some(BufId(2)), kind: MemKind::I32, addr: a, offset: 0, val: deltas[i as usize] });
        }
        f_eval.body = IrBlock { ops, result: None };
    }

    // Function 1: `@step export fn rollout_micro(ticks: i32, floor_y: i32)`
    let mut f_roll = IrFunc::new(
        "rollout_micro".into(),
        true,
        false,
        FnKind::Step,
        vec![Ty::I32, Ty::I32],
        Ty::Void,
    );
    {
        let mut ops = Vec::new();
        let ticks_v = f_roll.fresh_val(Ty::I32);
        let floor_v = f_roll.fresh_val(Ty::I32);
        ops.push(IrOp::SlotGet(ticks_v, SlotId(0)));
        ops.push(IrOp::SlotGet(floor_v, SlotId(1)));
        // Load 9 state fields into local slots
        let mut st_slots = [SlotId(0); 9];
        for i in 0..9u32 {
            let s = f_roll.fresh_slot(Ty::I32);
            let a = f_roll.fresh_val(Ty::I32);
            let v = f_roll.fresh_val(Ty::I32);
            ops.push(IrOp::ConstI32(a, (state_base + i * 4) as i32));
            ops.push(IrOp::Load { dst: v, buf: Some(BufId(0)), kind: MemKind::I32, addr: a, offset: 0 });
            ops.push(IrOp::SlotSet(s, v));
            st_slots[i as usize] = s;
        }
        let z0 = f_roll.fresh_val(Ty::I32);
        ops.push(IrOp::ConstI32(z0, 0));
        let iv = f_roll.fresh_slot(Ty::I32);
        let mut bops = Vec::new();
        let mut cur = [ValId(0); 9];
        for i in 0..9 {
            let v = f_roll.fresh_val(Ty::I32);
            bops.push(IrOp::SlotGet(v, st_slots[i]));
            cur[i] = v;
        }
        let d = emit_micro_body(&mut f_roll, &mut bops, cur);
        let c5 = f_roll.fresh_val(Ty::I32);
        bops.push(IrOp::ConstI32(c5, 5));
        // Integrate vx, vy, vz, x, y, z, temp
        let mut nv = [ValId(0); 3];
        for axis in 0..3 {
            let dv = f_roll.fresh_val(Ty::I32);
            let vnew = f_roll.fresh_val(Ty::I32);
            bops.push(IrOp::Binary(dv, IrBinOp::ShrS, d[axis], c5));
            bops.push(IrOp::Binary(vnew, IrBinOp::Add, cur[3 + axis], dv));
            nv[axis] = vnew;
        }
        let mut np = [ValId(0); 3];
        for axis in 0..3 {
            let dp = f_roll.fresh_val(Ty::I32);
            let pnew = f_roll.fresh_val(Ty::I32);
            bops.push(IrOp::Binary(dp, IrBinOp::ShrS, nv[axis], c5));
            bops.push(IrOp::Binary(pnew, IrBinOp::Add, cur[axis], dp));
            np[axis] = pnew;
        }
        let dh = f_roll.fresh_val(Ty::I32);
        let ntemp = f_roll.fresh_val(Ty::I32);
        bops.push(IrOp::Binary(dh, IrBinOp::ShrS, d[3], c5));
        bops.push(IrOp::Binary(ntemp, IrBinOp::Add, cur[7], dh));

        // Floor bounce: if y < floor_y { y = floor_y; if vy < 0 { vy = -(vy >> 1); } }
        let hit_floor = f_roll.fresh_val(Ty::I32);
        let y_final = f_roll.fresh_val(Ty::I32);
        bops.push(IrOp::Binary(hit_floor, IrBinOp::LtS, np[1], floor_v));
        bops.push(IrOp::Select { dst: y_final, cond: hit_floor, t_val: floor_v, f_val: np[1] });
        let z_b = f_roll.fresh_val(Ty::I32);
        let vy_neg = f_roll.fresh_val(Ty::I32);
        let bounce_cond = f_roll.fresh_val(Ty::I32);
        let c1 = f_roll.fresh_val(Ty::I32);
        let vy_half = f_roll.fresh_val(Ty::I32);
        let vy_reb = f_roll.fresh_val(Ty::I32);
        let vy_final = f_roll.fresh_val(Ty::I32);
        bops.push(IrOp::ConstI32(z_b, 0));
        bops.push(IrOp::Binary(vy_neg, IrBinOp::LtS, nv[1], z_b));
        bops.push(IrOp::Binary(bounce_cond, IrBinOp::And, hit_floor, vy_neg));
        bops.push(IrOp::ConstI32(c1, 1));
        bops.push(IrOp::Binary(vy_half, IrBinOp::ShrS, nv[1], c1));
        bops.push(IrOp::Unary(vy_reb, UnOp::Neg, vy_half));
        bops.push(IrOp::Select { dst: vy_final, cond: bounce_cond, t_val: vy_reb, f_val: nv[1] });

        bops.push(IrOp::SlotSet(st_slots[0], np[0]));
        bops.push(IrOp::SlotSet(st_slots[1], y_final));
        bops.push(IrOp::SlotSet(st_slots[2], np[2]));
        bops.push(IrOp::SlotSet(st_slots[3], nv[0]));
        bops.push(IrOp::SlotSet(st_slots[4], vy_final));
        bops.push(IrOp::SlotSet(st_slots[5], nv[2]));
        bops.push(IrOp::SlotSet(st_slots[7], ntemp));

        ops.push(IrOp::For {
            iv,
            start: z0,
            end: ticks_v,
            step: 1,
            parallel: false,
            unroll: None,
            body: IrBlock { ops: bops, result: None },
        });
        for i in 0..9u32 {
            let a = f_roll.fresh_val(Ty::I32);
            let v = f_roll.fresh_val(Ty::I32);
            ops.push(IrOp::ConstI32(a, (state_base + i * 4) as i32));
            ops.push(IrOp::SlotGet(v, st_slots[i as usize]));
            ops.push(IrOp::Store { buf: Some(BufId(0)), kind: MemKind::I32, addr: a, offset: 0, val: v });
        }
        f_roll.body = IrBlock { ops, result: None };
    }

    Ok(IrModule {
        memory_pages: Some(1),
        layout,
        buffers: ir_bufs,
        funcs: vec![f_eval, f_roll],
    })
}
