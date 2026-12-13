//! `wrela-gpu::audit` — Strict `naga` WGSL zero-float & WebGPU ABI auditor.
//!
//! Validates every WGSL shader emitted by Lean (`AuditWGSL`) or built by the
//! perceptual `@observe` pipeline:
//! 1. Full W3C WGSL parsing (`naga::front::wgsl::parse_str`),
//! 2. Full `naga::valid::Validator` type/uniformity/resource validation,
//! 3. Exhaustive IR walk rejecting ANY `ScalarKind::Float` (`f16`/`f32`/`f64`),
//!    float literal, or float math builtin anywhere in types, globals,
//!    constants, overrides, or functions,
//! 4. Storage buffer count `<= 8` and `var<workgroup>` shared memory `<= 16 KB`.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, Expression, Literal, MathFunction, Module, ScalarKind, TypeInner,
};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Maximum storage buffers permitted per shader stage (WebGPU default limit).
pub const MAX_STORAGE_BUFFERS: usize = 8;

/// Maximum `var<workgroup>` shared memory bytes per shader (`16 KB`).
pub const MAX_WORKGROUP_SHARED_BYTES: u32 = 16 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WgslAuditReport {
    pub zero_float_certified: bool,
    pub storage_buffers: usize,
    pub workgroup_shared_bytes: u32,
    pub entry_points: Vec<String>,
    pub function_count: usize,
    pub wgsl_bytes: usize,
}

#[derive(Debug, Clone)]
pub enum WgslAuditError {
    ParseError(String),
    ValidationError(String),
    FloatContamination(String),
    TooManyStorageBuffers { found: usize, max: usize },
    WorkgroupSharedExceeded { found: u32, max: u32 },
}

impl fmt::Display for WgslAuditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WgslAuditError::ParseError(e) => write!(f, "WGSL parse error: {e}"),
            WgslAuditError::ValidationError(e) => write!(f, "WGSL naga validation error: {e}"),
            WgslAuditError::FloatContamination(e) => {
                write!(f, "AuditWGSL zero-float violation: {e}")
            }
            WgslAuditError::TooManyStorageBuffers { found, max } => {
                write!(f, "AuditWGSL storage buffer limit exceeded: {found} > {max}")
            }
            WgslAuditError::WorkgroupSharedExceeded { found, max } => {
                write!(
                    f,
                    "AuditWGSL workgroup shared memory limit exceeded: {found} B > {max} B"
                )
            }
        }
    }
}

impl std::error::Error for WgslAuditError {}

fn scalar_is_float(kind: ScalarKind) -> bool {
    matches!(kind, ScalarKind::Float | ScalarKind::AbstractFloat)
}

fn check_type_inner_zero_float(
    module: &Module,
    inner: &TypeInner,
    ctx: &str,
) -> Result<(), WgslAuditError> {
    match inner {
        TypeInner::Scalar(s) => {
            if scalar_is_float(s.kind) {
                return Err(WgslAuditError::FloatContamination(format!(
                    "{ctx}: forbidden float scalar {s:?}"
                )));
            }
        }
        TypeInner::Vector { scalar, .. } => {
            if scalar_is_float(scalar.kind) {
                return Err(WgslAuditError::FloatContamination(format!(
                    "{ctx}: forbidden float vector {scalar:?}"
                )));
            }
        }
        TypeInner::Matrix { scalar, .. } => {
            if scalar_is_float(scalar.kind) {
                return Err(WgslAuditError::FloatContamination(format!(
                    "{ctx}: forbidden float matrix {scalar:?}"
                )));
            }
        }
        TypeInner::Atomic(s) => {
            if scalar_is_float(s.kind) {
                return Err(WgslAuditError::FloatContamination(format!(
                    "{ctx}: forbidden float atomic {s:?}"
                )));
            }
        }
        TypeInner::ValuePointer { scalar, .. } => {
            if scalar_is_float(scalar.kind) {
                return Err(WgslAuditError::FloatContamination(format!(
                    "{ctx}: forbidden float value pointer {scalar:?}"
                )));
            }
        }
        TypeInner::Pointer { base, .. }
        | TypeInner::Array { base, .. }
        | TypeInner::BindingArray { base, .. } => {
            check_type_inner_zero_float(module, &module.types[*base].inner, ctx)?;
        }
        TypeInner::Struct { members, .. } => {
            for m in members {
                check_type_inner_zero_float(module, &module.types[m.ty].inner, ctx)?;
            }
        }
        TypeInner::Image { class, .. } => {
            // Storage textures (`rgba8unorm` / `rgba8uint` / `r32uint`) are allowed ONLY
            // for `@observe` output; sampled float textures are forbidden in AuditWGSL.
            if let naga::ImageClass::Sampled { kind, .. } = class {
                if scalar_is_float(*kind) {
                    return Err(WgslAuditError::FloatContamination(format!(
                        "{ctx}: forbidden sampled float texture {class:?}"
                    )));
                }
            }
        }
        TypeInner::Sampler { .. } | TypeInner::AccelerationStructure | TypeInner::RayQuery => {}
    }
    Ok(())
}

fn math_fn_is_float_only(fun: MathFunction) -> bool {
    matches!(
        fun,
        MathFunction::Cos
            | MathFunction::Cosh
            | MathFunction::Sin
            | MathFunction::Sinh
            | MathFunction::Tan
            | MathFunction::Tanh
            | MathFunction::Acos
            | MathFunction::Acosh
            | MathFunction::Asin
            | MathFunction::Asinh
            | MathFunction::Atan
            | MathFunction::Atanh
            | MathFunction::Atan2
            | MathFunction::Ceil
            | MathFunction::Floor
            | MathFunction::Fract
            | MathFunction::Trunc
            | MathFunction::Round
            | MathFunction::Exp
            | MathFunction::Exp2
            | MathFunction::Log
            | MathFunction::Log2
            | MathFunction::Pow
            | MathFunction::Sqrt
            | MathFunction::InverseSqrt
            | MathFunction::Fma
            | MathFunction::Mix
            | MathFunction::SmoothStep
            | MathFunction::Step
            | MathFunction::Normalize
            | MathFunction::Length
            | MathFunction::Distance
            | MathFunction::Cross
            | MathFunction::Reflect
            | MathFunction::Refract
            | MathFunction::FaceForward
            | MathFunction::Degrees
            | MathFunction::Radians
            | MathFunction::Ldexp
            | MathFunction::Frexp
            | MathFunction::Modf
            | MathFunction::QuantizeToF16
            | MathFunction::Determinant
            | MathFunction::Inverse
            | MathFunction::Outer
            | MathFunction::Transpose
    )
}

fn check_expr_zero_float(expr: &Expression, ctx: &str) -> Result<(), WgslAuditError> {
    match expr {
        Expression::Literal(lit) => match lit {
            Literal::F32(v) => {
                return Err(WgslAuditError::FloatContamination(format!(
                    "{ctx}: forbidden f32 literal {v}"
                )));
            }
            Literal::F64(v) => {
                return Err(WgslAuditError::FloatContamination(format!(
                    "{ctx}: forbidden f64 literal {v}"
                )));
            }
            Literal::AbstractFloat(v) => {
                return Err(WgslAuditError::FloatContamination(format!(
                    "{ctx}: forbidden abstract-float literal {v}"
                )));
            }
            _ => {}
        },
        Expression::As { kind, .. } => {
            if scalar_is_float(*kind) {
                return Err(WgslAuditError::FloatContamination(format!(
                    "{ctx}: forbidden cast/bitcast to float kind {kind:?}"
                )));
            }
        }
        Expression::Math { fun, .. } => {
            if math_fn_is_float_only(*fun) {
                return Err(WgslAuditError::FloatContamination(format!(
                    "{ctx}: forbidden float math builtin {fun:?}"
                )));
            }
        }
        _ => {}
    }
    Ok(())
}

/// Parse, validate with `naga`, and audit a WGSL source string for strict
/// `AuditWGSL` compliance (zero floats, `<= 8` storage buffers, `<= 16 KB`
/// workgroup shared memory).
pub fn validate_wgsl_zero_float(wgsl_src: &str) -> Result<WgslAuditReport, WgslAuditError> {
    let module = naga::front::wgsl::parse_str(wgsl_src)
        .map_err(|e| WgslAuditError::ParseError(e.emit_to_string(wgsl_src)))?;

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::default());
    let _info = validator
        .validate(&module)
        .map_err(|e| WgslAuditError::ValidationError(e.emit_to_string(wgsl_src)))?;

    // 1. Audit every declared type in the module.
    for (handle, ty) in module.types.iter() {
        let name = ty.name.as_deref().unwrap_or("<anon>");
        check_type_inner_zero_float(
            &module,
            &ty.inner,
            &format!("type[{handle:?}:{name}]"),
        )?;
    }

    // 2. Audit global expressions, constants, and overrides.
    for (h, expr) in module.global_expressions.iter() {
        check_expr_zero_float(expr, &format!("global_expr[{h:?}]"))?;
    }
    for (h, c) in module.constants.iter() {
        let name = c.name.as_deref().unwrap_or("<const>");
        check_type_inner_zero_float(
            &module,
            &module.types[c.ty].inner,
            &format!("const[{h:?}:{name}]"),
        )?;
    }

    // 3. Audit global variables: count storage buffers & workgroup shared bytes.
    let mut storage_buffers = 0usize;
    let mut workgroup_shared_bytes = 0u32;
    for (h, gv) in module.global_variables.iter() {
        let name = gv.name.as_deref().unwrap_or("<global>");
        let ty = &module.types[gv.ty];
        check_type_inner_zero_float(&module, &ty.inner, &format!("global[{h:?}:{name}]"))?;
        match gv.space {
            AddressSpace::Storage { .. } => {
                storage_buffers += 1;
            }
            AddressSpace::WorkGroup => {
                let sz = ty.inner.size(module.to_ctx());
                workgroup_shared_bytes = workgroup_shared_bytes.saturating_add(sz);
            }
            _ => {}
        }
    }
    if storage_buffers > MAX_STORAGE_BUFFERS {
        return Err(WgslAuditError::TooManyStorageBuffers {
            found: storage_buffers,
            max: MAX_STORAGE_BUFFERS,
        });
    }
    if workgroup_shared_bytes > MAX_WORKGROUP_SHARED_BYTES {
        return Err(WgslAuditError::WorkgroupSharedExceeded {
            found: workgroup_shared_bytes,
            max: MAX_WORKGROUP_SHARED_BYTES,
        });
    }

    // 4. Audit every helper function and every entry point.
    for (h, func) in module.functions.iter() {
        let fname = func.name.as_deref().unwrap_or("<fn>");
        for (i, arg) in func.arguments.iter().enumerate() {
            check_type_inner_zero_float(
                &module,
                &module.types[arg.ty].inner,
                &format!("fn[{h:?}:{fname}].arg[{i}]"),
            )?;
        }
        if let Some(res) = &func.result {
            check_type_inner_zero_float(
                &module,
                &module.types[res.ty].inner,
                &format!("fn[{h:?}:{fname}].result"),
            )?;
        }
        for (lh, lv) in func.local_variables.iter() {
            check_type_inner_zero_float(
                &module,
                &module.types[lv.ty].inner,
                &format!("fn[{h:?}:{fname}].local[{lh:?}]"),
            )?;
        }
        for (eh, expr) in func.expressions.iter() {
            check_expr_zero_float(expr, &format!("fn[{h:?}:{fname}].expr[{eh:?}]"))?;
        }
    }

    let mut entry_points = Vec::with_capacity(module.entry_points.len());
    for ep in &module.entry_points {
        entry_points.push(ep.name.clone());
        let func = &ep.function;
        for (lh, lv) in func.local_variables.iter() {
            check_type_inner_zero_float(
                &module,
                &module.types[lv.ty].inner,
                &format!("entry[{}].local[{lh:?}]", ep.name),
            )?;
        }
        for (eh, expr) in func.expressions.iter() {
            check_expr_zero_float(expr, &format!("entry[{}].expr[{eh:?}]", ep.name))?;
        }
    }

    Ok(WgslAuditReport {
        zero_float_certified: true,
        storage_buffers,
        workgroup_shared_bytes,
        entry_points,
        function_count: module.functions.len(),
        wgsl_bytes: wgsl_src.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_pure_integer_wgsl() {
        let src = r#"
@group(0) @binding(0) var<storage, read_write> seg_state: array<u32>;
var<workgroup> wg_ballot: atomic<u32>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (lid.x == 0u) { atomicStore(&wg_ballot, 0u); }
    workgroupBarrier();
    let v = countOneBits(seg_state[lid.x]);
    atomicOr(&wg_ballot, v & 1u);
    workgroupBarrier();
    seg_state[lid.x] = seg_state[lid.x] + atomicLoad(&wg_ballot);
}
"#;
        let rep = validate_wgsl_zero_float(src).expect("pure-int WGSL must pass");
        assert!(rep.zero_float_certified);
        assert_eq!(rep.storage_buffers, 1);
        assert_eq!(rep.workgroup_shared_bytes, 4);
    }

    #[test]
    fn rejects_f32_contamination() {
        let bad_ty = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<f32>;
@compute @workgroup_size(1)
fn main() { buf[0] = 1.0f; }
"#;
        assert!(matches!(
            validate_wgsl_zero_float(bad_ty),
            Err(WgslAuditError::FloatContamination(_))
        ));

        let bad_local = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;
@compute @workgroup_size(1)
fn main() {
    let x: f32 = 1.5;
    buf[0] = u32(x);
}
"#;
        assert!(matches!(
            validate_wgsl_zero_float(bad_local),
            Err(WgslAuditError::FloatContamination(_))
        ));
    }

    #[test]
    fn rejects_oversized_workgroup_memory() {
        let bad_wg = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;
var<workgroup> huge_lut: array<u32, 8192>;
@compute @workgroup_size(1)
fn main() { huge_lut[0] = buf[0]; }
"#;
        assert!(matches!(
            validate_wgsl_zero_float(bad_wg),
            Err(WgslAuditError::WorkgroupSharedExceeded { .. })
        ));
    }
}
