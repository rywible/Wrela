//! `wrela-gpu::audit` — Exhaustive, allow-listed `naga` WGSL zero-float &
//! WebGPU ABI auditor.
//!
//! Validates every WGSL shader emitted by Lean (`AuditWGSL`) or built by the
//! perceptual `@observe` pipeline:
//! 1. Full W3C WGSL parsing (`naga::front::wgsl::parse_str`),
//! 2. Full `naga::valid::Validator` type/uniformity/resource validation,
//! 3. Exhaustive type, global, constant, override, and **`ModuleInfo` resolved
//!    expression-type** walk rejecting ANY `ScalarKind::Float` / `AbstractFloat`
//!    (`f16`/`f32`/`f64`), ANY float/unorm/snorm storage texture, ANY derivative
//!    instruction, and ANY `MathFunction` outside the strict pure-integer
//!    allow-list (catching `saturate`, `unpack4x8unorm`, `unpack2x16float`,
//!    `pack*`, transcendental builtins, etc.),
//! 4. Storage buffer count `<= 8` and `var<workgroup>` shared memory `<= 16 KB`.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, Expression, ImageClass, Literal, MathFunction, Module, ScalarKind,
    StorageFormat, TypeInner,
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

/// Strict allow-list of pure-integer storage texture formats (zero float/unorm/snorm).
fn storage_format_is_pure_int(format: StorageFormat) -> bool {
    matches!(
        format,
        StorageFormat::R8Uint
            | StorageFormat::R8Sint
            | StorageFormat::R16Uint
            | StorageFormat::R16Sint
            | StorageFormat::R32Uint
            | StorageFormat::R32Sint
            | StorageFormat::Rg8Uint
            | StorageFormat::Rg8Sint
            | StorageFormat::Rg16Uint
            | StorageFormat::Rg16Sint
            | StorageFormat::Rg32Uint
            | StorageFormat::Rg32Sint
            | StorageFormat::Rgba8Uint
            | StorageFormat::Rgba8Sint
            | StorageFormat::Rgba16Uint
            | StorageFormat::Rgba16Sint
            | StorageFormat::Rgba32Uint
            | StorageFormat::Rgba32Sint
            | StorageFormat::Rgb10a2Uint
    )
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
        TypeInner::Image { class, .. } => match class {
            ImageClass::Sampled { kind, .. } => {
                if scalar_is_float(*kind) {
                    return Err(WgslAuditError::FloatContamination(format!(
                        "{ctx}: forbidden sampled float texture {class:?}"
                    )));
                }
            }
            ImageClass::Storage { format, .. } => {
                if !storage_format_is_pure_int(*format) {
                    return Err(WgslAuditError::FloatContamination(format!(
                        "{ctx}: forbidden float/unorm/snorm storage texture format {format:?}"
                    )));
                }
            }
            ImageClass::Depth { .. } => {
                return Err(WgslAuditError::FloatContamination(format!(
                    "{ctx}: forbidden float depth texture {class:?}"
                )));
            }
        },
        TypeInner::Sampler { .. } | TypeInner::AccelerationStructure | TypeInner::RayQuery => {}
    }
    Ok(())
}

/// Strict allow-list of pure-integer WGSL `MathFunction`s.
/// Every other builtin (including `Saturate`, `Unpack*`, `Pack*`, `QuantizeToF16`,
/// `Sin`, `Cos`, `Sqrt`, `Fma`, `Mix`, `Clamp` on floats — which is also caught
/// by the resolved `ModuleInfo` type walk) is REJECTED!
fn math_fn_is_pure_int_allowed(fun: MathFunction) -> bool {
    matches!(
        fun,
        MathFunction::Abs
            | MathFunction::Min
            | MathFunction::Max
            | MathFunction::Clamp
            | MathFunction::CountTrailingZeros
            | MathFunction::CountLeadingZeros
            | MathFunction::CountOneBits
            | MathFunction::ReverseBits
            | MathFunction::ExtractBits
            | MathFunction::InsertBits
            | MathFunction::FirstTrailingBit
            | MathFunction::FirstLeadingBit
            | MathFunction::Pack4xI8
            | MathFunction::Pack4xU8
            | MathFunction::Unpack4xI8
            | MathFunction::Unpack4xU8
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
            if !math_fn_is_pure_int_allowed(*fun) {
                return Err(WgslAuditError::FloatContamination(format!(
                    "{ctx}: non-integer/float math builtin {fun:?}"
                )));
            }
        }
        Expression::Derivative { .. } => {
            return Err(WgslAuditError::FloatContamination(format!(
                "{ctx}: forbidden float screen-space derivative"
            )));
        }
        _ => {}
    }
    Ok(())
}

/// Parse, validate with `naga`, and exhaustively audit a WGSL source string for
/// strict `AuditWGSL` compliance (zero floats in ANY type, constant, override,
/// storage texture, builtin, or resolved `ModuleInfo` expression type; `<= 8`
/// storage buffers; `<= 16 KB` workgroup shared memory).
pub fn validate_wgsl_zero_float(wgsl_src: &str) -> Result<WgslAuditReport, WgslAuditError> {
    let module = naga::front::wgsl::parse_str(wgsl_src)
        .map_err(|e| WgslAuditError::ParseError(e.emit_to_string(wgsl_src)))?;

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::default());
    let info = validator
        .validate(&module)
        .map_err(|e| WgslAuditError::ValidationError(e.emit_to_string(wgsl_src)))?;

    // 1. Audit every declared type in the module.
    for (handle, ty) in module.types.iter() {
        let name = ty.name.as_deref().unwrap_or("<anon>");
        check_type_inner_zero_float(&module, &ty.inner, &format!("type[{handle:?}:{name}]"))?;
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
    for (h, ov) in module.overrides.iter() {
        let name = ov.name.as_deref().unwrap_or("<override>");
        check_type_inner_zero_float(
            &module,
            &module.types[ov.ty].inner,
            &format!("override[{h:?}:{name}]"),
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

    // 4. Audit every helper function (including naga's resolved TypeInner for every expression!).
    for (h, func) in module.functions.iter() {
        let fname = func.name.as_deref().unwrap_or("<fn>");
        let func_info = &info[h];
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
            let ctx = format!("fn[{h:?}:{fname}].expr[{eh:?}]");
            check_expr_zero_float(expr, &ctx)?;
            let resolved = func_info[eh].ty.inner_with(&module.types);
            check_type_inner_zero_float(&module, resolved, &ctx)?;
        }
    }

    // 5. Audit every entry point (including naga's resolved TypeInner for every expression!).
    let mut entry_points = Vec::with_capacity(module.entry_points.len());
    for (ep_idx, ep) in module.entry_points.iter().enumerate() {
        entry_points.push(ep.name.clone());
        let func = &ep.function;
        let ep_info = info.get_entry_point(ep_idx);
        for (i, arg) in func.arguments.iter().enumerate() {
            check_type_inner_zero_float(
                &module,
                &module.types[arg.ty].inner,
                &format!("entry[{}].arg[{i}]", ep.name),
            )?;
        }
        if let Some(res) = &func.result {
            check_type_inner_zero_float(
                &module,
                &module.types[res.ty].inner,
                &format!("entry[{}].result", ep.name),
            )?;
        }
        for (lh, lv) in func.local_variables.iter() {
            check_type_inner_zero_float(
                &module,
                &module.types[lv.ty].inner,
                &format!("entry[{}].local[{lh:?}]", ep.name),
            )?;
        }
        for (eh, expr) in func.expressions.iter() {
            let ctx = format!("entry[{}].expr[{eh:?}]", ep.name);
            check_expr_zero_float(expr, &ctx)?;
            let resolved = ep_info[eh].ty.inner_with(&module.types);
            check_type_inner_zero_float(&module, resolved, &ctx)?;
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
    fn rejects_f32_contamination_and_unpack_saturate_and_float_storage_textures() {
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

        // Regression tests for Phase 20 Round 1 M1:
        let bad_unpack_unorm = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;
@compute @workgroup_size(1)
fn main() {
    let v = unpack4x8unorm(buf[0]);
    buf[0] = pack4x8unorm(v);
}
"#;
        assert!(matches!(
            validate_wgsl_zero_float(bad_unpack_unorm),
            Err(WgslAuditError::FloatContamination(_))
        ));

        let bad_unpack_f16_saturate = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;
@compute @workgroup_size(1)
fn main() {
    let v = saturate(unpack2x16float(buf[0]));
    buf[0] = pack2x16float(v);
}
"#;
        assert!(matches!(
            validate_wgsl_zero_float(bad_unpack_f16_saturate),
            Err(WgslAuditError::FloatContamination(_))
        ));

        let bad_float_tex = r#"
@group(0) @binding(0) var out_tex: texture_storage_2d<rgba32float, write>;
@compute @workgroup_size(1)
fn main() {
    let p = vec2<i32>(0i, 0i);
    textureStore(out_tex, p, unpack4x8unorm(0u));
}
"#;
        assert!(matches!(
            validate_wgsl_zero_float(bad_float_tex),
            Err(WgslAuditError::FloatContamination(_))
        ));

        let bad_unorm_tex = r#"
@group(0) @binding(0) var out_tex: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(1)
fn main() {
    let p = vec2<i32>(0i, 0i);
    textureStore(out_tex, p, unpack4x8unorm(0u));
}
"#;
        assert!(matches!(
            validate_wgsl_zero_float(bad_unorm_tex),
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
