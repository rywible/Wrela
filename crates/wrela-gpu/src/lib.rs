//! `wrela-gpu` — Certified pure-integer WebGPU (`AuditWGSL`) host, `naga`
//! zero-float validator, and pure-integer perceptual 4K SDF `@observe` pipeline.
//!
//! Strictly syntax-blind and semantics-blind on `.Wrela` source: consumes only
//! Lean-certified `.wgsl` text emitted by `wrela-oracle compile-wgsl` and raw
//! 6-segment ABI byte buffers matching `MemoryLayout`.

pub mod audit;
pub mod host;
pub mod sdf_observe;

pub use audit::{validate_wgsl_zero_float, WgslAuditError, WgslAuditReport};
pub use host::{
    GpuBurstReport, GpuDeviceInfo, GpuError, GpuStepResult, ParallelBurstConfig, WrelaGpuHost,
};
pub use sdf_observe::{
    PerceptualSdfConfig, PerceptualSdfPipeline, PerceptualSdfReport, UPSCALER_MAX_WEIGHT_BYTES,
};
