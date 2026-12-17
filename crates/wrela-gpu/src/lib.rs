//! `wrela-gpu` — Certified pure-integer WebGPU (`AuditWGSL`) host, `naga`
//! zero-float validator, and pure-integer perceptual 4K SDF `@observe` pipeline.
//!
//! Strictly syntax-blind and semantics-blind on `.Wrela` source: consumes only
//! Lean-certified `.wgsl` text emitted by `wrela-oracle compile-wgsl` and raw
//! 6-segment ABI byte buffers matching `MemoryLayout`.

pub use wrela_abi as abi;
pub use wrela_abi::{CartridgeManifest, Field, ProbeEvaluator, Vec3Fix16};
mod scanout;
pub use scanout::{MultiPassScanout, Scanout};
mod session;
pub use session::{GpuFrame, PipelineCache, WrelaGpuSession};
pub mod audit;
pub mod formula_wgsl;
pub mod host;
pub mod mind_gpu;
pub mod par_dispatch;
pub mod sdf_observe;

pub use audit::{validate_wgsl_zero_float, WgslAuditError, WgslAuditReport};
pub use formula_wgsl::{
    emit_dense_matmul_wgsl, emit_tt_factored_wgsl, emit_wht_dual_wgsl, gpu_eval_dense_matmul,
    gpu_eval_tt_factored, gpu_eval_wht_dual, GpuFormulaBenchReport, GpuSparseEntry, GpuWhtTerm,
};
pub use host::{
    GpuBurstReport, GpuContext, GpuDeviceInfo, GpuError, GpuStepResult, ParallelBurstConfig,
    WrelaGpuHost,
};
pub use mind_gpu::{
    dispatch_2d_wg1, dispatch_2d_wg64, eval_compiled_mup_bytes, generate_compiled_boltzmann_reply,
    mup_hidden_fwd_scale_q12, mup_hidden_radius, mup_readout_fwd_scale_q12, mup_readout_radius,
    pack_cascade4_soa, run_compiled_mup_sleep_step, unpack_cascade4_soa, ParADGpuTrainer,
    ParADTrainerConfig, ParADTrainerReadback, ParADTrainerSlab, ParADWasmRunner,
    WrelaComputeBackend, WrelaEvalReceipt, WrelaTrunkMomenta, WrelaTrunkStepReceipt,
    WrelaTrunkSyncDiffs,
};
pub use par_dispatch::{
    benchmark_3d_stencil_gpu, emit_untiled_stencil_wgsl, eval_stencil_seq_cpu,
    execute_par_schedule, hash_i32_grid, run_pingpong_stencil_wgsl, run_pingpong_stencil_wgsl_3d,
    ParPassSpec, ParScheduleResult, StencilBenchReport, StencilRunResult,
};
pub use sdf_observe::{
    PerceptualSdfConfig, PerceptualSdfPipeline, PerceptualSdfReport, UPSCALER_MAX_WEIGHT_BYTES,
};
