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
pub mod k_hypernet;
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
pub use k_hypernet::{
    compute_g_ctx_cpu, expand_2e8_block_cpu, k_hypernet_matvec_cpu_ref,
    multi_agent_cow_accounting, regime_hash_i8_cpu, squared_error_u64, BennaFusiBlockEntry,
    BennaFusiCowOverlay, KHyperNetConfig, KHyperNetDispatchReceipt, KHyperNetGpuEngine,
    KHyperNetResourceReceipt, KHyperNetScale, KHyperNetState, LawConditionedKey,
    LawGeneratorSeed, LayerTtCores, MultiAgentCowReport, PendingCounterexample,
    SleepRefactorReceipt, K_HYPERNET_MATVEC_WGSL, K_HYPERNET_MAX_FACTOR_LEN, K_HYPERNET_RANK,
    K_HYPERNET_ROWS_PER_WG, K_HYPERNET_SEED_BYTES, K_HYPERNET_WORKGROUP_SRAM_BYTES,
    K_HYPERNET_WORKGROUP_SRAM_CAP_BYTES,
};
pub use mind_gpu::{
    dense_matvec_cpu_ref, deterministic_expert_master_w, eprop_outer_update_cpu_ref,
    moe_topk_matvec_cpu_ref, pack_all_experts_i8_row_major, pack_e8_codes_i8, pack_e8_scales_u16,
    pack_expert_i8_row_major, parad_train_step_cpu_ref, sparse_top2_route_experts, AgentSlabSpec,
    AgentWeightSlab, E8BlockSlab, EpropUpdateConfig, MindGpuBenchReport, MindGpuEngine,
    MindGpuUpdateBenchReport, MoeTopKRoute, ParADGpuTrainer, ParADTrainerConfig,
    ParADTrainerReadback, ParADTrainerSlab, SparseExpertParADTrainer, SparseMoEParADConfig,
    SparseStepReceipt, MIND_E8_MATVEC_WGSL, MIND_EPROP_UPDATE_WGSL, MIND_K_LANES, MIND_MAX_TOP_K,
    MIND_MOE_MATVEC_WGSL, MIND_ROWS_PER_WG, MIND_TILE_K,
};
pub use par_dispatch::{
    benchmark_3d_stencil_gpu, emit_untiled_stencil_wgsl, eval_stencil_seq_cpu,
    execute_par_schedule, hash_i32_grid, run_pingpong_stencil_wgsl, run_pingpong_stencil_wgsl_3d,
    ParPassSpec, ParScheduleResult, StencilBenchReport, StencilRunResult,
};
pub use sdf_observe::{
    PerceptualSdfConfig, PerceptualSdfPipeline, PerceptualSdfReport, UPSCALER_MAX_WEIGHT_BYTES,
};
