//! Library surface for `wrela-cli` (user CLI and multi-core application DST runner).

pub mod runner;

pub use runner::{
    build_minimal_sized_wasm, compile_via_oracle, compile_wgsl_via_oracle, discover_exports,
    discover_wrela_dst, discover_wrela_exec, fill_seed_input, run_bench, run_gpu_bench,
    run_scaling_bench, run_state_clone_sweep, run_test_replay, run_test_spray, BenchReport,
    BuildOptions, BuildOutput, CliError, DiscoveredExports, DstReport, GpuBenchReport,
    ReplayReport, ReplayTestResult, ScalingBenchReport, ScalingPoint, StateClonePoint,
    TestFailure, TestSprayOptions, TestSprayReport, WgslBuildOutput,
};
