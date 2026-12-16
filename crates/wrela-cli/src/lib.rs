//! Library surface for `wrela-cli` (user CLI and multi-core application DST runner).

pub mod inspect;
pub mod mind_gpu_bridge;
pub mod runner;
pub mod spatial_runtime;
pub mod wrela_dialogue_world;

pub use runner::{
    build_minimal_sized_wasm, compile_auto, compile_both_auto, compile_both_with_worker,
    compile_both_via_oracle, compile_with_worker, compile_via_oracle, compile_wgsl_auto,
    compile_wgsl_with_worker, compile_wgsl_via_oracle, discover_exports, discover_wrela_dst,
    discover_wrela_exec, fill_seed_input, run_bench_with_layout, run_gpu_bench,
    run_scaling_bench, run_scaling_bench_with_layout, run_state_clone_sweep, run_test_replay,
    run_test_replay_with_layout, run_test_spray, run_test_spray_with_layout, BenchReport,
    BuildOptions, BuildOutput, CliError, DiscoveredExports, DstReport, DualBuildOutput,
    GpuBenchReport, ReplayReport, ReplayTestResult, ScalingBenchReport, ScalingPoint,
    StateClonePoint, TestFailure, TestSprayOptions, TestSprayReport, WgslBuildOutput,
};
