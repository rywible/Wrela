//! Library surface for `wrela-cli` (user CLI and multi-core application DST runner).

pub mod runner;

pub use runner::{
    compile_via_oracle, discover_exports, discover_wrela_dst, discover_wrela_exec, fill_seed_input,
    run_bench, run_test_replay, run_test_spray, BenchReport, BuildOptions, BuildOutput, CliError,
    DiscoveredExports, DstReport, ReplayReport, ReplayTestResult, TestFailure, TestSprayOptions,
    TestSprayReport,
};
