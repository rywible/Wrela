//! `wrela-tune`: Stratified `egg` e-graph saturation, Top-K analytical extraction,
//! and in-process `wrela-host` auto-tuner for certified `.Wrela` kernels.
//!
//! Architecture boundary:
//! - Rust is strictly syntax-blind and semantics-blind.
//! - Rules and RVSDG IR are exported by Lean (`wrela-oracle export-rules` /
//!   `wrela-oracle export-rvsdg`).
//! - Every candidate `.wasm` is proof-certified by Lean `CompileProd.lean`
//!   before benchmarking and verified bit-exact against `compileDev`.

pub mod bench;
pub mod cost;
pub mod egraph;
pub mod oracle;
pub mod rvsdg;

pub use bench::{
    format_lean_schedule_snippet, tune_source, BenchMetrics, CpuTarget, EvaluatedCandidate,
    TraceFileJson, TraceRegime, TraceSampleJson, TuneConfig, TuneError, TuneReport,
};
pub use cost::{analyze_expr_metrics, diverse_cost_profiles, AnalyticalMetrics, CostProfile};
pub use egraph::{extract_top_k_candidates, CandidateKernel, SaturationStats};
pub use oracle::{CertifiedWasm, OracleClient, OracleError, OracleWorker};
pub use rvsdg::{
    CertifiedRuleEntry, LeanRewriteStep, RuleCatalog, RvsdgExprJson, RvsdgFnJson, RvsdgProgJson,
    RvsdgRegionJson,
};
