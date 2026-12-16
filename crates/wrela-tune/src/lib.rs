//! `wrela-tune`: Stratified `egg` e-graph saturation, target-aware Top-K
//! analytical extraction, and worker `wrela-host` auto-tuner for certified
//! `.Wrela` kernels.
//!
//! Architecture boundary:
//! - Rust is syntax-blind on `.Wrela` source (zero `.Wrela` lexing, parsing,
//!   desugaring, comptime elaboration, or typechecking lives in Rust).
//! - Certified rule signatures and lossless RVSDG JSON are exported by Lean
//!   (`wrela-oracle export-rules` / `wrela-oracle export-rvsdg`).
//! - Untrusted search heuristics in Rust (`egg` e-graph rules, footprint
//!   filtering, basic scalar constant folding) never enter the TCB: every
//!   candidate rewrite trace is replayed, re-evaluated, and proof-certified by
//!   Lean `CompileProd.lean` before benchmarking and verified bit-exact over
//!   full `state`/`output`/`table` segments against `compileDev`.

pub mod bench;
pub mod botanical_oracle;
pub mod cost;
pub mod decl_dispatch;
pub mod defect_cascade;
pub mod distill;
pub mod egraph;
pub mod frontier_alg;
pub mod frontier_geom;
pub mod frontier_octonion;
pub mod frontier_synth;
pub mod generated_rules;
pub mod gpu_miner;
pub mod compiler;
pub mod invariant_solver;
pub mod landauer;
pub mod leech_pga;
pub mod lightcone;
pub mod micro_geo_exporter;
pub mod net_cert;
pub mod northlight_v7_assets;
pub mod northlight_v8_assets;
pub mod northlight_v9_assets;
pub mod northlight_v10_assets;
pub mod northlight_v11_assets;
pub mod optical_miner;
pub mod photogrammetry_ingest;
pub mod oracle;
pub mod poly_tile;
pub mod rvsdg;
pub mod sheaf_mera;
pub mod speculative;
pub mod ssm_jepa_miner;
pub mod superopt;

pub use bench::{
    format_lean_schedule_module, format_lean_schedule_snippet, tune_source, BenchMetrics,
    CpuTarget, EvaluatedCandidate, TraceFileJson, TraceRegime, TraceSampleJson, TuneConfig,
    TuneError, TuneReport,
};
pub use cost::{
    analyze_expr_metrics, diverse_cost_profiles, diverse_cost_profiles_for_target,
    AnalyticalMetrics, CostProfile, TargetArchModel,
};
pub use decl_dispatch::{
    dispatch_from_lower_tags, dispatch_from_par_ir, CortexDispatchReport, DeclDispatchReport,
    DynamicsDispatchReport, ParIRDispatchReport, ParIRProgDesc, ParIRStmtDesc,
    ParPolyTileProposal, ScanoutCertProposal, ShapeDispatchReport,
};
pub use egraph::{
    extract_top_k_candidates, extract_top_k_candidates_for_target, CandidateKernel,
    SaturationStats,
};
pub use compiler::{WorkerAdjointOutput, WorkerCompileOutput, WorkerCompiler};
pub use oracle::{CertifiedWasm, OracleClient, OracleError, OracleWorker};
pub use rvsdg::{
    CertifiedRuleEntry, DeclLayoutJson, DeclMetaJson, LeanRewriteStep, LowerTagsJson, RuleCatalog,
    RvsdgExprJson, RvsdgFnJson, RvsdgProgJson, RvsdgRegionJson, TuneDeclJson, TuneEntryJson,
    TunePassJson,
};
pub mod world;
