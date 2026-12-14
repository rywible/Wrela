//! In-process `wrela-host` (Wasmtime) benchmarker, bit-exact differential
//! verifier, deterministic winner selector, and explicit Lean 4 schedule emitter.

use crate::decl_dispatch::{dispatch_from_lower_tags, DeclDispatchReport};
use crate::egraph::{extract_top_k_candidates_for_target, CandidateKernel, SaturationStats};
use crate::oracle::{hex_decode, hex_encode, OracleClient, OracleError};
use crate::rvsdg::RvsdgProgJson;
use crate::superopt::{stoke_mcmc_superoptimize, StokeConfig};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt;
use std::path::Path;
use wrela_host::{
    HostConfig, HostError, MemoryLayout, ReturnVal, WrelaHost, INPUT_SIZE, STATE_SIZE,
    WASM_PAGE_BYTES,
};

#[derive(Debug)]
pub enum TuneError {
    Oracle(OracleError),
    Host(HostError),
    Io(String),
    InvalidTrace(String),
    NoExportedFunction,
    NoCertifiedCandidate { strict_prod: bool },
    BitExactMismatch {
        candidate_id: usize,
        sample_idx: usize,
        detail: String,
    },
}

impl fmt::Display for TuneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Oracle(e) => write!(f, "oracle error: {e}"),
            Self::Host(e) => write!(f, "wrela-host error: {e}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::InvalidTrace(e) => write!(f, "invalid trace file: {e}"),
            Self::NoExportedFunction => write!(f, "program exports no callable functions"),
            Self::NoCertifiedCandidate { strict_prod } => write!(
                f,
                "no certified optimized candidate produced (strict_prod={strict_prod})"
            ),
            Self::BitExactMismatch {
                candidate_id,
                sample_idx,
                detail,
            } => write!(
                f,
                "bit-exact mismatch on candidate #{candidate_id}, sample #{sample_idx}: {detail}"
            ),
        }
    }
}

impl std::error::Error for TuneError {}

impl From<OracleError> for TuneError {
    fn from(e: OracleError) -> Self {
        Self::Oracle(e)
    }
}

impl From<HostError> for TuneError {
    fn from(e: HostError) -> Self {
        Self::Host(e)
    }
}

/// Physical CPU target matching `WrelaSpec.Schedules.CpuTarget`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CpuTarget {
    #[serde(rename = "apple-m4")]
    AppleM4,
    #[serde(rename = "rpi5")]
    Rpi5,
    #[serde(rename = "generic-x86_64")]
    GenericX86_64,
}

impl CpuTarget {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "apple-m4" | "appleM4" => Some(Self::AppleM4),
            "rpi5" | "raspberry-pi-5" => Some(Self::Rpi5),
            "generic-x86_64" | "x86_64" | "generic" => Some(Self::GenericX86_64),
            _ => None,
        }
    }

    pub fn cli_name(self) -> &'static str {
        match self {
            Self::AppleM4 => "apple-m4",
            Self::Rpi5 => "rpi5",
            Self::GenericX86_64 => "generic-x86_64",
        }
    }

    pub fn lean_ctor(self) -> &'static str {
        match self {
            Self::AppleM4 => ".appleM4",
            Self::Rpi5 => ".rpi5",
            Self::GenericX86_64 => ".genericX86_64",
        }
    }
}

/// Input sparsity regime for trace benchmarking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TraceRegime {
    Dense,
    Sparse,
}

/// One deterministic trace sample in a user-supplied JSON trace file.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceSampleJson {
    pub regime: TraceRegime,
    #[serde(default)]
    pub state_hex: String,
    #[serde(default)]
    pub input_hex: String,
    #[serde(default = "default_ticks")]
    pub ticks: u32,
}

fn default_ticks() -> u32 {
    1
}

/// User-supplied JSON trace file covering both dense and sparse input regimes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceFileJson {
    #[serde(default)]
    pub entry_fn: Option<String>,
    pub samples: Vec<TraceSampleJson>,
}

/// Decoded fixed-size (`1024 B`) trace sample ready for `wrela-host`.
#[derive(Clone, Debug)]
pub struct DecodedSample {
    pub regime: TraceRegime,
    pub state: [u8; STATE_SIZE],
    pub input: [u8; INPUT_SIZE],
    pub ticks: u32,
}

impl TraceFileJson {
    pub fn load(path: &Path) -> Result<Self, TuneError> {
        let txt = std::fs::read_to_string(path).map_err(|e| TuneError::Io(e.to_string()))?;
        serde_json::from_str(&txt).map_err(|e| TuneError::InvalidTrace(e.to_string()))
    }

    /// Synthesize a deterministic 8-sample trace covering BOTH dense (4 samples)
    /// and 90%-sparse (4 samples) input regimes with edge-biased values.
    pub fn default_dense_sparse(entry_fn: Option<String>) -> Self {
        let mut samples = Vec::with_capacity(8);
        // 4 dense samples (deterministic SplitMix64 stream)
        for seed in 0u64..4 {
            let mut st = [0u8; STATE_SIZE];
            let mut inp = [0u8; INPUT_SIZE];
            let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA076_1D64_78BD_642F;
            for b in st.iter_mut() {
                x = splitmix64(x);
                *b = (x & 0xff) as u8;
            }
            for b in inp.iter_mut() {
                x = splitmix64(x);
                *b = (x & 0xff) as u8;
            }
            // Inject edge values at head words on sample 0
            if seed == 0 {
                inp[0..4].copy_from_slice(&0x7fff_ffffi32.to_le_bytes());
                inp[4..8].copy_from_slice(&(-1i32).to_le_bytes());
            }
            samples.push(TraceSampleJson {
                regime: TraceRegime::Dense,
                state_hex: hex_encode(&st),
                input_hex: hex_encode(&inp),
                ticks: 4,
            });
        }
        // 4 sparse samples (~90% zero bytes)
        for seed in 0u64..4 {
            let mut st = [0u8; STATE_SIZE];
            let mut inp = [0u8; INPUT_SIZE];
            let mut x = (seed + 100).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xE703_7ED1_A0B4_28DB;
            for (i, b) in st.iter_mut().enumerate() {
                if i % 10 == (seed as usize % 10) {
                    x = splitmix64(x);
                    *b = ((x & 0xfe) | 1) as u8;
                }
            }
            for (i, b) in inp.iter_mut().enumerate() {
                if i % 10 == ((seed as usize + 3) % 10) {
                    x = splitmix64(x);
                    *b = ((x & 0xfe) | 1) as u8;
                }
            }
            samples.push(TraceSampleJson {
                regime: TraceRegime::Sparse,
                state_hex: hex_encode(&st),
                input_hex: hex_encode(&inp),
                ticks: 4,
            });
        }
        Self { entry_fn, samples }
    }

    pub fn decode(&self) -> Result<Vec<DecodedSample>, TuneError> {
        if self.samples.is_empty() {
            return Err(TuneError::InvalidTrace("trace contains 0 samples".to_string()));
        }
        let mut out = Vec::with_capacity(self.samples.len());
        for (idx, s) in self.samples.iter().enumerate() {
            let st_raw = hex_decode(&s.state_hex).map_err(|e| {
                TuneError::InvalidTrace(format!("sample #{idx} state_hex: {e}"))
            })?;
            let in_raw = hex_decode(&s.input_hex).map_err(|e| {
                TuneError::InvalidTrace(format!("sample #{idx} input_hex: {e}"))
            })?;
            if st_raw.len() > STATE_SIZE {
                return Err(TuneError::InvalidTrace(format!(
                    "sample #{idx} state_hex length {} exceeds STATE_SIZE ({STATE_SIZE})",
                    st_raw.len()
                )));
            }
            if in_raw.len() > INPUT_SIZE {
                return Err(TuneError::InvalidTrace(format!(
                    "sample #{idx} input_hex length {} exceeds INPUT_SIZE ({INPUT_SIZE})",
                    in_raw.len()
                )));
            }
            let mut state = [0u8; STATE_SIZE];
            let mut input = [0u8; INPUT_SIZE];
            state[..st_raw.len()].copy_from_slice(&st_raw);
            input[..in_raw.len()].copy_from_slice(&in_raw);
            out.push(DecodedSample {
                regime: s.regime,
                state,
                input,
                ticks: s.ticks.max(1),
            });
        }
        Ok(out)
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Reference deterministic output captured for one trace sample (full bit-exact
/// state segment, full output segment, immutable table, FNV-1a hash, return val).
#[derive(Clone, Debug, PartialEq, Eq)]
struct SampleOracle {
    state_hash: u64,
    state_bytes: Vec<u8>,
    output_bytes: Vec<u8>,
    table_bytes: Vec<u8>,
    return_val: Option<ReturnVal>,
}

/// Benchmark metrics for one compiled `.wasm` binary across all trace samples.
#[derive(Clone, Debug, Serialize)]
pub struct BenchMetrics {
    pub wasm_bytes: usize,
    pub total_fuel: u64,
    pub dense_fuel: u64,
    pub sparse_fuel: u64,
    pub median_ns: u64,
    pub dense_median_ns: u64,
    pub sparse_median_ns: u64,
}

/// Evaluated, Lean-certified, bit-exact candidate record.
#[derive(Clone, Debug, Serialize)]
pub struct EvaluatedCandidate {
    pub candidate_id: usize,
    pub profile_name: String,
    pub stage_tag: String,
    pub step_count: usize,
    pub trace: String,
    pub analytical_cost: u64,
    pub metrics: BenchMetrics,
    pub fuel_speedup: f64,
    pub wall_speedup: f64,
    pub bit_exact: bool,
}

/// Configuration for [`tune_source`].
#[derive(Clone, Debug)]
pub struct TuneConfig {
    pub target: CpuTarget,
    pub entry_fn: Option<String>,
    pub hot_kernels: Vec<String>,
    pub top_k: usize,
    pub bench_repeats: usize,
    pub fuel_limit: u64,
    pub strict_prod: bool,
    /// Opt-in flag for Phase 1–21 imperative CoreAST regressions (`--internal-core-ir`).
    /// Defaults to `false` (declarative `.Wrela 2.0` surface only).
    pub internal_core_ir: bool,
}

impl TuneConfig {
    /// Explicit `--internal-core-ir` opt-in for compiler self-tests and Phase 1–21
    /// imperative CoreAST regression suites.
    pub fn internal_core_ir() -> Self {
        Self {
            internal_core_ir: true,
            ..Self::default()
        }
    }
}

impl Default for TuneConfig {
    fn default() -> Self {
        Self {
            target: CpuTarget::AppleM4,
            entry_fn: None,
            hot_kernels: Vec::new(),
            top_k: 32,
            bench_repeats: 7,
            fuel_limit: 50_000_000,
            strict_prod: false,
            internal_core_ir: false,
        }
    }
}

/// Complete certified auto-tuning result.
#[derive(Clone, Debug, Serialize)]
pub struct TuneReport {
    pub target: CpuTarget,
    pub entry_fn: String,
    pub kernel_name: String,
    pub rule_catalog_tier1: usize,
    pub rule_catalog_tier2: usize,
    pub tier2_egraphs_run: usize,
    pub tier1_egraphs_run: usize,
    pub candidates_extracted: usize,
    pub candidates_certified: usize,
    pub candidates_rejected_by_lean: usize,
    pub candidates_rejected_by_bench: usize,
    pub dev_baseline: BenchMetrics,
    pub winner: EvaluatedCandidate,
    pub bit_exact_verified: bool,
    pub lean_schedule_code: String,
    pub lean_schedule_module: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decl_dispatch: Option<DeclDispatchReport>,
    #[serde(skip)]
    pub winner_wasm: Vec<u8>,
    #[serde(skip)]
    pub dev_wasm: Vec<u8>,
}

fn pick_entry_fn(prog: &RvsdgProgJson, explicit: Option<&str>) -> Result<(String, String), TuneError> {
    if let Some(name) = explicit {
        if let Some(f) = prog
            .fns
            .iter()
            .find(|f| f.name == name || f.export == name)
        {
            return Ok((f.name.clone(), f.export.clone()));
        }
        return Ok((name.to_string(), name.to_string()));
    }
    // Prefer first `@step` function, else first non-comptime function.
    if let Some(f) = prog.fns.iter().find(|f| f.kind == "step" && !f.is_comptime) {
        return Ok((f.name.clone(), f.export.clone()));
    }
    if let Some(f) = prog.fns.iter().find(|f| !f.is_comptime) {
        return Ok((f.name.clone(), f.export.clone()));
    }
    Err(TuneError::NoExportedFunction)
}

fn fit_buffer(src: &[u8], target_len: usize) -> Vec<u8> {
    let mut out = vec![0u8; target_len];
    let n = src.len().min(target_len);
    out[..n].copy_from_slice(&src[..n]);
    out
}

fn benchmark_wasm(
    host: &WrelaHost,
    layout: MemoryLayout,
    wasm_bytes: &[u8],
    export_fn: &str,
    samples: &[DecodedSample],
    fuel_limit: u64,
    repeats: usize,
    fixed_inner_mult: Option<u32>,
    expected_oracles: Option<&[SampleOracle]>,
    candidate_id: usize,
) -> Result<(BenchMetrics, Vec<SampleOracle>, u32), TuneError> {
    let module = host.compile(wasm_bytes)?;
    let mut inst = module.instantiate_with_layout(layout)?;

    // Pass 1: warmup + exact fuel + bit-exact oracle check
    let mut total_fuel = 0u64;
    let mut dense_fuel = 0u64;
    let mut sparse_fuel = 0u64;
    let mut oracles = Vec::with_capacity(samples.len());

    for (idx, sample) in samples.iter().enumerate() {
        let st_buf = fit_buffer(&sample.state, layout.state_bytes);
        let in_buf = fit_buffer(&sample.input, layout.input_bytes);
        inst.load_buffers(&st_buf, &in_buf)?;
        let mut last_res = None;
        for _ in 0..sample.ticks {
            let res = inst.call_zero_args(export_fn, fuel_limit)?;
            total_fuel = total_fuel.saturating_add(res.fuel_used);
            match sample.regime {
                TraceRegime::Dense => dense_fuel = dense_fuel.saturating_add(res.fuel_used),
                TraceRegime::Sparse => sparse_fuel = sparse_fuel.saturating_add(res.fuel_used),
            }
            last_res = Some(res);
        }
        let res = last_res.unwrap();
        let oracle = SampleOracle {
            state_hash: res.state_hash,
            state_bytes: inst.state().to_vec(),
            output_bytes: inst.output().to_vec(),
            table_bytes: inst.table().to_vec(),
            return_val: res.return_val,
        };
        if let Some(exp_list) = expected_oracles {
            let exp = &exp_list[idx];
            if oracle != *exp {
                return Err(TuneError::BitExactMismatch {
                    candidate_id,
                    sample_idx: idx,
                    detail: format!(
                        "dev(hash=0x{:016x}, ret={:?}, state_eq={}, out_eq={}, table_eq={}) != cand(hash=0x{:016x}, ret={:?})",
                        exp.state_hash,
                        exp.return_val,
                        exp.state_bytes == oracle.state_bytes,
                        exp.output_bytes == oracle.output_bytes,
                        exp.table_bytes == oracle.table_bytes,
                        oracle.state_hash,
                        oracle.return_val
                    ),
                });
            }
        }
        oracles.push(oracle);
    }

    // Pass 2: timed repeats (computing median wall-clock ns across total, dense, and sparse)
    let reps = repeats.max(1);
    let mut total_times = Vec::with_capacity(reps);
    let mut dense_times = Vec::with_capacity(reps);
    let mut sparse_times = Vec::with_capacity(reps);

    // Use the exact same inner multiplier for both Dev baseline and every candidate
    // so wall-clock nanoseconds are apples-to-apples across all kernels.
    let inner_mult: u32 = fixed_inner_mult.unwrap_or_else(|| {
        if total_fuel < 2_000 {
            128
        } else if total_fuel < 20_000 {
            32
        } else {
            8
        }
    });

    for _ in 0..reps {
        let mut d_ns = 0u64;
        let mut s_ns = 0u64;
        for sample in samples {
            let st_buf = fit_buffer(&sample.state, layout.state_bytes);
            let in_buf = fit_buffer(&sample.input, layout.input_bytes);
            inst.load_buffers(&st_buf, &in_buf)?;
            let iters = sample.ticks.saturating_mul(inner_mult);
            let (elapsed, _) = inst.bench_zero_args(export_fn, fuel_limit, iters)?;
            match sample.regime {
                TraceRegime::Dense => d_ns = d_ns.saturating_add(elapsed),
                TraceRegime::Sparse => s_ns = s_ns.saturating_add(elapsed),
            }
        }
        dense_times.push(d_ns);
        sparse_times.push(s_ns);
        total_times.push(d_ns.saturating_add(s_ns));
    }
    total_times.sort_unstable();
    dense_times.sort_unstable();
    sparse_times.sort_unstable();
    let mid = reps / 2;

    Ok((
        BenchMetrics {
            wasm_bytes: wasm_bytes.len(),
            total_fuel,
            dense_fuel,
            sparse_fuel,
            median_ns: total_times[mid],
            dense_median_ns: dense_times[mid],
            sparse_median_ns: sparse_times[mid],
        },
        oracles,
        inner_mult,
    ))
}

/// Format an explicit, layout-independent Lean 4 `KernelSchedule` record
/// literal (comma-separated so it elaborates cleanly at any indentation,
/// both standalone and inside a `TargetScheduleTable` list).
pub fn format_lean_schedule_snippet(
    target: CpuTarget,
    kernel_name: &str,
    trace: &str,
    dev_fuel: u64,
    winner_fuel: u64,
    wall_speedup: f64,
) -> String {
    let escaped_trace = trace.replace('\\', "\\\\").replace('"', "\\\"");
    let escaped_kernel = kernel_name.replace('\\', "\\\\").replace('"', "\\\"");
    let fuel_speedup = if winner_fuel > 0 {
        dev_fuel as f64 / winner_fuel as f64
    } else {
        1.0
    };
    format!(
        "{{ target := {}, kernelName := \"{}\", traceStr := \"{}\", notes := \"wrela-tune certified: fuel {} -> {} ({:.2}x), wall {:.2}x\" }}",
        target.lean_ctor(),
        escaped_kernel,
        escaped_trace,
        dev_fuel,
        winner_fuel,
        fuel_speedup,
        wall_speedup
    )
}

fn sanitize_lean_ident(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() {
        out.insert(0, '_');
    }
    out
}

/// Format a complete, standalone, directly elaboratable Lean 4 module defining
/// the winning [`KernelSchedule`] for `target` (zero YAML or config files).
pub fn format_lean_schedule_module(
    target: CpuTarget,
    kernel_name: &str,
    trace: &str,
    dev_fuel: u64,
    winner_fuel: u64,
    wall_speedup: f64,
) -> String {
    let snippet = format_lean_schedule_snippet(
        target,
        kernel_name,
        trace,
        dev_fuel,
        winner_fuel,
        wall_speedup,
    );
    let k_id = sanitize_lean_ident(kernel_name);
    let t_id = sanitize_lean_ident(target.cli_name());
    format!(
        "import WrelaSpec.Schedules\n\nnamespace WrelaSpec\n\ndef tunedSchedule_{k_id}_{t_id} : KernelSchedule :=\n  {snippet}\n\ndef tunedSchedules_{k_id}_{t_id} : TargetScheduleTable :=\n  [tunedSchedule_{k_id}_{t_id}]\n\nend WrelaSpec\n"
    )
}

/// Run the complete Phase 5 auto-tuning pipeline on a `.Wrela` source file:
/// 1. Export certified Tier 1/2 rules & RVSDG JSON from Lean (`wrela-oracle`).
/// 2. Saturate Tier 2 -> Tier 1 -> Tier 2 e-graphs in `egg` and extract Top-K diverse traces.
/// 3. Certify every candidate trace via Lean `CompileProd.lean` (`wrela-oracle worker`).
/// 4. Benchmark all certified candidates in-process in `wrela-host` against dense & sparse traces,
///    asserting bit-exact agreement with `compileDev`.
/// 5. Return the deterministic certified winner, `.wasm` bytes, and explicit Lean schedule code.
pub fn tune_source(
    oracle: &OracleClient,
    source_path: &Path,
    trace_file: &TraceFileJson,
    cfg: &TuneConfig,
) -> Result<TuneReport, TuneError> {
    let source_bytes = std::fs::read(source_path).map_err(|e| TuneError::Io(e.to_string()))?;
    let catalog = oracle.export_rules()?;
    let rvsdg = oracle.export_rvsdg_with_mode(source_path, cfg.internal_core_ir)?;

    let decl_dispatch = rvsdg
        .decl_meta
        .as_ref()
        .map(|meta| dispatch_from_lower_tags(&rvsdg, &meta.tags, &meta.tunes, cfg.target));
    let layout = rvsdg
        .decl_meta
        .as_ref()
        .map(|meta| meta.layout.to_host_layout())
        .unwrap_or_else(MemoryLayout::default_micro);

    let preferred_fn = cfg
        .entry_fn
        .as_deref()
        .or(trace_file.entry_fn.as_deref());
    let (kernel_name, export_fn) = pick_entry_fn(&rvsdg, preferred_fn)?;
    let samples = trace_file.decode()?;

    let effective_top_k = decl_dispatch
        .as_ref()
        .and_then(|d| d.explicit_egg_top_k)
        .unwrap_or(cfg.top_k);
    let (mut candidates, sat_stats): (Vec<CandidateKernel>, SaturationStats) =
        extract_top_k_candidates_for_target(&rvsdg, &catalog, cfg.target, effective_top_k);

    // Phase 25: When tuning declarative `.Wrela 2.0` worlds with `dynamics` blocks,
    // automatically run STOKE MCMC superoptimization using the dispatched budget
    // and merge unique certified candidate traces into the search pool.
    if let Some(ref disp) = decl_dispatch {
        if disp.stoke_budget_total > 0 {
            let stoke_cfg = StokeConfig {
                target: cfg.target,
                iterations: disp.stoke_budget_total.clamp(16, 128),
                max_candidates: 8,
                ..StokeConfig::default()
            };
            let stoke_cands = stoke_mcmc_superoptimize(&rvsdg, &catalog, &stoke_cfg);
            let mut seen: HashSet<String> = candidates.iter().map(|c| c.trace.clone()).collect();
            let mut next_id = candidates.len();
            for mut sc in stoke_cands {
                if !sc.trace.is_empty() && seen.insert(sc.trace.clone()) {
                    sc.id = next_id;
                    next_id += 1;
                    candidates.push(sc);
                }
            }
        }
    }

    let mut worker = oracle.spawn_worker()?;

    // 1. Compile and benchmark `compileDev` baseline.
    let dev_out = worker.compile_dev_with_mode(&source_bytes, cfg.internal_core_ir)?;
    let layout = dev_out.layout.unwrap_or(layout);
    let host = WrelaHost::new(HostConfig {
        max_instances: 8,
        max_memory_bytes: (layout.wasm_pages() * WASM_PAGE_BYTES).max(WASM_PAGE_BYTES),
        ..HostConfig::default()
    })?;
    let (dev_metrics, dev_oracles, inner_mult) = benchmark_wasm(
        &host,
        layout,
        &dev_out.wasm_bytes,
        &export_fn,
        &samples,
        cfg.fuel_limit,
        cfg.bench_repeats,
        None,
        None,
        usize::MAX,
    )?;

    // 2. Certify and benchmark every Top-K candidate in-process in `wrela-host`.
    let hot_kernels: Vec<String> = if !cfg.hot_kernels.is_empty() {
        cfg.hot_kernels.clone()
    } else if cfg.strict_prod && cfg.internal_core_ir {
        vec![kernel_name.clone()]
    } else {
        Vec::new()
    };

    let mut evaluated: Vec<(EvaluatedCandidate, Vec<u8>)> = Vec::new();
    let mut rejected_by_lean = 0usize;
    let mut rejected_by_bench = 0usize;

    for cand in &candidates {
        let cert = match worker.compile_prod_with_mode(
            &source_bytes,
            Some(&cand.trace),
            true, // Every candidate MUST be strictly certified as `.optimized`!
            &hot_kernels,
            cfg.internal_core_ir,
        ) {
            Ok(c) if c.mode == "optimized" => c,
            _ => {
                rejected_by_lean += 1;
                continue;
            }
        };

        let metrics = match benchmark_wasm(
            &host,
            layout,
            &cert.wasm_bytes,
            &export_fn,
            &samples,
            cfg.fuel_limit,
            cfg.bench_repeats,
            Some(inner_mult),
            Some(&dev_oracles),
            cand.id,
        ) {
            Ok((m, _, _)) => m,
            Err(e @ TuneError::BitExactMismatch { .. }) => return Err(e),
            Err(_) => {
                rejected_by_bench += 1;
                continue;
            }
        };

        let fuel_speedup = if metrics.total_fuel > 0 {
            dev_metrics.total_fuel as f64 / metrics.total_fuel as f64
        } else {
            1.0
        };
        let wall_speedup = if metrics.median_ns > 0 {
            dev_metrics.median_ns as f64 / metrics.median_ns as f64
        } else {
            1.0
        };

        evaluated.push((
            EvaluatedCandidate {
                candidate_id: cand.id,
                profile_name: cand.profile_name.clone(),
                stage_tag: cand.stage_tag.clone(),
                step_count: cand.steps.len(),
                trace: cand.trace.clone(),
                analytical_cost: cand.analytical_cost,
                metrics,
                fuel_speedup,
                wall_speedup,
                bit_exact: true,
            },
            cert.wasm_bytes,
        ));
    }

    if evaluated.is_empty() {
        if cfg.strict_prod {
            return Err(TuneError::NoCertifiedCandidate { strict_prod: true });
        }
        // Non-strict fallback to `compileDev` when no rewrite applies.
        let fallback = EvaluatedCandidate {
            candidate_id: 0,
            profile_name: "fallback_dev".to_string(),
            stage_tag: "dev".to_string(),
            step_count: 0,
            trace: String::new(),
            analytical_cost: 0,
            metrics: dev_metrics.clone(),
            fuel_speedup: 1.0,
            wall_speedup: 1.0,
            bit_exact: true,
        };
        let lean_code = format_lean_schedule_snippet(
            cfg.target,
            &kernel_name,
            "",
            dev_metrics.total_fuel,
            dev_metrics.total_fuel,
            1.0,
        );
        let lean_mod = format_lean_schedule_module(
            cfg.target,
            &kernel_name,
            "",
            dev_metrics.total_fuel,
            dev_metrics.total_fuel,
            1.0,
        );
        return Ok(TuneReport {
            target: cfg.target,
            entry_fn: export_fn,
            kernel_name,
            rule_catalog_tier1: catalog.tier1_count,
            rule_catalog_tier2: catalog.tier2_count,
            tier2_egraphs_run: sat_stats.tier2_egraphs_run,
            tier1_egraphs_run: sat_stats.tier1_egraphs_run,
            candidates_extracted: candidates.len(),
            candidates_certified: 0,
            candidates_rejected_by_lean: rejected_by_lean,
            candidates_rejected_by_bench: rejected_by_bench,
            dev_baseline: dev_metrics,
            winner: fallback,
            bit_exact_verified: true,
            lean_schedule_code: lean_code,
            lean_schedule_module: lean_mod,
            decl_dispatch,
            winner_wasm: dev_out.wasm_bytes.clone(),
            dev_wasm: dev_out.wasm_bytes,
        });
    }

    // 3. Reproducible, target-aware winner selection:
    //    Primary key: deterministic `total_fuel` (exact Wasmtime fuel).
    //    Secondary key: target-specific commensurable `analytical_cost` (so
    //    Apple M4 vs RPi5 vs x86_64 select target-specialized schedules among
    //    equal-fuel schedules), then `wasm_bytes`, `step_count`, and `trace`
    //    (ensuring 100% reproducible schedules independent of OS wall-clock jitter).
    evaluated.sort_by(|(a, _), (b, _)| {
        a.metrics
            .total_fuel
            .cmp(&b.metrics.total_fuel)
            .then_with(|| a.analytical_cost.cmp(&b.analytical_cost))
            .then_with(|| a.metrics.wasm_bytes.cmp(&b.metrics.wasm_bytes))
            .then_with(|| a.step_count.cmp(&b.step_count))
            .then_with(|| a.trace.cmp(&b.trace))
    });

    let certified_count = evaluated.len();
    let (winner, winner_wasm) = evaluated.remove(0);

    // 4. Final Lean certification re-check of the winning trace (guarantees the
    //    emitted binary is freshly certified by `CompileProd.lean` / `DeclPipeline.lean`).
    let final_cert = worker.compile_prod_with_mode(
        &source_bytes,
        Some(&winner.trace),
        true,
        &hot_kernels,
        cfg.internal_core_ir,
    )?;
    debug_assert_eq!(final_cert.wasm_bytes, winner_wasm);

    let lean_schedule_code = format_lean_schedule_snippet(
        cfg.target,
        &kernel_name,
        &winner.trace,
        dev_metrics.total_fuel,
        winner.metrics.total_fuel,
        winner.wall_speedup,
    );
    let lean_schedule_module = format_lean_schedule_module(
        cfg.target,
        &kernel_name,
        &winner.trace,
        dev_metrics.total_fuel,
        winner.metrics.total_fuel,
        winner.wall_speedup,
    );

    Ok(TuneReport {
        target: cfg.target,
        entry_fn: export_fn,
        kernel_name,
        rule_catalog_tier1: catalog.tier1_count,
        rule_catalog_tier2: catalog.tier2_count,
        tier2_egraphs_run: sat_stats.tier2_egraphs_run,
        tier1_egraphs_run: sat_stats.tier1_egraphs_run,
        candidates_extracted: candidates.len(),
        candidates_certified: certified_count,
        candidates_rejected_by_lean: rejected_by_lean,
        candidates_rejected_by_bench: rejected_by_bench,
        dev_baseline: dev_metrics,
        winner,
        bit_exact_verified: true,
        lean_schedule_code,
        lean_schedule_module,
        decl_dispatch,
        winner_wasm: final_cert.wasm_bytes,
        dev_wasm: dev_out.wasm_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_rejects_oversized_state_or_input_hex() {
        let oversized = "aa".repeat(STATE_SIZE + 1);
        let tf = TraceFileJson {
            entry_fn: None,
            samples: vec![TraceSampleJson {
                regime: TraceRegime::Dense,
                state_hex: oversized,
                input_hex: String::new(),
                ticks: 1,
            }],
        };
        let err = tf.decode().unwrap_err();
        assert!(matches!(err, TuneError::InvalidTrace(_)));
    }

    #[test]
    fn lean_schedule_module_contains_valid_record_and_table() {
        let m = format_lean_schedule_module(
            CpuTarget::Rpi5,
            "hot-kernel",
            "t2:0:-:gamma_const_true",
            1000,
            600,
            1.25,
        );
        assert!(m.contains("import WrelaSpec.Schedules"));
        assert!(m.contains("def tunedSchedule_hot_kernel_rpi5 : KernelSchedule :="));
        assert!(m.contains("target := .rpi5, kernelName := \"hot-kernel\", traceStr := \"t2:0:-:gamma_const_true\""));
    }
}
