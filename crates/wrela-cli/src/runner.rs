//! Core execution engine for `wrela test` (multi-core application DST seed
//! spray, `@eval` non-interference verification, Wasmtime snapshot + `@reversible`
//! rewind replay) and `wrela bench` (deterministic fuel, throughput, and state
//! snapshot/restore latency).
//!
//! Strictly syntax-blind on `.Wrela` source: all compilation happens inside Lean
//! (`wrela-oracle`), and test / eval / inverse entry points are discovered from
//! the compiled `.wasm` module's export table.

use rayon::prelude::*;
use serde::Serialize;
use std::collections::BTreeSet;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;
use wrela_host::{
    fnv1a_64, HostConfig, HostError, MemoryLayout, WrelaHost, WrelaModule, INPUT_SIZE,
    WASM_PAGE_BYTES,
};

fn host_for_layout(layout: MemoryLayout, max_instances: u32) -> Result<WrelaHost, HostError> {
    let min_mem = (layout.wasm_pages() * WASM_PAGE_BYTES).max(WASM_PAGE_BYTES);
    WrelaHost::new(HostConfig {
        max_instances: max_instances.max(4),
        max_memory_bytes: min_mem,
        ..HostConfig::default()
    })
}
use wrela_tune::{
    DeclLayoutJson, WorkerCompiler, LowerTagsJson, OracleClient, OracleError, TuneDeclJson,
};

#[derive(Debug)]
pub enum CliError {
    Oracle(OracleError),
    Host(HostError),
    Gpu(String),
    Io(String),
    ToolNotFound(String),
    NoTestExports,
    NoBenchmarkExport,
    InvalidArg(String),
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Oracle(e) => write!(f, "oracle error: {e}"),
            Self::Host(e) => write!(f, "wrela-host error: {e}"),
            Self::Gpu(e) => write!(f, "wrela-gpu error: {e}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::ToolNotFound(e) => write!(f, "tool binary not found: {e}"),
            Self::NoTestExports => write!(f, "no exported `test_*` functions found in module"),
            Self::NoBenchmarkExport => write!(f, "no callable exported function found in module"),
            Self::InvalidArg(e) => write!(f, "invalid argument: {e}"),
        }
    }
}

impl std::error::Error for CliError {}

impl From<OracleError> for CliError {
    fn from(e: OracleError) -> Self {
        Self::Oracle(e)
    }
}

impl From<HostError> for CliError {
    fn from(e: HostError) -> Self {
        Self::Host(e)
    }
}

/// Fixed-layout `DstReport` decoded from `output[0..16]` (little-endian `i32`s),
/// matching `cartridges/std/dst.Wrela`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct DstReport {
    pub fail_code: i32,
    pub tick: i32,
    pub actual: i32,
    pub expected: i32,
}

impl DstReport {
    pub fn decode_from_output(output: &[u8]) -> Self {
        let rd = |off: usize| -> i32 {
            let mut b = [0u8; 4];
            if off + 4 <= output.len() {
                b.copy_from_slice(&output[off..off + 4]);
            }
            i32::from_le_bytes(b)
        };
        Self {
            fail_code: rd(0),
            tick: rd(4),
            actual: rd(8),
            expected: rd(12),
        }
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

/// Populate deterministic 1024-byte `input` buffer for `(seed, tick)`:
/// - `input[0..8]`   = `seed` (little-endian `u64`)
/// - `input[8..12]`  = `tick` (little-endian `u32`)
/// - `input[12..16]` = mixed seed^tick word
/// - `input[16..1024]` = deterministic SplitMix64 byte stream seeded by `(seed, tick)`
pub fn fill_seed_input(buf: &mut [u8; INPUT_SIZE], seed: u64, tick: u32) {
    buf[0..8].copy_from_slice(&seed.to_le_bytes());
    buf[8..12].copy_from_slice(&tick.to_le_bytes());
    let head_mix = ((seed as u32) ^ tick.wrapping_mul(0x9E37_79B9)).to_le_bytes();
    buf[12..16].copy_from_slice(&head_mix);
    let mut st = seed ^ ((tick as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    let mut off = 16;
    while off + 8 <= INPUT_SIZE {
        st = splitmix64(st);
        buf[off..off + 8].copy_from_slice(&st.to_le_bytes());
        off += 8;
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

/// Discover `wrela-dst` binary in standard workspace paths.
pub fn discover_wrela_dst(explicit: Option<&Path>) -> Result<PathBuf, CliError> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(CliError::ToolNotFound(p.display().to_string()));
    }
    if let Ok(env_p) = std::env::var("WRELA_DST") {
        let p = PathBuf::from(&env_p);
        if p.is_file() {
            return Ok(p);
        }
    }
    let candidates = [
        PathBuf::from("spec/.lake/build/bin/wrela-dst"),
        PathBuf::from("../spec/.lake/build/bin/wrela-dst"),
        PathBuf::from("../../spec/.lake/build/bin/wrela-dst"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-dst"),
    ];
    for c in candidates {
        if c.is_file() {
            return Ok(c);
        }
    }
    Err(CliError::ToolNotFound(
        "wrela-dst (run `cd spec && lake build`)".to_string(),
    ))
}

/// Discover `wrela-exec` binary in standard workspace paths.
pub fn discover_wrela_exec(explicit: Option<&Path>) -> Result<PathBuf, CliError> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(CliError::ToolNotFound(p.display().to_string()));
    }
    if let Ok(env_p) = std::env::var("WRELA_EXEC") {
        let p = PathBuf::from(&env_p);
        if p.is_file() {
            return Ok(p);
        }
    }
    let mut candidates = vec![
        PathBuf::from("target/release/wrela-exec"),
        PathBuf::from("target/debug/wrela-exec"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/release/wrela-exec"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/debug/wrela-exec"),
    ];
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            candidates.insert(0, dir.join("wrela-exec"));
        }
    }
    for c in candidates {
        if c.is_file() {
            return Ok(c);
        }
    }
    Err(CliError::ToolNotFound(
        "wrela-exec (run `cargo build --offline -p wrela-exec`)".to_string(),
    ))
}

/// Compile a `.Wrela` source file once via Lean's `wrela-oracle compile`.
#[derive(Clone, Debug, Serialize)]
pub struct BuildOutput {
    pub mode: String,
    pub wasm_bytes_len: usize,
    pub state_table_hash: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub world_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layout: Option<DeclLayoutJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tags: Option<LowerTagsJson>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tunes: Vec<TuneDeclJson>,
    #[serde(skip)]
    pub wasm_bytes: Vec<u8>,
}

impl BuildOutput {
    pub fn host_layout(&self) -> MemoryLayout {
        self.layout
            .map(|l| l.to_host_layout())
            .unwrap_or_else(MemoryLayout::default_micro)
    }
}

/// Output from Phase 25 dual-target build (`wrela build --target both`) emitting
/// BOTH Lean-certified `.wasm` (`AuditWasm`) and `naga`-audited `.wgsl` (`AuditWGSL`).
#[derive(Clone, Debug, Serialize)]
pub struct DualBuildOutput {
    pub world_name: String,
    pub mode: String,
    pub entry_fn: String,
    pub layout: DeclLayoutJson,
    pub wasm_bytes_len: usize,
    pub wgsl_bytes_len: usize,
    pub state_table_hash: u64,
    pub audit_report: wrela_gpu::WgslAuditReport,
    pub tags: LowerTagsJson,
    pub tunes: Vec<TuneDeclJson>,
    #[serde(skip)]
    pub wasm_bytes: Vec<u8>,
    #[serde(skip_serializing)]
    pub wgsl_source: String,
}

#[derive(Clone, Debug, Default)]
pub struct BuildOptions {
    pub trace: Option<String>,
    pub trace_file: Option<PathBuf>,
    pub target: Option<String>,
    pub kernel: Option<String>,
    pub hot_kernels: Vec<String>,
    pub strict_prod: bool,
    /// Opt-in flag for Phase 1–21 imperative CoreAST regressions (`--internal-core-ir`).
    /// Defaults to `false` (declarative `.Wrela 2.0` surface only).
    pub internal_core_ir: bool,
}

impl BuildOptions {
    /// Explicit `--internal-core-ir` opt-in for compiler self-tests and Phase 1–21
    /// imperative CoreAST regression suites.
    pub fn internal_core_ir() -> Self {
        Self {
            internal_core_ir: true,
            ..Self::default()
        }
    }
}

pub fn compile_via_oracle(
    oracle: &OracleClient,
    source_path: &Path,
    opts: &BuildOptions,
) -> Result<BuildOutput, CliError> {
    let mut cmd = Command::new(oracle.bin_path());
    cmd.arg("compile").arg("--source").arg(source_path);
    if let Some(ref tr) = opts.trace {
        cmd.arg("--trace").arg(tr);
    }
    if let Some(ref tf) = opts.trace_file {
        cmd.arg("--trace-file").arg(tf);
    }
    if let Some(ref tgt) = opts.target {
        cmd.arg("--target").arg(tgt);
    }
    if let Some(ref kn) = opts.kernel {
        cmd.arg("--kernel").arg(kn);
    }
    if !opts.hot_kernels.is_empty() {
        cmd.arg("--hot-kernel").arg(opts.hot_kernels.join(","));
    }
    if opts.strict_prod {
        cmd.arg("--strict-prod");
    }
    if opts.internal_core_ir {
        cmd.arg("--internal-core-ir");
    }
    let out = cmd.output().map_err(|e| CliError::Io(e.to_string()))?;
    if !out.status.success() {
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(CliError::Oracle(OracleError::CommandFailed(format!(
            "wrela-oracle compile failed (exit {:?}): stdout={stdout} stderr={stderr}",
            out.status.code()
        ))));
    }
    let js: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| CliError::Oracle(OracleError::Json(e.to_string())))?;
    let mode = js["mode"].as_str().unwrap_or("unknown").to_string();
    let wasm_hex = js["wasmHex"]
        .as_str()
        .ok_or_else(|| CliError::Oracle(OracleError::Json("missing wasmHex".to_string())))?;
    let wasm_bytes = wrela_tune::oracle::hex_decode(wasm_hex)
        .map_err(|e| CliError::Oracle(OracleError::Json(e)))?;
    let hash = fnv1a_64(&wasm_bytes);
    let world_name = js["world"].as_str().map(|s| s.to_string());
    let layout: Option<DeclLayoutJson> = js
        .get("layout")
        .and_then(|v| serde_json::from_value(v.clone()).ok());
    let tags: Option<LowerTagsJson> = js
        .get("tags")
        .and_then(|v| serde_json::from_value(v.clone()).ok());
    let tunes: Vec<TuneDeclJson> = js
        .get("tunes")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    Ok(BuildOutput {
        mode,
        wasm_bytes_len: wasm_bytes.len(),
        state_table_hash: hash,
        world_name,
        layout,
        tags,
        tunes,
        wasm_bytes,
    })
}

/// Phase 25: Compile one declarative `.Wrela 2.0` source file to BOTH certified
/// `.wasm` (`AuditWasm`) and certified `.wgsl` (`AuditWGSL`, validated with `naga`
/// zero-float audit) in a single Lean `wrela-oracle compile --target both` call.
pub fn compile_both_via_oracle(
    oracle: &OracleClient,
    source_path: &Path,
    entry_fn: Option<&str>,
    opts: &BuildOptions,
) -> Result<DualBuildOutput, CliError> {
    if opts.internal_core_ir {
        return Err(CliError::InvalidArg(
            "--target both is supported for declarative .Wrela 2.0 sources (omit --internal-core-ir)"
                .to_string(),
        ));
    }
    static NEXT_BOTH_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = NEXT_BOTH_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tag = fnv1a_64(source_path.to_string_lossy().as_bytes());
    let tmp_wasm = std::env::temp_dir().join(format!(
        "wrela_both_{}_{}_{}.wasm",
        std::process::id(),
        seq,
        tag
    ));
    let tmp_wgsl = std::env::temp_dir().join(format!(
        "wrela_both_{}_{}_{}.wgsl",
        std::process::id(),
        seq,
        tag
    ));

    let mut cmd = Command::new(oracle.bin_path());
    cmd.arg("compile")
        .arg("--source")
        .arg(source_path)
        .arg("--target")
        .arg("both")
        .arg("--out")
        .arg(&tmp_wasm)
        .arg("--wgsl-out")
        .arg(&tmp_wgsl);
    if let Some(en) = entry_fn {
        cmd.arg("--entry").arg(en);
    }
    if let Some(ref tr) = opts.trace {
        cmd.arg("--trace").arg(tr);
    }
    if let Some(ref tf) = opts.trace_file {
        cmd.arg("--trace-file").arg(tf);
    }
    if !opts.hot_kernels.is_empty() {
        cmd.arg("--hot-kernel").arg(opts.hot_kernels.join(","));
    }
    if opts.strict_prod {
        cmd.arg("--strict-prod");
    }

    let out = cmd.output().map_err(|e| CliError::Io(e.to_string()))?;
    if !out.status.success() {
        let _ = std::fs::remove_file(&tmp_wasm);
        let _ = std::fs::remove_file(&tmp_wgsl);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(CliError::Oracle(OracleError::CommandFailed(format!(
            "wrela-oracle compile --target both failed (exit {:?}): stdout={stdout} stderr={stderr}",
            out.status.code()
        ))));
    }
    let js: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| CliError::Oracle(OracleError::Json(e.to_string())))?;
    let wasm_bytes = std::fs::read(&tmp_wasm).map_err(|e| CliError::Io(e.to_string()))?;
    let wgsl_source =
        std::fs::read_to_string(&tmp_wgsl).map_err(|e| CliError::Io(e.to_string()))?;
    let _ = std::fs::remove_file(&tmp_wasm);
    let _ = std::fs::remove_file(&tmp_wgsl);

    let audit_report = wrela_gpu::validate_wgsl_zero_float(&wgsl_source)
        .map_err(|e| CliError::Gpu(format!("naga zero-float audit failed: {e}")))?;

    let world_name = js["world"].as_str().unwrap_or("").to_string();
    let mode = js["mode"].as_str().unwrap_or("unknown").to_string();
    let resolved_entry = js["entryFn"]
        .as_str()
        .unwrap_or("step_world")
        .to_string();
    let layout: DeclLayoutJson = serde_json::from_value(js["layout"].clone())
        .map_err(|e| CliError::Oracle(OracleError::Json(format!("layout: {e}"))))?;
    let tags: LowerTagsJson = serde_json::from_value(js["tags"].clone())
        .map_err(|e| CliError::Oracle(OracleError::Json(format!("tags: {e}"))))?;
    let tunes: Vec<TuneDeclJson> = js
        .get("tunes")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    let hash = fnv1a_64(&wasm_bytes);

    Ok(DualBuildOutput {
        world_name,
        mode,
        entry_fn: resolved_entry,
        layout,
        wasm_bytes_len: wasm_bytes.len(),
        wgsl_bytes_len: wgsl_source.len(),
        state_table_hash: hash,
        audit_report,
        tags,
        tunes,
        wasm_bytes,
        wgsl_source,
    })
}

/// Output from Lean's certified `compile-wgsl` + `naga` zero-float audit.
#[derive(Clone, Debug, Serialize)]
pub struct WgslBuildOutput {
    pub mode: String,
    pub entry_fn: String,
    pub wgsl_bytes_len: usize,
    pub audit_report: wrela_gpu::WgslAuditReport,
    #[serde(skip_serializing)]
    pub wgsl_source: String,
}

/// Compile a `.Wrela` source file to Lean-certified `AuditWGSL` via
/// `wrela-oracle compile-wgsl` AND validate zero-float compliance via `naga`.
pub fn compile_wgsl_via_oracle(
    oracle: &OracleClient,
    source_path: &Path,
    entry_fn: Option<&str>,
    opts: &BuildOptions,
) -> Result<WgslBuildOutput, CliError> {
    static NEXT_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = NEXT_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_path = std::env::temp_dir().join(format!(
        "wrela_wgsl_{}_{}_{}.wgsl",
        std::process::id(),
        seq,
        fnv1a_64(source_path.to_string_lossy().as_bytes())
    ));
    let mut cmd = Command::new(oracle.bin_path());
    cmd.arg("compile-wgsl")
        .arg("--source")
        .arg(source_path)
        .arg("--out")
        .arg(&tmp_path);
    if let Some(en) = entry_fn {
        cmd.arg("--entry").arg(en);
    }
    if let Some(ref tr) = opts.trace {
        cmd.arg("--trace").arg(tr);
    }
    if let Some(ref tf) = opts.trace_file {
        cmd.arg("--trace-file").arg(tf);
    }
    if !opts.hot_kernels.is_empty() {
        cmd.arg("--hot-kernel").arg(opts.hot_kernels.join(","));
    }
    if opts.strict_prod {
        cmd.arg("--strict-prod");
    }
    if opts.internal_core_ir {
        cmd.arg("--internal-core-ir");
    }
    let out = cmd.output().map_err(|e| CliError::Io(e.to_string()))?;
    if !out.status.success() {
        let _ = std::fs::remove_file(&tmp_path);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(CliError::Oracle(OracleError::CommandFailed(format!(
            "wrela-oracle compile-wgsl failed (exit {:?}): stdout={stdout} stderr={stderr}",
            out.status.code()
        ))));
    }
    let js: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| CliError::Oracle(OracleError::Json(e.to_string())))?;
    let resolved_entry = js["entryFn"]
        .as_str()
        .unwrap_or_else(|| entry_fn.unwrap_or(""))
        .to_string();
    let wgsl_source = std::fs::read_to_string(&tmp_path).map_err(|e| CliError::Io(e.to_string()))?;
    let _ = std::fs::remove_file(&tmp_path);

    let audit_report = wrela_gpu::validate_wgsl_zero_float(&wgsl_source)
        .map_err(|e| CliError::Gpu(format!("naga zero-float audit failed: {e}")))?;

    Ok(WgslBuildOutput {
        mode: "audit_wgsl".to_string(),
        entry_fn: resolved_entry,
        wgsl_bytes_len: wgsl_source.len(),
        audit_report,
        wgsl_source,
    })
}

fn load_trace_opt(opts: &BuildOptions) -> Result<Option<String>, CliError> {
    if let Some(ref tr) = opts.trace {
        return Ok(Some(tr.clone()));
    }
    if let Some(ref tf) = opts.trace_file {
        let s = std::fs::read_to_string(tf).map_err(|e| CliError::Io(e.to_string()))?;
        return Ok(Some(s));
    }
    Ok(None)
}

/// Phase 32: Persistent worker compilation via `wrela-oracle`,
/// producing bit-identical `.wasm` bytes to `compile_via_oracle`.
pub fn compile_with_worker(
    compiler: &WorkerCompiler,
    source_path: &Path,
    opts: &BuildOptions,
) -> Result<BuildOutput, CliError> {
    let src_bytes = std::fs::read(source_path).map_err(|e| CliError::Io(e.to_string()))?;
    let trace = load_trace_opt(opts)?;
    let out = compiler
        .compile_bytes(
            &src_bytes,
            trace.as_deref(),
            opts.strict_prod,
            &opts.hot_kernels,
            None,
            opts.target.as_deref(),
            opts.kernel.as_deref(),
            opts.internal_core_ir,
        )
        .map_err(|e| CliError::Oracle(OracleError::CommandFailed(e)))?;
    let js = &out.meta;
    let mode = js["mode"].as_str().unwrap_or("unknown").to_string();
    let hash = fnv1a_64(&out.wasm_bytes);
    let world_name = js["world"].as_str().map(|s| s.to_string());
    let layout: Option<DeclLayoutJson> = js
        .get("layout")
        .and_then(|v| serde_json::from_value(v.clone()).ok());
    let tags: Option<LowerTagsJson> = js
        .get("tags")
        .and_then(|v| serde_json::from_value(v.clone()).ok());
    let tunes: Vec<TuneDeclJson> = js
        .get("tunes")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    Ok(BuildOutput {
        mode,
        wasm_bytes_len: out.wasm_bytes.len(),
        state_table_hash: hash,
        world_name,
        layout,
        tags,
        tunes,
        wasm_bytes: out.wasm_bytes,
    })
}

/// Phase 32: Persistent worker dual-target (`AuditWasm` + `AuditWGSL`)
/// compilation via `wrela-oracle` with `naga` zero-float audit.
pub fn compile_both_with_worker(
    compiler: &WorkerCompiler,
    source_path: &Path,
    entry_fn: Option<&str>,
    opts: &BuildOptions,
) -> Result<DualBuildOutput, CliError> {
    if opts.internal_core_ir {
        return Err(CliError::InvalidArg(
            "--target both is supported for declarative .Wrela 2.0 sources (omit --internal-core-ir)"
                .to_string(),
        ));
    }
    let src_bytes = std::fs::read(source_path).map_err(|e| CliError::Io(e.to_string()))?;
    let trace = load_trace_opt(opts)?;
    let out = compiler
        .compile_bytes(
            &src_bytes,
            trace.as_deref(),
            opts.strict_prod,
            &opts.hot_kernels,
            entry_fn,
            Some("both"),
            None,
            false,
        )
        .map_err(|e| CliError::Oracle(OracleError::CommandFailed(e)))?;
    let audit_report = wrela_gpu::validate_wgsl_zero_float(&out.wgsl_source)
        .map_err(|e| CliError::Gpu(format!("naga zero-float audit failed: {e}")))?;
    let js = &out.meta;
    let world_name = js["world"].as_str().unwrap_or("").to_string();
    let mode = js["mode"].as_str().unwrap_or("unknown").to_string();
    let resolved_entry = js["entryFn"]
        .as_str()
        .unwrap_or("step_world")
        .to_string();
    let layout: DeclLayoutJson = serde_json::from_value(js["layout"].clone())
        .map_err(|e| CliError::Oracle(OracleError::Json(format!("layout: {e}"))))?;
    let tags: LowerTagsJson = serde_json::from_value(js["tags"].clone())
        .map_err(|e| CliError::Oracle(OracleError::Json(format!("tags: {e}"))))?;
    let tunes: Vec<TuneDeclJson> = js
        .get("tunes")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    let hash = fnv1a_64(&out.wasm_bytes);
    Ok(DualBuildOutput {
        world_name,
        mode,
        entry_fn: resolved_entry,
        layout,
        wasm_bytes_len: out.wasm_bytes.len(),
        wgsl_bytes_len: out.wgsl_source.len(),
        state_table_hash: hash,
        audit_report,
        tags,
        tunes,
        wasm_bytes: out.wasm_bytes,
        wgsl_source: out.wgsl_source,
    })
}

/// Phase 32: Persistent worker `AuditWGSL` compilation via `wrela-oracle`
/// with `naga` zero-float audit.
pub fn compile_wgsl_with_worker(
    compiler: &WorkerCompiler,
    source_path: &Path,
    entry_fn: Option<&str>,
    opts: &BuildOptions,
) -> Result<WgslBuildOutput, CliError> {
    let src_bytes = std::fs::read(source_path).map_err(|e| CliError::Io(e.to_string()))?;
    let trace = load_trace_opt(opts)?;
    let out = compiler
        .compile_bytes(
            &src_bytes,
            trace.as_deref(),
            opts.strict_prod,
            &opts.hot_kernels,
            entry_fn,
            Some("wgsl"),
            None,
            opts.internal_core_ir,
        )
        .map_err(|e| CliError::Oracle(OracleError::CommandFailed(e)))?;
    let resolved_entry = out.meta["entryFn"]
        .as_str()
        .unwrap_or_else(|| entry_fn.unwrap_or(""))
        .to_string();
    let audit_report = wrela_gpu::validate_wgsl_zero_float(&out.wgsl_source)
        .map_err(|e| CliError::Gpu(format!("naga zero-float audit failed: {e}")))?;
    Ok(WgslBuildOutput {
        mode: "audit_wgsl".to_string(),
        entry_fn: resolved_entry,
        wgsl_bytes_len: out.wgsl_source.len(),
        audit_report,
        wgsl_source: out.wgsl_source,
    })
}

/// Default Phase 32 compiler entrypoint: uses a persistent Lean worker when
/// `--oracle` is not explicitly overridden and `wrela-oracle` is available,
/// falling back cleanly to `wrela-oracle` subprocess otherwise.
pub fn compile_auto(
    oracle_bin: Option<&Path>,
    source_path: &Path,
    opts: &BuildOptions,
) -> Result<BuildOutput, CliError> {
    if oracle_bin.is_none() {
        if let Ok(compiler) = WorkerCompiler::global() {
            return compile_with_worker(compiler, source_path, opts);
        }
    }
    let oracle = OracleClient::discover(oracle_bin)?;
    compile_via_oracle(&oracle, source_path, opts)
}

pub fn compile_both_auto(
    oracle_bin: Option<&Path>,
    source_path: &Path,
    entry_fn: Option<&str>,
    opts: &BuildOptions,
) -> Result<DualBuildOutput, CliError> {
    if oracle_bin.is_none() {
        if let Ok(compiler) = WorkerCompiler::global() {
            return compile_both_with_worker(compiler, source_path, entry_fn, opts);
        }
    }
    let oracle = OracleClient::discover(oracle_bin)?;
    compile_both_via_oracle(&oracle, source_path, entry_fn, opts)
}

pub fn compile_wgsl_auto(
    oracle_bin: Option<&Path>,
    source_path: &Path,
    entry_fn: Option<&str>,
    opts: &BuildOptions,
) -> Result<WgslBuildOutput, CliError> {
    if oracle_bin.is_none() {
        if let Ok(compiler) = WorkerCompiler::global() {
            return compile_wgsl_with_worker(compiler, source_path, entry_fn, opts);
        }
    }
    let oracle = OracleClient::discover(oracle_bin)?;
    compile_wgsl_via_oracle(&oracle, source_path, entry_fn, opts)
}

/// GPU dual-backend benchmark report (`wrela bench <file> --gpu`).
#[derive(Clone, Debug, Serialize)]
pub struct GpuBenchReport {
    pub ok: bool,
    pub device: wrela_gpu::GpuDeviceInfo,
    pub wgsl_audit: wrela_gpu::WgslAuditReport,
    pub wasm_state_hash: String,
    pub wgsl_state_hash: String,
    pub parity_exact: bool,
    pub burst_lanes: u32,
    pub burst_steps: u32,
    pub burst_parity_exact: bool,
    pub burst_sparse_defect_workgroups: u32,
    pub cpu_burst_wall_us: u64,
    pub gpu_burst_wall_us: u64,
    pub gpu_speedup_x: f64,
}

/// Run dual-backend parity (`AuditWasm` vs `AuditWGSL`) plus parallel `tier-l`/SDF
/// GPU burst benchmark (`wrela bench --gpu`).
pub fn run_gpu_bench(
    oracle: &OracleClient,
    source_path: &Path,
    entry_fn: Option<&str>,
    opts: &BuildOptions,
) -> Result<GpuBenchReport, CliError> {
    let mut wasm_opts = opts.clone();
    if wasm_opts.target.as_deref() == Some("wgsl") {
        wasm_opts.target = None;
    }
    let built_wasm = compile_via_oracle(oracle, source_path, &wasm_opts)?;
    let built_wgsl = compile_wgsl_via_oracle(oracle, source_path, entry_fn, &wasm_opts)?;

    let layout = built_wasm.host_layout();
    let host = host_for_layout(layout, 4)?;
    let module = host.compile(&built_wasm.wasm_bytes)?;
    let has_init_world = module
        .exported_functions()
        .iter()
        .any(|f| f == "init_world");
    let resolved_fn = if let Some(en) = entry_fn {
        en.to_string()
    } else if !built_wgsl.entry_fn.is_empty() {
        built_wgsl.entry_fn.clone()
    } else {
        let exps = module.exported_functions();
        exps.iter()
            .find(|n| n.as_str() == "step_world")
            .or_else(|| exps.iter().find(|n| n.contains("step")))
            .or_else(|| exps.first())
            .cloned()
            .unwrap_or_else(|| "step".to_string())
    };

    let mut wasm_inst = module.instantiate_with_layout(layout)?;
    wasm_inst.state_mut().fill(0);
    wasm_inst.input_mut().fill(0);
    if has_init_world && resolved_fn == "step_world" {
        let _ = wasm_inst.call_zero_args("init_world", 50_000_000)?;
    }
    let init_state = wasm_inst.state().to_vec();
    let table_bytes = wasm_inst.table().to_vec();

    let mut seed_input = [0u8; INPUT_SIZE];
    fill_seed_input(&mut seed_input, 42, 0);
    let mut input_buf = vec![0u8; layout.input_bytes];
    let n_in = layout.input_bytes.min(seed_input.len());
    input_buf[..n_in].copy_from_slice(&seed_input[..n_in]);
    wasm_inst.input_mut().copy_from_slice(&input_buf);
    let _ = wasm_inst.call_zero_args(&resolved_fn, 50_000_000)?;
    let wasm_hash = wasm_inst.state_hash();

    let mut gpu_host = wrela_gpu::WrelaGpuHost::new(&built_wgsl.wgsl_source, layout, &table_bytes)
        .map_err(|e| CliError::Gpu(e.to_string()))?;
    gpu_host.write_state(&init_state);
    let gpu_step = gpu_host
        .step_ticks(&input_buf, 1)
        .map_err(|e| CliError::Gpu(e.to_string()))?;
    let parity_exact = wasm_hash == gpu_step.state_hash;

    // Parallel tier-l + 3D SDF burst benchmark on GPU vs single-threaded CPU
    let burst_cfg = wrela_gpu::ParallelBurstConfig {
        num_lanes: 32768,
        burst_steps: 192,
        seed: 42,
    };
    let cpu_t0 = Instant::now();
    let (_, cpu_burst_hash) = wrela_gpu::host::parallel_burst_cpu_reference(burst_cfg);
    let cpu_wall_us = cpu_t0.elapsed().as_micros().max(1) as u64;

    // Warm up pipeline once, then measure best of 3 GPU bursts to avoid transient
    // Metal/WebGPU queue contention from concurrent GPU workloads.
    let _ = wrela_gpu::WrelaGpuHost::run_parallel_burst(gpu_host.context(), burst_cfg)
        .map_err(|e| CliError::Gpu(e.to_string()))?;
    let mut gpu_burst = wrela_gpu::WrelaGpuHost::run_parallel_burst(gpu_host.context(), burst_cfg)
        .map_err(|e| CliError::Gpu(e.to_string()))?;
    let mut burst_parity_exact = cpu_burst_hash == gpu_burst.gpu_state_hash;
    for _ in 0..2 {
        let sample = wrela_gpu::WrelaGpuHost::run_parallel_burst(gpu_host.context(), burst_cfg)
            .map_err(|e| CliError::Gpu(e.to_string()))?;
        burst_parity_exact &= cpu_burst_hash == sample.gpu_state_hash;
        if sample.gpu_wall_us < gpu_burst.gpu_wall_us {
            gpu_burst = sample;
        }
    }
    let gpu_speedup_x = (cpu_wall_us as f64) / (gpu_burst.gpu_wall_us.max(1) as f64);

    Ok(GpuBenchReport {
        ok: parity_exact && burst_parity_exact,
        device: gpu_host.device_info().clone(),
        wgsl_audit: built_wgsl.audit_report,
        wasm_state_hash: format!("{wasm_hash:016x}"),
        wgsl_state_hash: format!("{:016x}", gpu_step.state_hash),
        parity_exact,
        burst_lanes: burst_cfg.num_lanes,
        burst_steps: burst_cfg.burst_steps,
        burst_parity_exact,
        burst_sparse_defect_workgroups: gpu_burst.sparse_defect_workgroups,
        cpu_burst_wall_us: cpu_wall_us,
        gpu_burst_wall_us: gpu_burst.gpu_wall_us,
        gpu_speedup_x,
    })
}

/// Discovered entry points from a compiled `.wasm` module's export table.
#[derive(Clone, Debug, Serialize)]
pub struct DiscoveredExports {
    pub test_fns: Vec<String>,
    pub eval_fns: Vec<String>,
    pub reversible_pairs: Vec<(String, String)>,
}

pub fn discover_exports(module: &WrelaModule) -> DiscoveredExports {
    let all = module.exported_functions();
    let all_set: BTreeSet<&str> = all.iter().map(|s| s.as_str()).collect();
    let mut test_fns = Vec::new();
    let mut eval_fns = Vec::new();
    let mut reversible_pairs = Vec::new();

    for name in &all {
        if name.starts_with("test_") && !name.ends_with("_inv") {
            test_fns.push(name.clone());
            let inv_name = format!("{name}_inv");
            if all_set.contains(inv_name.as_str()) {
                reversible_pairs.push((name.clone(), inv_name));
            }
        } else if name.starts_with("eval_") || name.starts_with("law_") {
            eval_fns.push(name.clone());
        }
    }
    // Declarative `.Wrela 2.0` worlds export `init_world` + `step_world` (plus optional `law_*`).
    if test_fns.is_empty() && all_set.contains("step_world") && all_set.contains("init_world") {
        test_fns.push("step_world".to_string());
    }

    DiscoveredExports {
        test_fns,
        eval_fns,
        reversible_pairs,
    }
}

/// Failure record produced by `wrela test`.
#[derive(Clone, Debug, Serialize)]
pub struct TestFailure {
    pub test_fn: String,
    pub seed: u64,
    pub tick: u32,
    pub kind: String,
    pub detail: String,
    pub report: Option<DstReport>,
}

/// Options for `wrela test` seed spray.
#[derive(Clone, Debug)]
pub struct TestSprayOptions {
    pub seeds: u64,
    pub seed_start: u64,
    pub ticks: u32,
    pub threads: usize,
    pub fuel_limit: u64,
    pub filter_fn: Option<String>,
}

impl Default for TestSprayOptions {
    fn default() -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            seeds: 1_000,
            seed_start: 0,
            ticks: 4,
            threads: cpus,
            fuel_limit: 5_000_000,
            filter_fn: None,
        }
    }
}

/// Summary report from `wrela test` multi-core seed spray.
#[derive(Clone, Debug, Serialize)]
pub struct TestSprayReport {
    pub ok: bool,
    pub compile_mode: String,
    pub wasm_bytes: usize,
    pub threads: usize,
    pub seeds: u64,
    pub ticks_per_seed: u32,
    pub discovered: DiscoveredExports,
    pub total_runs: u64,
    pub total_ticks_executed: u64,
    pub total_fuel: u64,
    pub eval_probes_executed: u64,
    pub eval_state_hash_mutations: u64,
    pub elapsed_ms: f64,
    pub seeds_per_sec: f64,
    pub failures: Vec<TestFailure>,
}

/// Execute multi-core application DST seed spray across all physical CPU cores
/// using `rayon` + pooled `wrela-host` instances.
pub fn run_test_spray(
    wasm_bytes: &[u8],
    compile_mode: &str,
    opts: &TestSprayOptions,
) -> Result<TestSprayReport, CliError> {
    run_test_spray_with_layout(
        wasm_bytes,
        compile_mode,
        MemoryLayout::default_micro(),
        opts,
    )
}

/// Execute multi-core application DST seed spray with an explicit `MemoryLayout`
/// (supporting both declarative `.Wrela 2.0` synthesized layouts and `default_micro`).
pub fn run_test_spray_with_layout(
    wasm_bytes: &[u8],
    compile_mode: &str,
    layout: MemoryLayout,
    opts: &TestSprayOptions,
) -> Result<TestSprayReport, CliError> {
    let threads = opts.threads.max(1);
    let host = host_for_layout(layout, (threads as u32).saturating_add(4))?;
    let module = host.compile(wasm_bytes)?;
    let discovered = discover_exports(&module);
    let active_tests: Vec<String> = match &opts.filter_fn {
        Some(f) => discovered
            .test_fns
            .iter()
            .filter(|n| *n == f)
            .cloned()
            .collect(),
        None => discovered.test_fns.clone(),
    };
    if active_tests.is_empty() {
        return Err(CliError::NoTestExports);
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| CliError::Io(e.to_string()))?;

    let t0 = Instant::now();
    let eval_fns = &discovered.eval_fns;
    let ticks = opts.ticks.max(1);
    let fuel_limit = opts.fuel_limit;
    let seed_start = opts.seed_start;
    let total_seeds = opts.seeds;

    // Partition seed range evenly across worker threads so each worker allocates
    // exactly ONE pooled `WrelaInstance` and reuses it across thousands of seeds.
    let chunk_size = total_seeds.div_ceil(threads as u64).max(1);
    let chunks: Vec<(u64, u64)> = (0..threads as u64)
        .filter_map(|wid| {
            let lo = seed_start.saturating_add(wid.saturating_mul(chunk_size));
            let end = seed_start.saturating_add(total_seeds);
            if lo >= end {
                None
            } else {
                Some((lo, lo.saturating_add(chunk_size).min(end)))
            }
        })
        .collect();

    struct WorkerAcc {
        runs: u64,
        ticks_exec: u64,
        fuel: u64,
        eval_probes: u64,
        eval_mutations: u64,
        failures: Vec<TestFailure>,
    }

    let has_init_world = module
        .exported_functions()
        .iter()
        .any(|f| f == "init_world");
    let worker_results: Result<Vec<WorkerAcc>, CliError> = pool.install(|| {
        chunks
            .into_par_iter()
            .map(|(lo, hi)| -> Result<WorkerAcc, CliError> {
                let mut inst = module.instantiate_with_layout(layout)?;
                let mut inp = [0u8; INPUT_SIZE];
                let mut acc = WorkerAcc {
                    runs: 0,
                    ticks_exec: 0,
                    fuel: 0,
                    eval_probes: 0,
                    eval_mutations: 0,
                    failures: Vec::new(),
                };

                for seed in lo..hi {
                    for test_fn in &active_tests {
                        acc.runs += 1;
                        inst.state_mut().fill(0);
                        inst.output_mut().fill(0);
                        inst.eval_seg_mut().fill(0);
                        inst.scratch_mut().fill(0);
                        let is_decl_world = test_fn == "step_world" && has_init_world;
                        if is_decl_world {
                            let _ = inst.call_zero_args("init_world", fuel_limit)?;
                        }

                        for tick in 0..ticks {
                            fill_seed_input(&mut inp, seed, tick);
                            let in_slice = inst.input_mut();
                            in_slice.fill(0);
                            let copy_len = in_slice.len().min(inp.len());
                            in_slice[..copy_len].copy_from_slice(&inp[..copy_len]);
                            inst.output_mut().fill(0);
                            inst.scratch_mut().fill(0);

                            match inst.call_zero_args(test_fn, fuel_limit) {
                                Ok(res) => {
                                    acc.ticks_exec += 1;
                                    acc.fuel = acc.fuel.saturating_add(res.fuel_used);
                                    let report = DstReport::decode_from_output(inst.output());
                                    let ret_failed = if is_decl_world {
                                        match res.return_val {
                                            Some(wrela_host::ReturnVal::I32(v)) => {
                                                v != tick.wrapping_add(1)
                                            }
                                            _ => true,
                                        }
                                    } else {
                                        let ret_nonzero = match res.return_val {
                                            Some(wrela_host::ReturnVal::I32(v)) => v != 0,
                                            Some(wrela_host::ReturnVal::I64(v)) => v != 0,
                                            _ => false,
                                        };
                                        report.fail_code != 0 || ret_nonzero
                                    };
                                    if ret_failed {
                                        if acc.failures.len() < 16 {
                                            acc.failures.push(TestFailure {
                                                test_fn: test_fn.clone(),
                                                seed,
                                                tick,
                                                kind: if !is_decl_world && report.fail_code != 0 {
                                                    "dst_report_fail".to_string()
                                                } else {
                                                    "nonzero_return".to_string()
                                                },
                                                detail: format!(
                                                    "fail_code={} ret={:?} actual={} expected={}",
                                                    report.fail_code,
                                                    res.return_val,
                                                    report.actual,
                                                    report.expected
                                                ),
                                                report: Some(report),
                                            });
                                        }
                                        break;
                                    }

                                    // Verify EVERY `@eval` / `law_*` probe leaves `state` & `state_hash()` 100% untouched.
                                    for ev_fn in eval_fns {
                                        let h_before = inst.state_hash();
                                        let snap_before = inst.state().to_vec();
                                        match inst.call_zero_args(ev_fn, fuel_limit) {
                                            Ok(ev_res) => {
                                                acc.eval_probes += 1;
                                                acc.fuel = acc.fuel.saturating_add(ev_res.fuel_used);
                                                let h_after = inst.state_hash();
                                                if h_before != h_after || inst.state() != snap_before.as_slice() {
                                                    acc.eval_mutations += 1;
                                                    if acc.failures.len() < 16 {
                                                        acc.failures.push(TestFailure {
                                                            test_fn: ev_fn.clone(),
                                                            seed,
                                                            tick,
                                                            kind: "eval_mutated_state".to_string(),
                                                            detail: format!(
                                                                "state_hash 0x{h_before:016x} -> 0x{h_after:016x}"
                                                            ),
                                                            report: None,
                                                        });
                                                    }
                                                } else if ev_fn.starts_with("law_") {
                                                    let law_ok = matches!(
                                                        ev_res.return_val,
                                                        Some(wrela_host::ReturnVal::I32(v)) if v != 0
                                                    );
                                                    if !law_ok && acc.failures.len() < 16 {
                                                        acc.failures.push(TestFailure {
                                                            test_fn: ev_fn.clone(),
                                                            seed,
                                                            tick,
                                                            kind: "law_violated".to_string(),
                                                            detail: format!(
                                                                "law returned {:?}",
                                                                ev_res.return_val
                                                            ),
                                                            report: None,
                                                        });
                                                    }
                                                }
                                            }
                                            Err(err) => {
                                                if acc.failures.len() < 16 {
                                                    acc.failures.push(TestFailure {
                                                        test_fn: ev_fn.clone(),
                                                        seed,
                                                        tick,
                                                        kind: "eval_trap".to_string(),
                                                        detail: err.to_string(),
                                                        report: None,
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }
                                Err(err) => {
                                    if acc.failures.len() < 16 {
                                        acc.failures.push(TestFailure {
                                            test_fn: test_fn.clone(),
                                            seed,
                                            tick,
                                            kind: "wasm_trap".to_string(),
                                            detail: err.to_string(),
                                            report: None,
                                        });
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
                Ok(acc)
            })
            .collect()
    });

    let elapsed = t0.elapsed();
    let elapsed_ms = elapsed.as_secs_f64() * 1_000.0;
    let mut total_runs = 0u64;
    let mut total_ticks_executed = 0u64;
    let mut total_fuel = 0u64;
    let mut eval_probes_executed = 0u64;
    let mut eval_state_hash_mutations = 0u64;
    let mut failures = Vec::new();
    for w in worker_results? {
        total_runs += w.runs;
        total_ticks_executed += w.ticks_exec;
        total_fuel += w.fuel;
        eval_probes_executed += w.eval_probes;
        eval_state_hash_mutations += w.eval_mutations;
        failures.extend(w.failures);
    }
    failures.sort_by(|a, b| {
        a.seed
            .cmp(&b.seed)
            .then_with(|| a.test_fn.cmp(&b.test_fn))
            .then_with(|| a.tick.cmp(&b.tick))
    });

    let seeds_per_sec = if elapsed.as_secs_f64() > 0.0 {
        total_seeds as f64 / elapsed.as_secs_f64()
    } else {
        0.0
    };

    Ok(TestSprayReport {
        ok: failures.is_empty() && eval_state_hash_mutations == 0,
        compile_mode: compile_mode.to_string(),
        wasm_bytes: wasm_bytes.len(),
        threads,
        seeds: total_seeds,
        ticks_per_seed: ticks,
        discovered,
        total_runs,
        total_ticks_executed,
        total_fuel,
        eval_probes_executed,
        eval_state_hash_mutations,
        elapsed_ms,
        seeds_per_sec,
        failures,
    })
}

/// Replay dump & rewind verification record for one `test_*` entry point.
#[derive(Clone, Debug, Serialize)]
pub struct ReplayTestResult {
    pub test_fn: String,
    pub seed: u64,
    pub dump_tick: u32,
    pub rewind_to: u32,
    pub state_hash_at_dump: String,
    pub fuel_at_dump: u64,
    pub report_at_dump: DstReport,
    pub state_head_hex: String,
    pub output_head_hex: String,
    pub eval_probes_checked: u64,
    pub eval_state_hash_mutations: u64,
    pub snapshot_rewind_verified: bool,
    pub reversible_inv_fn: Option<String>,
    pub reversible_rewind_verified: Option<bool>,
    pub reversible_rewound_hash: Option<String>,
    pub snapshot_hash_at_rewind: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct ReplayReport {
    pub ok: bool,
    pub compile_mode: String,
    pub seed: u64,
    pub dump_tick: u32,
    pub rewind_to: u32,
    pub results: Vec<ReplayTestResult>,
}

/// Deterministic `--replay <seed> --dump-tick <T> [--rewind-to <R>]` using
/// Wasmtime `StateSnapshot` and `@reversible` `*_inv` rewind verification.
pub fn run_test_replay(
    wasm_bytes: &[u8],
    compile_mode: &str,
    seed: u64,
    dump_tick: u32,
    rewind_to: u32,
    fuel_limit: u64,
    filter_fn: Option<&str>,
) -> Result<ReplayReport, CliError> {
    run_test_replay_with_layout(
        wasm_bytes,
        compile_mode,
        MemoryLayout::default_micro(),
        seed,
        dump_tick,
        rewind_to,
        fuel_limit,
        filter_fn,
    )
}

/// Deterministic `--replay` with explicit `MemoryLayout` (supporting both
/// declarative `.Wrela 2.0` worlds with `init_world`/`step_world`/`law_*`
/// and Phase 1–21 imperative `default_micro` modules).
#[allow(clippy::too_many_arguments)]
pub fn run_test_replay_with_layout(
    wasm_bytes: &[u8],
    compile_mode: &str,
    layout: MemoryLayout,
    seed: u64,
    dump_tick: u32,
    rewind_to: u32,
    fuel_limit: u64,
    filter_fn: Option<&str>,
) -> Result<ReplayReport, CliError> {
    if rewind_to > dump_tick {
        return Err(CliError::InvalidArg(format!(
            "--rewind-to ({rewind_to}) must be <= --dump-tick ({dump_tick})"
        )));
    }
    let host = host_for_layout(layout, 4)?;
    let module = host.compile(wasm_bytes)?;
    let discovered = discover_exports(&module);
    let has_init_world = module
        .exported_functions()
        .iter()
        .any(|f| f == "init_world");
    let active_tests: Vec<String> = match filter_fn {
        Some(f) => discovered
            .test_fns
            .iter()
            .filter(|n| n.as_str() == f)
            .cloned()
            .collect(),
        None => discovered.test_fns.clone(),
    };
    if active_tests.is_empty() {
        return Err(CliError::NoTestExports);
    }

    let mut inst = module.instantiate_with_layout(layout)?;
    let mut results = Vec::with_capacity(active_tests.len());
    let mut all_ok = true;

    for test_fn in &active_tests {
        inst.state_mut().fill(0);
        inst.output_mut().fill(0);
        inst.eval_seg_mut().fill(0);
        inst.scratch_mut().fill(0);
        let is_decl_world = test_fn == "step_world" && has_init_world;
        if is_decl_world {
            let _ = inst.call_zero_args("init_world", fuel_limit)?;
        }

        // Full `layout.state_bytes` snapshots so replay/rewind works on arbitrary-sized
        // worlds (both `< 1024 B` and multi-page `> 64 KiB`) and hashes match `inst.state_hash()`.
        let mut snapshots: Vec<Vec<u8>> = Vec::with_capacity((dump_tick + 2) as usize);
        snapshots.push(inst.state().to_vec()); // state before tick 0

        let mut inp = [0u8; INPUT_SIZE];
        let mut dump_fuel = 0u64;
        let mut dump_report = DstReport {
            fail_code: 0,
            tick: 0,
            actual: 0,
            expected: 0,
        };
        let mut dump_state_head = String::new();
        let mut dump_output_head = String::new();
        let mut eval_checked = 0u64;
        let mut eval_mutations = 0u64;

        for tick in 0..=dump_tick {
            fill_seed_input(&mut inp, seed, tick);
            let in_slice = inst.input_mut();
            in_slice.fill(0);
            let copy_len = in_slice.len().min(inp.len());
            in_slice[..copy_len].copy_from_slice(&inp[..copy_len]);
            inst.output_mut().fill(0);
            inst.scratch_mut().fill(0);

            let res = inst.call_zero_args(test_fn, fuel_limit)?;
            let rep = DstReport::decode_from_output(inst.output());
            let ret_failed = if is_decl_world {
                match res.return_val {
                    Some(wrela_host::ReturnVal::I32(v)) => v != tick.wrapping_add(1),
                    _ => true,
                }
            } else {
                let ret_nonzero = match res.return_val {
                    Some(wrela_host::ReturnVal::I32(v)) => v != 0,
                    Some(wrela_host::ReturnVal::I64(v)) => v != 0,
                    _ => false,
                };
                rep.fail_code != 0 || ret_nonzero
            };
            if ret_failed {
                all_ok = false;
            }
            for ev_fn in &discovered.eval_fns {
                let h0 = inst.state_hash();
                let s0 = inst.state().to_vec();
                let ev_res = inst.call_zero_args(ev_fn, fuel_limit)?;
                eval_checked += 1;
                if inst.state_hash() != h0 || inst.state() != s0.as_slice() {
                    eval_mutations += 1;
                    all_ok = false;
                } else if ev_fn.starts_with("law_") {
                    let law_ok = matches!(
                        ev_res.return_val,
                        Some(wrela_host::ReturnVal::I32(v)) if v != 0
                    );
                    if !law_ok {
                        all_ok = false;
                    }
                }
            }
            snapshots.push(inst.state().to_vec()); // state after `tick`
            if tick == dump_tick {
                dump_fuel = res.fuel_used;
                dump_report = rep;
                let st_n = inst.state().len().min(32);
                let out_n = inst.output().len().min(32);
                dump_state_head = hex_encode(&inst.state()[..st_n]);
                dump_output_head = hex_encode(&inst.output()[..out_n]);
            }
        }

        let post_dump_snap = snapshots.last().unwrap().clone();
        let target_snap = snapshots[rewind_to as usize].clone();
        let post_dump_hash = fnv1a_64(&post_dump_snap);
        let target_hash = fnv1a_64(&target_snap);

        // 1. `@reversible` inverse rewind verification (if `<test_fn>_inv` exists)
        let inv_fn = discovered
            .reversible_pairs
            .iter()
            .find(|(fwd, _)| fwd == test_fn)
            .map(|(_, inv)| inv.clone());
        let (rev_verified, rev_hash) = if let Some(ref inv) = inv_fn {
            for tick in (rewind_to..=dump_tick).rev() {
                fill_seed_input(&mut inp, seed, tick);
                let in_slice = inst.input_mut();
                in_slice.fill(0);
                let copy_len = in_slice.len().min(inp.len());
                in_slice[..copy_len].copy_from_slice(&inp[..copy_len]);
                inst.output_mut().fill(0);
                inst.scratch_mut().fill(0);
                let _ = inst.call_zero_args(inv, fuel_limit)?;
            }
            let rewound = inst.state().to_vec();
            let rewound_hash = fnv1a_64(&rewound);
            let ok = rewound == target_snap && rewound_hash == target_hash;
            if !ok {
                all_ok = false;
            }
            (Some(ok), Some(format!("0x{rewound_hash:016x}")))
        } else {
            (None, None)
        };

        // 2. Full-state restore + deterministic forward re-execution check
        inst.state_mut().copy_from_slice(&target_snap);
        for tick in rewind_to..=dump_tick {
            fill_seed_input(&mut inp, seed, tick);
            let in_slice = inst.input_mut();
            in_slice.fill(0);
            let copy_len = in_slice.len().min(inp.len());
            in_slice[..copy_len].copy_from_slice(&inp[..copy_len]);
            inst.output_mut().fill(0);
            inst.scratch_mut().fill(0);
            let _ = inst.call_zero_args(test_fn, fuel_limit)?;
        }
        let replayed_snap = inst.state().to_vec();
        let snap_ok = replayed_snap == post_dump_snap;
        if !snap_ok {
            all_ok = false;
        }

        results.push(ReplayTestResult {
            test_fn: test_fn.clone(),
            seed,
            dump_tick,
            rewind_to,
            state_hash_at_dump: format!("0x{post_dump_hash:016x}"),
            fuel_at_dump: dump_fuel,
            report_at_dump: dump_report,
            state_head_hex: dump_state_head,
            output_head_hex: dump_output_head,
            eval_probes_checked: eval_checked,
            eval_state_hash_mutations: eval_mutations,
            snapshot_rewind_verified: snap_ok,
            reversible_inv_fn: inv_fn,
            reversible_rewind_verified: rev_verified,
            reversible_rewound_hash: rev_hash,
            snapshot_hash_at_rewind: format!("0x{target_hash:016x}"),
        });
    }

    Ok(ReplayReport {
        ok: all_ok,
        compile_mode: compile_mode.to_string(),
        seed,
        dump_tick,
        rewind_to,
        results,
    })
}

/// Deterministic benchmark report for `wrela bench`.
#[derive(Clone, Debug, Serialize)]
pub struct BenchReport {
    pub ok: bool,
    pub compile_mode: String,
    pub wasm_bytes: usize,
    pub fn_name: String,
    pub iterations: u32,
    pub fuel_per_call: u64,
    pub total_fuel: u64,
    pub elapsed_ns: u64,
    pub ns_per_call: f64,
    pub calls_per_sec: f64,
    pub state_clone_iters: u32,
    pub state_clone_ns_per_op: f64,
    pub state_restore_ns_per_op: f64,
    pub final_state_hash: String,
}

pub fn run_bench(
    wasm_bytes: &[u8],
    compile_mode: &str,
    explicit_fn: Option<&str>,
    iters: u32,
    warmup: u32,
    clone_iters: u32,
    fuel_limit: u64,
) -> Result<BenchReport, CliError> {
    run_bench_with_layout(
        wasm_bytes,
        compile_mode,
        MemoryLayout::default_micro(),
        explicit_fn,
        iters,
        warmup,
        clone_iters,
        fuel_limit,
    )
}

pub fn run_bench_with_layout(
    wasm_bytes: &[u8],
    compile_mode: &str,
    layout: MemoryLayout,
    explicit_fn: Option<&str>,
    iters: u32,
    warmup: u32,
    clone_iters: u32,
    fuel_limit: u64,
) -> Result<BenchReport, CliError> {
    let host = host_for_layout(layout, 4)?;
    let module = host.compile(wasm_bytes)?;
    let has_init_world = module
        .exported_functions()
        .iter()
        .any(|f| f == "init_world");
    let zero_arg_exports = module.exported_zero_arg_functions();
    let fn_name = match explicit_fn {
        Some(f) => f.to_string(),
        None => {
            if zero_arg_exports.iter().any(|f| f == "step_world") {
                "step_world".to_string()
            } else {
                zero_arg_exports
                    .first()
                    .cloned()
                    .or_else(|| module.exported_functions().into_iter().next())
                    .ok_or(CliError::NoBenchmarkExport)?
            }
        }
    };

    let mut inst = module.instantiate_with_layout(layout)?;
    let mut inp = [0u8; INPUT_SIZE];
    fill_seed_input(&mut inp, 0x1234_5678, 0);
    let st_zero = vec![0u8; layout.state_bytes];
    let mut in_buf = vec![0u8; layout.input_bytes];
    let n_copy = layout.input_bytes.min(inp.len());
    in_buf[..n_copy].copy_from_slice(&inp[..n_copy]);
    inst.load_buffers(&st_zero, &in_buf)?;
    if has_init_world && fn_name == "step_world" {
        let _ = inst.call_zero_args("init_world", fuel_limit)?;
    }

    // Measure exact 1-call deterministic fuel
    let first = inst.call_zero_args(&fn_name, fuel_limit)?;
    let fuel_per_call = first.fuel_used;

    // Warmup
    if warmup > 0 {
        let _ = inst.bench_zero_args(&fn_name, fuel_limit, warmup)?;
    }

    // Reset state & time `iters` calls
    inst.load_buffers(&st_zero, &in_buf)?;
    if has_init_world && fn_name == "step_world" {
        let _ = inst.call_zero_args("init_world", fuel_limit)?;
    }
    let iters = iters.max(1);
    let (elapsed_ns, total_fuel) = inst.bench_zero_args(&fn_name, fuel_limit, iters)?;
    let final_hash = inst.state_hash();

    // Measure full `layout.state_bytes` snapshot/clone and restore latency
    let c_iters = clone_iters.max(1);
    let t_clone = Instant::now();
    let mut last_snap = vec![0u8; layout.state_bytes];
    for _ in 0..c_iters {
        last_snap.copy_from_slice(inst.state());
        std::hint::black_box(&last_snap);
    }
    let clone_ns = t_clone.elapsed().as_nanos() as f64 / f64::from(c_iters);

    let t_rest = Instant::now();
    for _ in 0..c_iters {
        inst.state_mut().copy_from_slice(&last_snap);
    }
    let restore_ns = t_rest.elapsed().as_nanos() as f64 / f64::from(c_iters);

    let ns_per_call = elapsed_ns as f64 / f64::from(iters);
    let calls_per_sec = if elapsed_ns > 0 {
        (f64::from(iters) * 1_000_000_000.0) / elapsed_ns as f64
    } else {
        0.0
    };

    Ok(BenchReport {
        ok: true,
        compile_mode: compile_mode.to_string(),
        wasm_bytes: wasm_bytes.len(),
        fn_name,
        iterations: iters,
        fuel_per_call,
        total_fuel,
        elapsed_ns,
        ns_per_call,
        calls_per_sec,
        state_clone_iters: c_iters,
        state_clone_ns_per_op: clone_ns,
        state_restore_ns_per_op: restore_ns,
        final_state_hash: format!("0x{final_hash:016x}"),
    })
}

/// Encode a `u32` as unsigned LEB128 for minimal Wasm binary synthesis.
fn push_uleb128(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

/// Build a minimal valid WebAssembly binary exporting `(memory (export "memory") pages pages)`
/// for benchmarking `wrela-host` state-buffer cloning and restore latency on 256 KB–2 MB
/// linear memories.
pub fn build_minimal_sized_wasm(pages: u32) -> Vec<u8> {
    let mut wasm = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    // Section 5: Memory (1 memory with min = max = pages)
    let mut mem_sec = vec![0x01, 0x01];
    push_uleb128(&mut mem_sec, pages);
    push_uleb128(&mut mem_sec, pages);
    wasm.push(0x05);
    push_uleb128(&mut wasm, mem_sec.len() as u32);
    wasm.extend_from_slice(&mem_sec);
    // Section 7: Export "memory" -> memory 0
    let exp_sec = [
        0x01, 0x06, b'm', b'e', b'm', b'o', b'r', b'y', 0x02, 0x00,
    ];
    wasm.push(0x07);
    push_uleb128(&mut wasm, exp_sec.len() as u32);
    wasm.extend_from_slice(&exp_sec);
    wasm
}

/// Single data point in a multi-core scaling sweep (`threads = 1, 2, 4, ...`).
#[derive(Clone, Debug, Serialize)]
pub struct ScalingPoint {
    pub threads: usize,
    pub total_calls: u64,
    pub total_fuel: u64,
    pub elapsed_ms: f64,
    pub aggregate_calls_per_sec: f64,
    pub scaling_vs_1t: f64,
}

/// Single data point in a 256 KB–2 MB cartridge `state` buffer clone/restore sweep.
#[derive(Clone, Debug, Serialize)]
pub struct StateClonePoint {
    pub state_bytes: usize,
    pub wasm_pages: u32,
    pub iterations: u32,
    pub clone_us_per_op: f64,
    pub restore_us_per_op: f64,
    pub clone_gb_per_sec: f64,
    pub restore_gb_per_sec: f64,
    pub roundtrip_hash_verified: bool,
}

/// Combined Phase 7 host readiness benchmark: single-thread baseline, multi-core
/// scaling sweep, and 256 KB to 2 MB `state` buffer cloning latency sweep.
#[derive(Clone, Debug, Serialize)]
pub struct ScalingBenchReport {
    pub ok: bool,
    pub compile_mode: String,
    pub wasm_bytes: usize,
    pub fn_name: String,
    pub host_threads_available: usize,
    pub fuel_per_call: u64,
    pub best_scaling_vs_1t: f64,
    pub multi_core_scaling: Vec<ScalingPoint>,
    pub state_clone_sweep: Vec<StateClonePoint>,
}

/// Benchmark `wrela-host` `state` buffer clone & restore latency across cartridge
/// memory sizes from 256 KiB up to 2 MiB (4, 8, 16, 32 Wasm pages).
pub fn run_state_clone_sweep(clone_iters: u32) -> Result<Vec<StateClonePoint>, CliError> {
    let sizes_kb: &[(usize, u32)] = &[
        (256 * 1024, 4),
        (512 * 1024, 8),
        (1024 * 1024, 16),
        (2 * 1024 * 1024, 32),
    ];
    let max_bytes = 2 * 1024 * 1024;
    let host = WrelaHost::new(HostConfig {
        max_instances: 2,
        max_memory_bytes: max_bytes,
        ..HostConfig::default()
    })?;
    let mut points = Vec::with_capacity(sizes_kb.len());
    for &(size_bytes, pages) in sizes_kb {
        let wasm = build_minimal_sized_wasm(pages);
        let module = host.compile(&wasm)?;
        let mut inst = module.instantiate()?;
        if inst.memory_bytes() != size_bytes {
            return Err(CliError::Io(format!(
                "sized wasm memory mismatch: expected {size_bytes} bytes, got {}",
                inst.memory_bytes()
            )));
        }
        // Populate the cartridge state region with deterministic non-zero bytes
        let mut pattern = vec![0u8; size_bytes];
        for (i, b) in pattern.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 7)) & 0xff) as u8;
        }
        inst.restore_state_region(&pattern)?;
        let expected_hash = wrela_host::fnv1a_64(&pattern);

        let mut scratch_buf = vec![0u8; size_bytes];
        let iters = clone_iters.max(1);
        // Warmup
        inst.clone_state_region_into(&mut scratch_buf)?;
        inst.restore_state_region(&scratch_buf)?;

        let t_clone = Instant::now();
        for _ in 0..iters {
            inst.clone_state_region_into(&mut scratch_buf)?;
            std::hint::black_box(scratch_buf[0]);
        }
        let clone_ns = t_clone.elapsed().as_nanos() as f64 / f64::from(iters);

        let t_restore = Instant::now();
        for _ in 0..iters {
            inst.restore_state_region(&scratch_buf)?;
            std::hint::black_box(inst.state()[0]);
        }
        let restore_ns = t_restore.elapsed().as_nanos() as f64 / f64::from(iters);

        // Verify byte-exact round-trip AND non-vacuous corruption sensitivity
        let mut verify_buf = inst.clone_state_region(size_bytes)?;
        let intact_ok = wrela_host::fnv1a_64(&verify_buf) == expected_hash;
        verify_buf[size_bytes / 2] ^= 0x01;
        let corruption_detected = wrela_host::fnv1a_64(&verify_buf) != expected_hash;
        let verified = intact_ok && corruption_detected;

        let clone_gb_s = if clone_ns > 0.0 {
            (size_bytes as f64) / clone_ns
        } else {
            0.0
        };
        let restore_gb_s = if restore_ns > 0.0 {
            (size_bytes as f64) / restore_ns
        } else {
            0.0
        };
        points.push(StateClonePoint {
            state_bytes: size_bytes,
            wasm_pages: pages,
            iterations: iters,
            clone_us_per_op: clone_ns / 1_000.0,
            restore_us_per_op: restore_ns / 1_000.0,
            clone_gb_per_sec: clone_gb_s,
            restore_gb_per_sec: restore_gb_s,
            roundtrip_hash_verified: verified,
        });
    }
    Ok(points)
}

/// Benchmark multi-core throughput scaling (`1, 2, 4, max_threads`) of a compiled
/// `.Wrela` kernel on `wrela-host` plus the 256 KB–2 MB `state` clone sweep.
pub fn run_scaling_bench(
    wasm_bytes: &[u8],
    compile_mode: &str,
    explicit_fn: Option<&str>,
    calls_per_thread: u32,
    clone_iters: u32,
    fuel_limit: u64,
) -> Result<ScalingBenchReport, CliError> {
    run_scaling_bench_with_layout(
        wasm_bytes,
        compile_mode,
        MemoryLayout::default_micro(),
        explicit_fn,
        calls_per_thread,
        clone_iters,
        fuel_limit,
    )
}

pub fn run_scaling_bench_with_layout(
    wasm_bytes: &[u8],
    compile_mode: &str,
    layout: MemoryLayout,
    explicit_fn: Option<&str>,
    calls_per_thread: u32,
    clone_iters: u32,
    fuel_limit: u64,
) -> Result<ScalingBenchReport, CliError> {
    let probe_host = host_for_layout(layout, 4)?;
    let probe_mod = probe_host.compile(wasm_bytes)?;
    let has_init_world = probe_mod
        .exported_functions()
        .iter()
        .any(|f| f == "init_world");
    let zero_arg_exports = probe_mod.exported_zero_arg_functions();
    let fn_name = match explicit_fn {
        Some(f) => f.to_string(),
        None => {
            if zero_arg_exports.iter().any(|f| f == "step_world") {
                "step_world".to_string()
            } else {
                zero_arg_exports
                    .first()
                    .cloned()
                    .or_else(|| probe_mod.exported_functions().into_iter().next())
                    .ok_or(CliError::NoBenchmarkExport)?
            }
        }
    };
    let mut probe_inst = probe_mod.instantiate_with_layout(layout)?;
    let st_zero = vec![0u8; layout.state_bytes];
    let mut inp = [0u8; INPUT_SIZE];
    fill_seed_input(&mut inp, 0x1234_5678, 0);
    let mut in_buf = vec![0u8; layout.input_bytes];
    let n_copy = layout.input_bytes.min(inp.len());
    in_buf[..n_copy].copy_from_slice(&inp[..n_copy]);
    probe_inst.load_buffers(&st_zero, &in_buf)?;
    if has_init_world && fn_name == "step_world" {
        let _ = probe_inst.call_zero_args("init_world", fuel_limit)?;
    }
    let fuel_per_call = probe_inst.call_zero_args(&fn_name, fuel_limit)?.fuel_used;

    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let mut thread_counts = vec![1usize];
    for &t in &[2usize, 4, 8] {
        if t < max_threads {
            thread_counts.push(t);
        }
    }
    if max_threads > 1 && !thread_counts.contains(&max_threads) {
        thread_counts.push(max_threads);
    }

    let calls = calls_per_thread.max(1);
    let mut scaling = Vec::with_capacity(thread_counts.len());
    let mut baseline_cps = 0.0f64;

    for &threads in &thread_counts {
        // Pre-compile one module per worker thread via a single shared Engine so
        // the timed window measures pure parallel Wasm execution across cores.
        let host = host_for_layout(layout, (threads as u32).max(4))?;
        let module = host.compile(wasm_bytes)?;
        let mut instances: Vec<wrela_host::WrelaInstance> = Vec::with_capacity(threads);
        for tid in 0..threads {
            let mut inst = module.instantiate_with_layout(layout)?;
            let mut t_inp = [0u8; INPUT_SIZE];
            fill_seed_input(&mut t_inp, 0x1234_5678 + tid as u64, 0);
            let mut t_in_buf = vec![0u8; layout.input_bytes];
            t_in_buf[..n_copy].copy_from_slice(&t_inp[..n_copy]);
            inst.load_buffers(&st_zero, &t_in_buf)?;
            if has_init_world && fn_name == "step_world" {
                let _ = inst.call_zero_args("init_world", fuel_limit)?;
            }
            let _ = inst.bench_zero_args(&fn_name, fuel_limit, 16)?;
            inst.load_buffers(&st_zero, &t_in_buf)?;
            if has_init_world && fn_name == "step_world" {
                let _ = inst.call_zero_args("init_world", fuel_limit)?;
            }
            instances.push(inst);
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| CliError::Io(format!("rayon pool: {e}")))?;

        // Pool creation can return while workers are still starting. Ensure
        // every worker is awake before timing the same batch on each core.
        pool.broadcast(|_| ());
        let t0 = Instant::now();
        let fuels: Result<Vec<u64>, wrela_host::HostError> = pool.install(|| {
            instances
                .par_iter_mut()
                .map(|inst| {
                    let (_, f) = inst.bench_zero_args(&fn_name, fuel_limit, calls)?;
                    Ok(f)
                })
                .collect()
        });
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        let total_fuel: u64 = fuels?.into_iter().sum();
        let total_calls = u64::from(calls) * (threads as u64);
        let cps = if elapsed_ns > 0 {
            (total_calls as f64 * 1_000_000_000.0) / elapsed_ns as f64
        } else {
            0.0
        };
        if threads == 1 {
            baseline_cps = cps;
        }
        let scaling_factor = if baseline_cps > 0.0 {
            cps / baseline_cps
        } else {
            1.0
        };
        scaling.push(ScalingPoint {
            threads,
            total_calls,
            total_fuel,
            elapsed_ms: elapsed_ns as f64 / 1_000_000.0,
            aggregate_calls_per_sec: cps,
            scaling_vs_1t: scaling_factor,
        });
    }

    let state_clone_sweep = run_state_clone_sweep(clone_iters.min(2_000).max(64))?;
    let best_scaling_vs_1t = scaling
        .iter()
        .map(|p| p.scaling_vs_1t)
        .fold(1.0f64, f64::max);
    let scaling_ok = max_threads <= 1 || best_scaling_vs_1t > 1.0;
    let ok = state_clone_sweep.iter().all(|p| p.roundtrip_hash_verified) && scaling_ok;

    Ok(ScalingBenchReport {
        ok,
        compile_mode: compile_mode.to_string(),
        wasm_bytes: wasm_bytes.len(),
        fn_name,
        host_threads_available: max_threads,
        fuel_per_call,
        best_scaling_vs_1t,
        multi_core_scaling: scaling,
        state_clone_sweep,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dst_report_decode_matches_little_endian_abi() {
        let mut out = [0u8; 32];
        out[0..4].copy_from_slice(&42i32.to_le_bytes());
        out[4..8].copy_from_slice(&7i32.to_le_bytes());
        out[8..12].copy_from_slice(&(-5i32).to_le_bytes());
        out[12..16].copy_from_slice(&100i32.to_le_bytes());
        let rep = DstReport::decode_from_output(&out);
        assert_eq!(
            rep,
            DstReport {
                fail_code: 42,
                tick: 7,
                actual: -5,
                expected: 100,
            }
        );
    }

    #[test]
    fn fill_seed_input_is_deterministic_and_distinct() {
        let mut a = [0u8; INPUT_SIZE];
        let mut b = [0u8; INPUT_SIZE];
        let mut c = [0u8; INPUT_SIZE];
        fill_seed_input(&mut a, 12345, 3);
        fill_seed_input(&mut b, 12345, 3);
        fill_seed_input(&mut c, 12345, 4);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(u64::from_le_bytes(a[0..8].try_into().unwrap()), 12345);
        assert_eq!(u32::from_le_bytes(a[8..12].try_into().unwrap()), 3);
    }
}
