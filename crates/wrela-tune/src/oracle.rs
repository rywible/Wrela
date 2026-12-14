//! Persistent syntax-blind bridge to Lean's `wrela-oracle` executable.
//!
//! All `.Wrela` lexing, parsing, desugaring, comptime elaboration, RVSDG
//! lowering, rewrite trace replay, and `.wasm` emission stay inside Lean.

use crate::rvsdg::{DeclLayoutJson, RuleCatalog, RvsdgProgJson};
use serde::Deserialize;
use std::fmt;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

#[derive(Debug)]
pub enum OracleError {
    NotFound(String),
    Io(String),
    Json(String),
    CommandFailed(String),
    CompileRejected { stage: String, strict_prod: bool },
}

impl fmt::Display for OracleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(p) => write!(f, "wrela-oracle binary not found: {p}"),
            Self::Io(e) => write!(f, "oracle I/O error: {e}"),
            Self::Json(e) => write!(f, "oracle JSON parse error: {e}"),
            Self::CommandFailed(e) => write!(f, "oracle command failed: {e}"),
            Self::CompileRejected { stage, strict_prod } => write!(
                f,
                "oracle rejected compile at stage {stage:?} (strictProd={strict_prod})"
            ),
        }
    }
}

impl std::error::Error for OracleError {}

/// Outcome of a certified Lean `compile` request.
#[derive(Clone, Debug)]
pub struct CertifiedWasm {
    pub mode: String,
    pub wasm_bytes: Vec<u8>,
    pub layout: Option<wrela_host::MemoryLayout>,
}

/// Handle to the Lean `wrela-oracle` executable.
#[derive(Clone, Debug)]
pub struct OracleClient {
    bin_path: PathBuf,
}

impl OracleClient {
    /// Locate `wrela-oracle` from an explicit path, `WRELA_ORACLE` env var,
    /// or standard workspace paths (`spec/.lake/build/bin/wrela-oracle`).
    pub fn discover(explicit: Option<&Path>) -> Result<Self, OracleError> {
        if let Some(p) = explicit {
            if p.is_file() {
                return Ok(Self {
                    bin_path: p.to_path_buf(),
                });
            }
            return Err(OracleError::NotFound(p.display().to_string()));
        }
        if let Ok(env_p) = std::env::var("WRELA_ORACLE") {
            let p = PathBuf::from(&env_p);
            if p.is_file() {
                return Ok(Self { bin_path: p });
            }
        }
        let candidates = [
            PathBuf::from("spec/.lake/build/bin/wrela-oracle"),
            PathBuf::from("../spec/.lake/build/bin/wrela-oracle"),
            PathBuf::from("../../spec/.lake/build/bin/wrela-oracle"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle"),
        ];
        for c in candidates {
            if c.is_file() {
                return Ok(Self { bin_path: c });
            }
        }
        Err(OracleError::NotFound(
            "set --oracle or WRELA_ORACLE, or run `cd spec && lake build`".to_string(),
        ))
    }

    pub fn bin_path(&self) -> &Path {
        &self.bin_path
    }

    /// Export all 54 Tier 1 + 17 Tier 2 certified rule signatures from Lean.
    pub fn export_rules(&self) -> Result<RuleCatalog, OracleError> {
        let out = Command::new(&self.bin_path)
            .arg("export-rules")
            .output()
            .map_err(|e| OracleError::Io(e.to_string()))?;
        if !out.status.success() {
            return Err(OracleError::CommandFailed(
                String::from_utf8_lossy(&out.stderr).to_string(),
            ));
        }
        serde_json::from_slice(&out.stdout).map_err(|e| OracleError::Json(e.to_string()))
    }

    /// Lower a declarative `.Wrela 2.0` source file inside Lean and export its
    /// lossless RVSDG JSON plus `declMeta`. Rejects raw imperative `CoreAST`
    /// unless [`Self::export_rvsdg_with_mode`] is called with `internal_core_ir = true`.
    pub fn export_rvsdg(&self, source_path: &Path) -> Result<RvsdgProgJson, OracleError> {
        self.export_rvsdg_with_mode(source_path, false)
    }

    /// Lower a `.Wrela` source file inside Lean and export its lossless RVSDG JSON.
    pub fn export_rvsdg_with_mode(
        &self,
        source_path: &Path,
        internal_core_ir: bool,
    ) -> Result<RvsdgProgJson, OracleError> {
        let mut cmd = Command::new(&self.bin_path);
        cmd.arg("export-rvsdg").arg("--source").arg(source_path);
        if internal_core_ir {
            cmd.arg("--internal-core-ir");
        }
        let out = cmd.output().map_err(|e| OracleError::Io(e.to_string()))?;
        if !out.status.success() {
            let msg = format!(
                "stdout={} stderr={}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            return Err(OracleError::CommandFailed(msg));
        }
        serde_json::from_slice(&out.stdout).map_err(|e| OracleError::Json(e.to_string()))
    }

    /// Start a persistent `wrela-oracle worker` session for fast candidate certification.
    pub fn spawn_worker(&self) -> Result<OracleWorker, OracleError> {
        let mut child = Command::new(&self.bin_path)
            .arg("worker")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| OracleError::Io(e.to_string()))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| OracleError::Io("failed to capture worker stdin".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| OracleError::Io("failed to capture worker stdout".to_string()))?;
        Ok(OracleWorker {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }
}

/// Persistent stdin/stdout session to `wrela-oracle worker`.
pub struct OracleWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

#[derive(Deserialize)]
struct WorkerCompileResp {
    ok: bool,
    mode: Option<String>,
    #[serde(rename = "wasmHex")]
    wasm_hex: Option<String>,
    layout: Option<DeclLayoutJson>,
    stage: Option<String>,
    #[serde(rename = "strictProd")]
    strict_prod: Option<bool>,
}

impl OracleWorker {
    /// Compile declarative `.Wrela 2.0` source bytes with `compileDev` (baseline).
    pub fn compile_dev(&mut self, source_bytes: &[u8]) -> Result<CertifiedWasm, OracleError> {
        self.compile_dev_with_mode(source_bytes, false)
    }

    /// Compile source bytes with `compileDev` (baseline), optionally opting into
    /// `--internal-core-ir` for Phase 1–21 imperative regression tests.
    pub fn compile_dev_with_mode(
        &mut self,
        source_bytes: &[u8],
        internal_core_ir: bool,
    ) -> Result<CertifiedWasm, OracleError> {
        self.compile_prod_with_mode(source_bytes, None, false, &[], internal_core_ir)
    }

    /// Certify an optional rewrite trace on declarative `.Wrela 2.0` source via
    /// Lean `DeclPipeline.lean` and emit `.wasm`.
    pub fn compile_prod(
        &mut self,
        source_bytes: &[u8],
        trace: Option<&str>,
        strict_prod: bool,
        hot_kernels: &[String],
    ) -> Result<CertifiedWasm, OracleError> {
        self.compile_prod_with_mode(source_bytes, trace, strict_prod, hot_kernels, false)
    }

    /// Certify an optional rewrite trace via Lean (`DeclPipeline.lean` by default,
    /// or `CompileProd.lean` when `internal_core_ir = true`) and emit `.wasm`.
    pub fn compile_prod_with_mode(
        &mut self,
        source_bytes: &[u8],
        trace: Option<&str>,
        strict_prod: bool,
        hot_kernels: &[String],
        internal_core_ir: bool,
    ) -> Result<CertifiedWasm, OracleError> {
        let src_hex = hex_encode(source_bytes);
        let mode_tok = if strict_prod { "strict" } else { "dev" };
        let trace_tok = match trace {
            Some(t) if !t.trim().is_empty() => t.trim(),
            _ => "-",
        };
        let hk_tok = if hot_kernels.is_empty() {
            "-".to_string()
        } else {
            hot_kernels.join(",")
        };
        let surface_tok = if internal_core_ir { "core" } else { "decl" };
        writeln!(
            self.stdin,
            "compile {src_hex} {mode_tok} {trace_tok} {hk_tok} {surface_tok}"
        )
        .map_err(|e| OracleError::Io(e.to_string()))?;
        self.stdin
            .flush()
            .map_err(|e| OracleError::Io(e.to_string()))?;

        let mut line = String::new();
        let n = self
            .stdout
            .read_line(&mut line)
            .map_err(|e| OracleError::Io(e.to_string()))?;
        if n == 0 {
            return Err(OracleError::Io("worker closed stdout unexpectedly".to_string()));
        }
        let resp: WorkerCompileResp =
            serde_json::from_str(&line).map_err(|e| OracleError::Json(format!("{e}: {line}")))?;
        if !resp.ok {
            return Err(OracleError::CompileRejected {
                stage: resp.stage.unwrap_or_else(|| "unknown".to_string()),
                strict_prod: resp.strict_prod.unwrap_or(strict_prod),
            });
        }
        let wasm_hex = resp
            .wasm_hex
            .ok_or_else(|| OracleError::Json("missing wasmHex in worker reply".to_string()))?;
        let wasm_bytes = hex_decode(&wasm_hex).map_err(OracleError::Json)?;
        Ok(CertifiedWasm {
            mode: resp.mode.unwrap_or_else(|| "unknown".to_string()),
            wasm_bytes,
            layout: resp.layout.map(|l| l.to_host_layout()),
        })
    }
}

impl Drop for OracleWorker {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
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

pub fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    let bytes = s.trim().as_bytes();
    if bytes.len() % 2 != 0 {
        return Err(format!("odd hex length {}", bytes.len()));
    }
    let nibble = |b: u8| -> Result<u8, String> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(10 + (b - b'a')),
            b'A'..=b'F' => Ok(10 + (b - b'A')),
            _ => Err(format!("invalid hex byte {b}")),
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        out.push((nibble(pair[0])? << 4) | nibble(pair[1])?);
    }
    Ok(out)
}
