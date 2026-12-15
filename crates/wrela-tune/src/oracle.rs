//! Persistent syntax-blind bridge to Lean's `wrela-oracle` executable.
//!
//! All `.Wrela` lexing, parsing, desugaring, comptime elaboration, RVSDG
//! lowering, rewrite trace replay, and `.wasm` emission stay inside Lean.

use crate::rvsdg::{DeclLayoutJson, RuleCatalog, RvsdgProgJson};
use serde::Deserialize;
use std::fmt;
use std::io::{BufReader, Read, Write};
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
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../spec/.lake/build/bin/wrela-oracle"),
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

    /// Use the generated catalog, including Lean's exact side conditions.
    pub fn export_rules(&self) -> Result<RuleCatalog, OracleError> {
        serde_json::from_str(crate::generated_rules::RULE_CATALOG_JSON)
            .map_err(|e| OracleError::Json(e.to_string()))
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

    /// Start a persistent `wrela-oracle framed-worker` session for fast candidate certification.
    pub fn spawn_worker(&self) -> Result<OracleWorker, OracleError> {
        let mut child = Command::new(&self.bin_path)
            .arg("framed-worker")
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

/// Persistent stdin/stdout session to `wrela-oracle framed-worker`.
pub struct OracleWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

#[derive(Deserialize)]
struct WorkerCompileResp {
    ok: bool,
    mode: Option<String>,
    layout: Option<DeclLayoutJson>,
    stage: Option<String>,
    #[serde(rename = "strictProd")]
    strict_prod: Option<bool>,
}

const FRAME_LIMIT: usize = 16 * 1024 * 1024;

fn put_bytes(out: &mut Vec<u8>, field: &[u8]) {
    let mut n = field.len();
    while n >= 128 {
        out.push(n as u8 | 128);
        n >>= 7;
    }
    out.push(n as u8);
    out.extend_from_slice(field);
}

fn take_bytes<'a>(input: &mut &'a [u8]) -> Result<&'a [u8], OracleError> {
    let mut n = 0;
    for shift in [0, 7, 14, 21] {
        let Some((&b, rest)) = input.split_first() else {
            break;
        };
        *input = rest;
        n |= ((b & 127) as usize) << shift;
        if b < 128 {
            if (shift > 0 && b == 0) || n > input.len() {
                break;
            }
            let (field, rest) = input.split_at(n);
            *input = rest;
            return Ok(field);
        }
    }
    Err(OracleError::Io("invalid oracle field length".into()))
}

#[derive(Debug)]
pub struct OracleReply {
    pub accepted: bool,
    pub metadata: serde_json::Value,
    pub artifact: Vec<u8>,
    pub wgsl_source: String,
}

#[derive(Clone, Copy, Debug)]
#[repr(u8)]
pub enum Operation {
    Check = 1,
    Inspect,
    Compile,
    Prove,
    LowerAdjoint,
    VerifyCert,
    EvaluateDecl,
    CompileEndToEnd,
    EvaluateAudit,
    RunV2,
    Link,
    CrossCheckV2,
    Scanout,
    CheckParV2,
}

impl OracleWorker {
    pub fn process_id(&self) -> u32 {
        self.child.id()
    }

    /// Resolve only the imports identified by Lean. A dependency must be
    /// relative to the entry's directory or a sibling of its std directory.
    pub fn link_file(&mut self, path: &Path, src: &[u8]) -> Result<OracleReply, OracleError> {
        self.link_file_tracked(path, src, |_, _| {})
    }

    /// Report exact import bytes and absent local overrides to incremental callers.
    /// The Lean linker still determines the transitive dependency set.
    pub fn link_file_tracked(
        &mut self,
        path: &Path,
        src: &[u8],
        mut observe: impl FnMut(&Path, Option<&[u8]>),
    ) -> Result<OracleReply, OracleError> {
        let err = |e: std::io::Error| OracleError::Io(e.to_string());
        let base = path.canonicalize().map_err(err)?;
        let base = base
            .parent()
            .ok_or_else(|| OracleError::Io("missing source directory".into()))?;
        let mut modules = std::collections::BTreeMap::new();
        loop {
            let options =
                serde_json::to_string(&modules).map_err(|e| OracleError::Json(e.to_string()))?;
            let reply = self.request(Operation::Link, src, &options)?;
            let Some(names) = reply.metadata["missing"].as_array() else {
                return Ok(reply);
            };
            let before = modules.len();
            for name in names {
                let key = name
                    .as_str()
                    .ok_or_else(|| OracleError::Json("missing import name".into()))?;
                let rel = Path::new(key);
                if !rel
                    .components()
                    .all(|c| matches!(c, std::path::Component::Normal(_)))
                    || rel.extension().is_none_or(|ext| ext != "Wrela")
                {
                    return Err(OracleError::Io(format!("invalid module path {key}")));
                }
                let (dir, file) = if rel.starts_with("std") && !base.join(rel).is_file() {
                    observe(&base.join(rel), None);
                    (
                        base.parent().unwrap_or(base).join("std"),
                        rel.strip_prefix("std").unwrap(),
                    )
                } else {
                    (base.to_owned(), rel)
                };
                let requested = dir.join(file);
                let candidate = requested
                    .canonicalize()
                    .map_err(|e| OracleError::Io(format!("module {key}: {e}")))?;
                if !candidate.starts_with(&dir) {
                    return Err(OracleError::Io(format!(
                        "module outside source directory: {key}"
                    )));
                }
                let source = std::fs::read_to_string(candidate).map_err(err)?;
                observe(&requested, Some(source.as_bytes()));
                modules.insert(key.to_owned(), source);
            }
            if modules.len() == before {
                return Err(OracleError::Json("unresolved module graph".into()));
            }
        }
    }

    pub fn request(
        &mut self,
        op: Operation,
        src: &[u8],
        options: &str,
    ) -> Result<OracleReply, OracleError> {
        self.request_bytes(op, src, options.as_bytes())
    }

    pub fn request_bytes(
        &mut self,
        op: Operation,
        src: &[u8],
        options: &[u8],
    ) -> Result<OracleReply, OracleError> {
        if src.len().saturating_add(options.len()) > FRAME_LIMIT {
            return Err(OracleError::Io("oracle request exceeds 16 MiB".into()));
        }
        let mut body = vec![op as u8];
        put_bytes(&mut body, src);
        put_bytes(&mut body, options);
        if body.len() > FRAME_LIMIT {
            return Err(OracleError::Io("oracle request exceeds 16 MiB".into()));
        }
        let io = |e: std::io::Error| OracleError::Io(e.to_string());
        self.stdin
            .write_all(&(body.len() as u32).to_le_bytes())
            .map_err(io)?;
        self.stdin.write_all(&body).map_err(io)?;
        self.stdin.flush().map_err(io)?;
        let mut prefix = [0; 4];
        self.stdout.read_exact(&mut prefix).map_err(io)?;
        let len = u32::from_le_bytes(prefix) as usize;
        if !(3..=FRAME_LIMIT).contains(&len) {
            return Err(OracleError::Io("invalid oracle response size".into()));
        }
        body.resize(len, 0);
        self.stdout.read_exact(&mut body).map_err(io)?;
        let mut input = &body[1..];
        let metadata = serde_json::from_slice(take_bytes(&mut input)?)
            .map_err(|e| OracleError::Json(e.to_string()))?;
        let raw = take_bytes(&mut input)?;
        let (artifact, wgsl_source) = if matches!(
            op,
            Operation::Compile | Operation::LowerAdjoint | Operation::CompileEndToEnd
        ) && body[0] == 0
        {
            let Some((prefix, bytes)) = raw.split_first_chunk::<4>() else {
                return Err(OracleError::Io("missing wasm length".into()));
            };
            let Some((wasm, shader)) = bytes.split_at_checked(u32::from_le_bytes(*prefix) as usize)
            else {
                return Err(OracleError::Io("invalid wasm length".into()));
            };
            (
                wasm.to_vec(),
                String::from_utf8(shader.to_vec()).map_err(|e| OracleError::Io(e.to_string()))?,
            )
        } else {
            (raw.to_vec(), String::new())
        };
        if !input.is_empty() || body[0] > 1 {
            return Err(OracleError::Io("invalid oracle response".into()));
        }
        Ok(OracleReply {
            accepted: body[0] == 0,
            metadata,
            artifact,
            wgsl_source,
        })
    }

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
        let mode = if strict_prod { "strict" } else { "dev" };
        let surface = if internal_core_ir { "core" } else { "decl" };
        let options = format!(
            "{mode}\n{surface}\n{}\n{}\n\nwasm\n",
            trace.unwrap_or("").trim(),
            hot_kernels.join(",")
        );
        let reply = self.request(Operation::Compile, source_bytes, &options)?;
        let resp: WorkerCompileResp =
            serde_json::from_value(reply.metadata).map_err(|e| OracleError::Json(e.to_string()))?;
        if !resp.ok {
            return Err(OracleError::CompileRejected {
                stage: resp.stage.unwrap_or_else(|| "unknown".to_string()),
                strict_prod: resp.strict_prod.unwrap_or(strict_prod),
            });
        }
        let wasm_bytes = reply.artifact;
        Ok(CertifiedWasm {
            mode: resp.mode.unwrap_or_else(|| "unknown".to_string()),
            wasm_bytes,
            layout: resp.layout.map(|l| l.to_host_layout()),
        })
    }
}

impl Drop for OracleWorker {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(&u32::MAX.to_le_bytes());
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
