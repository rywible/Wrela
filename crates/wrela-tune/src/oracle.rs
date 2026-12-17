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

#[path = "oracle_wire.rs"]
mod wire;
pub use wire::Operation;
use wire::{OracleFrame, FRAME_LIMIT};

#[derive(Debug)]
pub struct OracleReply {
    pub accepted: bool,
    pub metadata: serde_json::Value,
    pub artifact: Vec<u8>,
    pub wgsl_source: String,
}

/// The exact link inputs, retained only until the current verdict is ready.
/// A failed backend can be replayed with original source spans. No files
/// are reopened during that replay.
#[derive(Clone)]
pub struct LinkSnapshot {
    root: PathBuf,
    source: Vec<u8>,
    options: String,
    paths: std::collections::BTreeMap<String, PathBuf>,
    rendered: bool,
}

impl LinkSnapshot {
    pub fn locate(
        &self,
        worker: &mut OracleWorker,
        blocked: &mut serde_json::Value,
    ) -> Result<(), OracleError> {
        blocked
            .as_object_mut()
            .ok_or_else(|| OracleError::Json("expected diagnostic".into()))?
            .remove("sourcePath");
        if !self.rendered {
            blocked["sourceKind"] = "original".into();
            blocked["sourcePath"] = self.root.to_string_lossy().into_owned().into();
            return Ok(());
        }
        blocked["sourceKind"] = "generated".into();
        let stage = blocked["variant"].as_str().unwrap_or("wasm");
        let result = worker.request(
            Operation::ExplainV2,
            &self.source,
            &format!("{stage}\n{}", self.options),
        )?;
        let d = result.metadata;
        let replay = &d["blocked"];
        if !result.accepted
            || !replay["node"].is_string()
            || [
                "reason",
                "code",
                "node",
                "operation",
                "kernel",
                "mode",
                "type",
                "dynamics",
                "path",
                "variant",
                "target",
            ]
            .iter()
            .any(|k| replay[*k] != blocked[*k])
        {
            return Ok(());
        }
        let path = if let Some(name) = d["source"].as_str() {
            self.paths
                .get(name)
                .ok_or_else(|| OracleError::Json(format!("unlinked diagnostic source {name}")))?
        } else {
            &self.root
        };
        blocked["sourceKind"] = "original".into();
        blocked["sourcePath"] = path.to_string_lossy().into_owned().into();
        for key in ["byteStart", "byteEnd"] {
            blocked[key] = d[key].clone();
        }
        Ok(())
    }
}

/// The oracle identifies a root selector's primary import. Its logical
/// grammar stays there; the filesystem resolver checks actual co-location.
fn check_root_template_path(
    selector: &Path,
    logical: &Path,
    canonical: &Path,
) -> Result<(), OracleError> {
    if logical.file_name() != Some(logical.as_os_str())
        || canonical.parent() != selector.parent()
        || canonical == selector
        || !std::fs::metadata(canonical)
            .map_err(|e| OracleError::Io(e.to_string()))?
            .is_file()
    {
        return Err(OracleError::Io(format!(
            "root template {} must resolve to a different regular file in the selector's directory",
            logical.display()
        )));
    }
    Ok(())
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
        observe: impl FnMut(&Path, Option<&[u8]>),
    ) -> Result<OracleReply, OracleError> {
        Ok(self.link_snapshot(path, src, observe)?.0)
    }

    pub fn link_snapshot(
        &mut self,
        path: &Path,
        src: &[u8],
        mut observe: impl FnMut(&Path, Option<&[u8]>),
    ) -> Result<(OracleReply, LinkSnapshot), OracleError> {
        let err = |e: std::io::Error| OracleError::Io(e.to_string());
        let selector = path.canonicalize().map_err(err)?;
        let base = selector
            .parent()
            .ok_or_else(|| OracleError::Io("missing source directory".into()))?;
        let mut modules = std::collections::BTreeMap::new();
        let mut paths = std::collections::BTreeMap::new();
        let mut root_template: Option<String> = None;
        let mut checked_template: Option<(PathBuf, PathBuf)> = None;
        loop {
            let options =
                serde_json::to_string(&modules).map_err(|e| OracleError::Json(e.to_string()))?;
            let mut reply = self.request(Operation::Link, src, &options)?;
            let Some(names) = reply.metadata["missing"].as_array() else {
                if reply.accepted && root_template.is_some() {
                    let (requested, resolved) = checked_template
                        .as_ref()
                        .ok_or_else(|| OracleError::Json("root template was not resolved".into()))?;
                    if path.canonicalize().map_err(err)? != selector
                        || requested.canonicalize().map_err(err)? != *resolved
                    {
                        return Err(OracleError::Io(
                            "root selector or template changed while linking".into(),
                        ));
                    }
                }
                if let Some(key) = reply.metadata["source"].as_str() {
                    let path: &PathBuf = paths.get(key).ok_or_else(|| {
                        OracleError::Json(format!("diagnostic for unlinked dependency {key}"))
                    })?;
                    reply.metadata["sourcePath"] = path.to_string_lossy().into_owned().into();
                }
                let rendered = reply.accepted && src != reply.artifact;
                let snapshot = LinkSnapshot {
                    root: path.to_owned(),
                    source: if rendered { src.to_owned() } else { Vec::new() },
                    options,
                    paths,
                    rendered,
                };
                return Ok((reply, snapshot));
            };
            let hint = match reply.metadata.get("rootTemplate") {
                None | Some(serde_json::Value::Null) => None,
                Some(value) => Some(value.as_str().ok_or_else(|| {
                    OracleError::Json("invalid root template dependency".into())
                })?),
            };
            let before = modules.len();
            if before == 0 {
                if let Some(primary) = hint {
                    if !names.iter().any(|name| name.as_str() == Some(primary)) {
                        return Err(OracleError::Json(
                            "root template is missing from the initial link request".into(),
                        ));
                    }
                    root_template = Some(primary.to_owned());
                }
            } else if hint != root_template.as_deref() {
                return Err(OracleError::Json(
                    "root template changed between link requests".into(),
                ));
            }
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
                let primary = root_template.as_deref() == Some(key);
                let (dir, file) = if !primary && rel.starts_with("std") && !base.join(rel).is_file() {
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
                if primary {
                    check_root_template_path(&selector, rel, &candidate)?;
                } else if !candidate.starts_with(&dir) {
                    return Err(OracleError::Io(format!(
                        "module outside source directory: {key}"
                    )));
                }
                let source = std::fs::read_to_string(&candidate).map_err(err)?;
                observe(&requested, Some(source.as_bytes()));
                if primary {
                    // Keep the requested name observable: Watch compares its
                    // canonical target as well as its bytes on every refresh.
                    checked_template = Some((requested.clone(), candidate));
                }
                paths.insert(key.to_owned(), requested);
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
        Self::exchange(&mut self.stdin, &mut self.stdout, op, src, options)
    }

    /// Interrupt a long, read-only comparison when its exact inputs have
    /// changed. Never reuse a pipe with an outstanding response. Short
    /// requests complete normally and are checked again before publication.
    pub fn compare_current(
        &mut self,
        client: &OracleClient,
        op: Operation,
        src: &[u8],
        options: &str,
        mut current: impl FnMut() -> bool,
    ) -> Result<Option<OracleReply>, OracleError> {
        use std::sync::mpsc::{channel, RecvTimeoutError};
        use std::time::Duration;
        let Self {
            child,
            stdin,
            stdout,
        } = self;
        let result = std::thread::scope(|scope| {
            let (send, receive) = channel();
            scope.spawn(move || {
                let _ = send.send(Self::exchange(stdin, stdout, op, src, options.as_bytes()));
            });
            let delay = Duration::from_millis(10);
            loop {
                match receive.recv_timeout(delay) {
                    Ok(r) => return r.map(Some),
                    Err(RecvTimeoutError::Disconnected) => {
                        return Err(OracleError::Io("lost oracle response".into()));
                    }
                    Err(RecvTimeoutError::Timeout) if !current() => {
                        // Only signal this owned child. Joining the scoped
                        // exchange drains its outstanding reads before Drop.
                        child.kill().map_err(|e| OracleError::Io(e.to_string()))?;
                        return Ok(None);
                    }
                    Err(RecvTimeoutError::Timeout) => continue,
                }
            }
        })?;
        if result.is_none() {
            *self = client.spawn_worker()?;
        }
        Ok(result)
    }

    fn exchange(
        stdin: &mut ChildStdin,
        stdout: &mut BufReader<ChildStdout>,
        op: Operation,
        src: &[u8],
        options: &[u8],
    ) -> Result<OracleReply, OracleError> {
        let mut body = OracleFrame {
            tag: op as u8,
            first: src,
            second: options,
        }
        .encode()
        .map_err(|why| OracleError::Io(format!("oracle request: {why}")))?;
        let io = |e: std::io::Error| OracleError::Io(e.to_string());
        stdin
            .write_all(&(body.len() as u32).to_le_bytes())
            .map_err(io)?;
        stdin.write_all(&body).map_err(io)?;
        stdin.flush().map_err(io)?;
        let mut prefix = [0; 4];
        stdout.read_exact(&mut prefix).map_err(io)?;
        let len = u32::from_le_bytes(prefix) as usize;
        if !(3..=FRAME_LIMIT).contains(&len) {
            return Err(OracleError::Io("invalid oracle response size".into()));
        }
        body.resize(len, 0);
        stdout.read_exact(&mut body).map_err(io)?;
        let frame = OracleFrame::decode(&body)
            .map_err(|why| OracleError::Io(format!("oracle response: {why}")))?;
        if frame.tag > 1 {
            return Err(OracleError::Io("invalid oracle response".into()));
        }
        let metadata =
            serde_json::from_slice(frame.first).map_err(|e| OracleError::Json(e.to_string()))?;
        let raw = frame.second;
        let (artifact, wgsl_source) = if op.dual() && frame.tag == 0 {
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
        Ok(OracleReply {
            accepted: frame.tag == 0,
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
