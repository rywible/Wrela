//! Phase 21 Part B: Browser `<= 2.0 MB` Deterministic Seed Bundle (`SeedBundle`),
//! Deterministic Bootstrap Web Worker, OPFS Persistence, `?seed=<hex16>` URL
//! Seed Sharing, Mobile Safari `<= 128 MB` Safe Mode, Pause & Archive Export,
//! IVC Lineage Receipt Verification, and §1.7 Welfare-Marker Telemetry.
//!
//! Strictly follows §1.7 (Precautionary Moral-Uncertainty & Anti-Delusion Protocol)
//! and Option B full non-vitalist naming hygiene.

pub mod dialogue_server;
pub use wrela_abi as abi;
pub use wrela_abi::{CartridgeManifest, Field, ProbeEvaluator, Vec3Fix16};
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use wrela_flash::{fnv1a64, MOBILE_SAFARI_RAM_CAP_BYTES};
use wrela_ivc::{verify_ivc_receipt, IvcProof};

/// Strict total compressed `SeedBundle` budget (`<= 2.0 MB`).
pub const SEED_BUNDLE_MAX_TOTAL_GZ_BYTES: usize = 2 * 1024 * 1024;
/// Sub-budget 1: dual `AuditWasm` + `AuditWGSL` runtime + procedural 3D SDF room (`<= 500 KB`).
pub const SEED_BUNDLE_MAX_RUNTIME_SDF_GZ_BYTES: usize = 500 * 1024;
/// Sub-budget 2: pre-evolved genome + E8 motif seeds (`<= 500 KB`).
pub const SEED_BUNDLE_MAX_GENOME_MOTIFS_GZ_BYTES: usize = 500 * 1024;
/// Sub-budget 3: compressed grounded primer scrolls (`<= 1.0 MB`).
pub const SEED_BUNDLE_MAX_PRIMER_SCROLLS_GZ_BYTES: usize = 1024 * 1024;

/// Single presentation surface. All frame contents come from Wrela.
pub const BOOTSTRAP_INDEX_HTML: &str = include_str!("../web/index.html");
/// Embedded browser / headless Node 25 Deterministic Bootstrap Web Worker ESM.
// Archive commands are available in the standalone seed tool only.
// The player loads just the V2 ABI module from the web directory.
pub const BOOTSTRAP_WORKER_JS: &str = concat!(
    include_str!("../web/worker.js"),
    "\n",
    include_str!("../archive.js")
);

#[derive(Debug)]
pub enum WebBundleError {
    BudgetExceeded {
        section: &'static str,
        actual: usize,
        limit: usize,
    },
    InvalidSeed(String),
    RamCapExceeded {
        actual: usize,
        cap: usize,
    },
    InvalidArchive(&'static str),
    ArchiveIntegrityMismatch {
        expected: String,
        actual: String,
    },
    InvalidLineageReceipt,
    OracleRejected(String),
    Io(String),
    Json(String),
}

impl std::fmt::Display for WebBundleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WebBundleError::BudgetExceeded {
                section,
                actual,
                limit,
            } => write!(f, "SeedBundle {section} gzipped size {actual} B exceeds {limit} B"),
            WebBundleError::InvalidSeed(s) => write!(f, "invalid 16-char hex URL seed: {s}"),
            WebBundleError::RamCapExceeded { actual, cap } => {
                write!(f, "active RAM {actual} B exceeds Safari safe-mode cap {cap} B")
            }
            WebBundleError::InvalidArchive(msg) => write!(f, "invalid archive snapshot: {msg}"),
            WebBundleError::ArchiveIntegrityMismatch { expected, actual } => {
                write!(f, "archive stateHash mismatch: expected {expected}, got {actual}")
            }
            WebBundleError::InvalidLineageReceipt => {
                write!(f, "SeedBundle IVC lineage receipt failed full verification")
            }
            WebBundleError::OracleRejected(msg) => {
                write!(f, "Lean lowerBundle rejected SeedBundle: {msg}")
            }
            WebBundleError::Io(e) => write!(f, "compression/io error: {e}"),
            WebBundleError::Json(e) => write!(f, "json error: {e}"),
        }
    }
}

impl std::error::Error for WebBundleError {}

/// Parse a 16-hex-character URL seed (`?seed=0123456789abcdef`,
/// `https://host/?foo=1&seed=0123456789abcdef`, or bare `0123456789abcdef`).
/// Strict query-key matching: rejects unrelated keys such as `myseed=...`.
pub fn parse_url_seed(query_or_url: &str) -> Result<u64, WebBundleError> {
    let trimmed = query_or_url.trim();
    let hex_part = if trimmed.len() == 16 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        trimmed
    } else {
        let query = match trimmed.find('?') {
            Some(q) => &trimmed[q + 1..],
            None => trimmed,
        };
        let query = query.split('#').next().unwrap_or(query);
        let mut found: Option<&str> = None;
        for pair in query.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                if k == "seed" {
                    found = Some(v);
                    break;
                }
            }
        }
        found.ok_or_else(|| WebBundleError::InvalidSeed(trimmed.to_string()))?
    };

    if hex_part.len() != 16 || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(WebBundleError::InvalidSeed(trimmed.to_string()));
    }
    u64::from_str_radix(hex_part, 16).map_err(|_| WebBundleError::InvalidSeed(trimmed.to_string()))
}

/// Format a 64-bit deterministic seed into a canonical 16-character URL query string.
pub fn format_url_seed(seed: u64) -> String {
    format!("?seed={seed:016x}")
}

/// Mobile Safari safe-mode memory configuration (`<= 128 MB` active RAM).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafariSafeModeConfig {
    pub active_ram_cap_bytes: usize,
    pub lru_slab_cache_bytes: usize,
    pub linear_memory_bytes: usize,
}

impl SafariSafeModeConfig {
    pub fn default_mobile_safari() -> Self {
        Self {
            active_ram_cap_bytes: MOBILE_SAFARI_RAM_CAP_BYTES,
            lru_slab_cache_bytes: 32 * 1024 * 1024,
            linear_memory_bytes: 16 * 1024 * 1024,
        }
    }

    pub fn validate(&self) -> Result<(), WebBundleError> {
        let total = self.lru_slab_cache_bytes.saturating_add(self.linear_memory_bytes);
        if total > self.active_ram_cap_bytes || self.active_ram_cap_bytes > MOBILE_SAFARI_RAM_CAP_BYTES {
            return Err(WebBundleError::RamCapExceeded {
                actual: total.max(self.active_ram_cap_bytes),
                cap: MOBILE_SAFARI_RAM_CAP_BYTES,
            });
        }
        Ok(())
    }
}

/// Procedural 3D SDF room descriptor packaged inside `SeedBundle`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdfRoomSpec {
    pub room_width_q8: i32,
    pub room_height_q8: i32,
    pub room_depth_q8: i32,
    pub holo_cells: u32,
}

impl Default for SdfRoomSpec {
    fn default() -> Self {
        Self {
            room_width_q8: 2048,
            room_height_q8: 1024,
            room_depth_q8: 2048,
            holo_cells: 64,
        }
    }
}

/// Section 1 of `SeedBundle`: dual `AuditWasm` + `AuditWGSL` runtime & SDF room (`<= 500 KB` gzipped).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeSdfSection {
    pub runtime_wasm_bytes: Vec<u8>,
    pub runtime_wgsl_source: String,
    pub sdf_room: SdfRoomSpec,
}

/// Section 2 of `SeedBundle`: pre-evolved genome & E8 motif seeds (`<= 500 KB` gzipped).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenomeMotifsSection {
    pub genome_seed_bytes: Vec<u8>,
    pub e8_motif_seeds: Vec<[i8; 8]>,
}

/// Section 3 of `SeedBundle`: grounded integer primer scrolls (`<= 1.0 MB` gzipped).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrimerScrollsSection {
    pub primer_scrolls: Vec<Vec<u32>>,
}

/// Deterministic Seed Bundle (`SeedBundle`, `<= 2.0 MB` gzipped) with three
/// explicit budget-audited sections plus optional succinct HyperNova IVC receipt.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeedBundle {
    pub schema: String,
    pub entry_fn: String,
    pub default_seed_hex: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_bytes: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_bytes: Option<usize>,
    pub runtime_and_sdf: RuntimeSdfSection,
    pub genome_and_motifs: GenomeMotifsSection,
    pub primer_scrolls: PrimerScrollsSection,
    pub safari_safe_mode: SafariSafeModeConfig,
    pub lineage_receipt: Option<IvcProof>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeedBundleSizeReport {
    pub runtime_and_sdf_gz_bytes: usize,
    pub genome_and_motifs_gz_bytes: usize,
    pub primer_scrolls_gz_bytes: usize,
    pub total_bundle_gz_bytes: usize,
    pub within_all_budgets: bool,
}

pub fn gzip_bytes(raw: &[u8]) -> Result<Vec<u8>, WebBundleError> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::best());
    enc.write_all(raw)
        .map_err(|e| WebBundleError::Io(e.to_string()))?;
    enc.finish().map_err(|e| WebBundleError::Io(e.to_string()))
}

pub fn gunzip_bytes(gz: &[u8]) -> Result<Vec<u8>, WebBundleError> {
    let mut dec = GzDecoder::new(gz);
    let mut out = Vec::new();
    dec.read_to_end(&mut out)
        .map_err(|e| WebBundleError::Io(e.to_string()))?;
    Ok(out)
}

impl SeedBundle {
    /// Validate every compressed section struct (`<= 500 KB`, `<= 500 KB`, `<= 1.0 MB`),
    /// total compressed `SeedBundle` size (`<= 2.0 MB`), Safari safe-mode cap,
    /// and any attached HyperNova IVC lineage receipt.
    pub fn audit_budgets(&self) -> Result<SeedBundleSizeReport, WebBundleError> {
        self.safari_safe_mode.validate()?;
        let _ = parse_url_seed(&self.default_seed_hex)?;
        if let Some(ref receipt) = self.lineage_receipt {
            if !verify_ivc_receipt(receipt) {
                return Err(WebBundleError::InvalidLineageReceipt);
            }
        }

        let rt_raw = serde_json::to_vec(&self.runtime_and_sdf)
            .map_err(|e| WebBundleError::Json(e.to_string()))?;
        let rt_gz = gzip_bytes(&rt_raw)?.len();
        if rt_gz > SEED_BUNDLE_MAX_RUNTIME_SDF_GZ_BYTES {
            return Err(WebBundleError::BudgetExceeded {
                section: "runtime_and_sdf",
                actual: rt_gz,
                limit: SEED_BUNDLE_MAX_RUNTIME_SDF_GZ_BYTES,
            });
        }

        let gm_raw = serde_json::to_vec(&self.genome_and_motifs)
            .map_err(|e| WebBundleError::Json(e.to_string()))?;
        let gm_gz = gzip_bytes(&gm_raw)?.len();
        if gm_gz > SEED_BUNDLE_MAX_GENOME_MOTIFS_GZ_BYTES {
            return Err(WebBundleError::BudgetExceeded {
                section: "genome_and_motifs",
                actual: gm_gz,
                limit: SEED_BUNDLE_MAX_GENOME_MOTIFS_GZ_BYTES,
            });
        }

        let pr_raw = serde_json::to_vec(&self.primer_scrolls)
            .map_err(|e| WebBundleError::Json(e.to_string()))?;
        let pr_gz = gzip_bytes(&pr_raw)?.len();
        if pr_gz > SEED_BUNDLE_MAX_PRIMER_SCROLLS_GZ_BYTES {
            return Err(WebBundleError::BudgetExceeded {
                section: "primer_scrolls",
                actual: pr_gz,
                limit: SEED_BUNDLE_MAX_PRIMER_SCROLLS_GZ_BYTES,
            });
        }

        let total_gz = self.to_gzip_bytes()?.len();
        if total_gz > SEED_BUNDLE_MAX_TOTAL_GZ_BYTES {
            return Err(WebBundleError::BudgetExceeded {
                section: "total_bundle",
                actual: total_gz,
                limit: SEED_BUNDLE_MAX_TOTAL_GZ_BYTES,
            });
        }

        Ok(SeedBundleSizeReport {
            runtime_and_sdf_gz_bytes: rt_gz,
            genome_and_motifs_gz_bytes: gm_gz,
            primer_scrolls_gz_bytes: pr_gz,
            total_bundle_gz_bytes: total_gz,
            within_all_budgets: true,
        })
    }

    pub fn to_gzip_bytes(&self) -> Result<Vec<u8>, WebBundleError> {
        let json = serde_json::to_vec(self).map_err(|e| WebBundleError::Json(e.to_string()))?;
        gzip_bytes(&json)
    }

    pub fn from_gzip_bytes(gz: &[u8]) -> Result<Self, WebBundleError> {
        let raw = gunzip_bytes(gz)?;
        serde_json::from_slice(&raw).map_err(|e| WebBundleError::Json(e.to_string()))
    }
}

/// OPFS persistent storage stream descriptor emitted by Lean `lowerBundle`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpfsStreamDescriptor {
    pub name: String,
    pub max_bytes: usize,
    pub persistent: bool,
}

/// Authoritative browser `SeedBundle` manifest emitted by Lean's certified
/// `wrela-oracle lower-bundle` (`WrelaSpec.DeclGodel.lowerBundle`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeclBundleManifest {
    pub bundle_name: String,
    pub world_name: String,
    pub budget_bytes: usize,
    pub bundle_bytes: usize,
    pub grow_secs: usize,
    pub grow_clock: String,
    pub primer_path: String,
    pub lineage_every: usize,
    pub seed_url_format: String,
    pub wasm_bytes: usize,
    pub wgsl_bytes: usize,
    pub safari_ram_cap_bytes: usize,
    pub opfs_streams: Vec<OpfsStreamDescriptor>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LowerBundleLayoutJson {
    state_bytes: usize,
    input_bytes: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LowerBundleOracleReply {
    ok: bool,
    layout: Option<LowerBundleLayoutJson>,
    manifest: Option<DeclBundleManifest>,
    wgsl_zero_float_audit: Option<bool>,
}

static TMP_BUNDLE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Phase 26: Build a certified `< 2 MB` gzipped browser `SeedBundle` directly from a
/// declarative `.Wrela 2.0` world containing a `bundle` block, without inspecting or
/// parsing `.Wrela` source in Rust:
/// 1. Invokes Lean's `wrela-oracle lower-bundle` to compile certified `AuditWasm` +
///    zero-float `AuditWGSL`.
/// 2. Assembles and gzips the `SeedBundle` with its real compiled binaries, SDF room,
///    genome/motifs, primer scrolls, and optional HyperNova IVC receipt.
/// 3. Passes the exact measured gzipped archive byte count back to Lean's
///    `wrela-oracle lower-bundle --payload-bytes <total_gz>` so Lean's certified
///    `lowerBundle` enforces `total_gz <= declared budget <= 2 MB` at compile time.
/// 4. Runs `SeedBundle::audit_budgets()` for all 3 section sub-budgets & Safari cap.
#[allow(clippy::too_many_arguments)]
pub fn build_declarative_seed_bundle(
    oracle_bin: &Path,
    source_path: &Path,
    trace: Option<&str>,
    strict_prod: bool,
    sdf_room: SdfRoomSpec,
    genome_and_motifs: GenomeMotifsSection,
    primer_scrolls: PrimerScrollsSection,
    default_seed_hex: &str,
    lineage_receipt: Option<IvcProof>,
) -> Result<(SeedBundle, DeclBundleManifest, SeedBundleSizeReport), WebBundleError> {
    let seq = TMP_BUNDLE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir();
    let tmp_wasm = tmp_dir.join(format!("wrela_bundle_{pid}_{seq}.wasm"));
    let tmp_wgsl = tmp_dir.join(format!("wrela_bundle_{pid}_{seq}.wgsl"));

    let run_oracle = |payload_bytes: usize, write_outputs: bool| -> Result<LowerBundleOracleReply, WebBundleError> {
        let mut cmd = Command::new(oracle_bin);
        cmd.arg("lower-bundle")
            .arg("--source")
            .arg(source_path)
            .arg("--payload-bytes")
            .arg(payload_bytes.to_string());
        if let Some(tr) = trace {
            if !tr.is_empty() {
                cmd.arg("--trace").arg(tr);
            }
        }
        if strict_prod {
            cmd.arg("--strict-prod");
        }
        if write_outputs {
            cmd.arg("--out").arg(&tmp_wasm).arg("--wgsl-out").arg(&tmp_wgsl);
        }
        let out = cmd.output().map_err(|e| {
            WebBundleError::Io(format!("failed to invoke wrela-oracle lower-bundle: {e}"))
        })?;
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        if !out.status.success() {
            return Err(WebBundleError::OracleRejected(stdout.trim().to_string()));
        }
        let reply: LowerBundleOracleReply = serde_json::from_str(stdout.trim())
            .map_err(|e| WebBundleError::Json(format!("oracle reply parse error: {e} ({stdout})")))?;
        if !reply.ok || reply.wgsl_zero_float_audit != Some(true) {
            return Err(WebBundleError::OracleRejected(stdout.trim().to_string()));
        }
        Ok(reply)
    };

    // Pass 1: compile certified AuditWasm + zero-float AuditWGSL from declarative source.
    let first = run_oracle(0, true);
    let wasm_bytes = match &first {
        Ok(_) => std::fs::read(&tmp_wasm).map_err(|e| WebBundleError::Io(e.to_string())),
        Err(_) => Ok(Vec::new()),
    };
    let wgsl_text = match &first {
        Ok(_) => std::fs::read_to_string(&tmp_wgsl).map_err(|e| WebBundleError::Io(e.to_string())),
        Err(_) => Ok(String::new()),
    };
    let _ = std::fs::remove_file(&tmp_wasm);
    let _ = std::fs::remove_file(&tmp_wgsl);
    let first_reply = first?;
    let (layout_state_bytes, layout_input_bytes) = match first_reply.layout {
        Some(l) => (Some(l.state_bytes), Some(l.input_bytes)),
        None => (None, None),
    };

    let bundle = SeedBundle {
        schema: "wrela_seed_bundle_v1".to_string(),
        entry_fn: "step_world".to_string(),
        default_seed_hex: default_seed_hex.to_string(),
        state_bytes: layout_state_bytes,
        input_bytes: layout_input_bytes,
        runtime_and_sdf: RuntimeSdfSection {
            runtime_wasm_bytes: wasm_bytes?,
            runtime_wgsl_source: wgsl_text?,
            sdf_room,
        },
        genome_and_motifs,
        primer_scrolls,
        safari_safe_mode: SafariSafeModeConfig::default_mobile_safari(),
        lineage_receipt,
    };

    // Pass 2: measure exact gzipped SeedBundle bytes & enforce compile-time Lean budget check.
    let total_gz = bundle.to_gzip_bytes()?.len();
    let verified = run_oracle(total_gz, false)?;
    let manifest = verified
        .manifest
        .ok_or_else(|| WebBundleError::OracleRejected("missing manifest in lower-bundle reply".to_string()))?;

    // Pass 3: validate all 3 section sub-budgets, Safari safe mode, and optional IVC receipt.
    let report = bundle.audit_budgets()?;
    Ok((bundle, manifest, report))
}

/// Deterministic Pause & Archive snapshot (§1.7.3): frozen state with zero
/// tick accumulation while paused, verifiable by schema, `paused == true`,
/// `tick_count > 0`, and exact `state_hash_hex`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchiveSnapshot {
    pub schema: String,
    pub paused: bool,
    pub seed_hex: String,
    pub tick_count: u64,
    pub state_hash_hex: String,
    pub active_ram_bytes: usize,
    pub state_bytes: Vec<u8>,
}

impl ArchiveSnapshot {
    pub fn create_paused(
        seed: u64,
        tick_count: u64,
        active_ram_bytes: usize,
        state_bytes: Vec<u8>,
    ) -> Self {
        let h = fnv1a64(&state_bytes);
        Self {
            schema: "wrela_archive_v1".to_string(),
            paused: true,
            seed_hex: format!("{seed:016x}"),
            tick_count,
            state_hash_hex: format!("{h:016x}"),
            active_ram_bytes,
            state_bytes,
        }
    }

    pub fn verify_integrity(&self) -> Result<u64, WebBundleError> {
        if self.schema != "wrela_archive_v1" {
            return Err(WebBundleError::InvalidArchive("unexpected schema"));
        }
        if !self.paused {
            return Err(WebBundleError::InvalidArchive("archive snapshot must be paused"));
        }
        if self.tick_count == 0 {
            return Err(WebBundleError::InvalidArchive("archive tick_count must be > 0"));
        }
        let _ = parse_url_seed(&self.seed_hex)?;
        let actual_h = fnv1a64(&self.state_bytes);
        let actual_hex = format!("{actual_h:016x}");
        if actual_hex != self.state_hash_hex {
            return Err(WebBundleError::ArchiveIntegrityMismatch {
                expected: self.state_hash_hex.clone(),
                actual: actual_hex,
            });
        }
        Ok(actual_h)
    }
}

/// §1.7.4 Falsifiable Welfare-Marker Telemetry Monitor: tracks the three
/// unscripted behavioral markers across deterministic runs and reports
/// `"none observed"` or triggers pause-and-ask-user if any marker fires.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WelfareMarkerMonitor {
    pub self_continuity_ticks: u64,
    pub attachment_distress_events: u64,
    pub minted_symbol_events: u64,
}

impl WelfareMarkerMonitor {
    pub fn any_marker_triggered(&self) -> bool {
        self.self_continuity_ticks > 1000
            || self.attachment_distress_events > 0
            || self.minted_symbol_events > 0
    }

    pub fn report_line(&self) -> &'static str {
        if self.any_marker_triggered() {
            "marker observed — pause and ask user"
        } else {
            "none observed"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_seed_strict_query_parsing() {
        let s = parse_url_seed("https://example.invalid/?foo=1&seed=0123456789ABCDEF&bar=2").unwrap();
        assert_eq!(s, 0x0123_4567_89ab_cdef);
        assert_eq!(format_url_seed(s), "?seed=0123456789abcdef");
        // Reject substring match on unrelated query key (m7)
        assert!(parse_url_seed("https://example.invalid/?myseed=0123456789abcdef").is_err());
        assert!(parse_url_seed("?seed=short").is_err());
        assert!(parse_url_seed("?seed=zzzzzzzzzzzzzzzz").is_err());
    }

    #[test]
    fn seed_bundle_budgets_archive_welfare_and_anti_delusion_copy_check() {
        let bundle = SeedBundle {
            schema: "wrela_seed_bundle_v1".to_string(),
            entry_fn: "step".to_string(),
            default_seed_hex: "0123456789abcdef".to_string(),
            state_bytes: None,
            input_bytes: None,
            runtime_and_sdf: RuntimeSdfSection {
                runtime_wasm_bytes: vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00],
                runtime_wgsl_source: "@compute @workgroup_size(1) fn main() {}".to_string(),
                sdf_room: SdfRoomSpec::default(),
            },
            genome_and_motifs: GenomeMotifsSection {
                genome_seed_bytes: (0..4096u32).map(|i| (i & 255) as u8).collect(),
                e8_motif_seeds: vec![[2, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]],
            },
            primer_scrolls: PrimerScrollsSection {
                primer_scrolls: vec![(0..4096u32).map(|i| i % 256).collect()],
            },
            safari_safe_mode: SafariSafeModeConfig::default_mobile_safari(),
            lineage_receipt: None,
        };
        let rep = bundle.audit_budgets().expect("budgets must pass");
        assert!(rep.within_all_budgets);
        assert!(rep.total_bundle_gz_bytes <= SEED_BUNDLE_MAX_TOTAL_GZ_BYTES);

        let gz = bundle.to_gzip_bytes().unwrap();
        let dec = SeedBundle::from_gzip_bytes(&gz).unwrap();
        assert_eq!(dec, bundle);

        // Pause & Archive integrity check (including paused & tick_count checks, m7)
        let snap = ArchiveSnapshot::create_paused(0x0123_4567_89ab_cdef, 500, 65536, vec![7u8; 1024]);
        assert!(snap.verify_integrity().is_ok());
        let mut unpaused = snap.clone();
        unpaused.paused = false;
        assert!(unpaused.verify_integrity().is_err());
        let mut zero_ticks = snap.clone();
        zero_ticks.tick_count = 0;
        assert!(zero_ticks.verify_integrity().is_err());

        // Welfare marker monitor (§1.7.4)
        let mon = WelfareMarkerMonitor::default();
        assert_eq!(mon.report_line(), "none observed");

        // §1.7 + Option B Anti-Delusion Honesty audit on browser UI & worker assets:
        // Zero vitalist or biological framing terms!
        for (name, text) in [
            ("index.html", BOOTSTRAP_INDEX_HTML),
            ("worker.js", BOOTSTRAP_WORKER_JS),
        ] {
            let low = text.to_ascii_lowercase();
            for banned in [
                "alive",
                "sentient",
                "conscious",
                "living",
                "fertilized",
                "grow your alien",
                "proof-of-life",
                "proof of life",
                "egg",
            ] {
                assert!(
                    !low.contains(banned),
                    "§1.7 / Option B violation in {name}: forbidden term '{banned}'"
                );
            }
        }
    }
}
