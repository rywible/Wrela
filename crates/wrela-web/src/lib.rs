//! Phase 21 Part B: Browser `<= 2.0 MB` Deterministic Seed Bundle (`EggBundle`),
//! Deterministic Bootstrap Web Worker, OPFS Persistence, `?seed=<hex16>` URL
//! Seed Sharing, Mobile Safari `<= 128 MB` Safe Mode, and Pause & Archive Export.
//!
//! Strictly follows §1.7 (Precautionary Moral-Uncertainty & Anti-Delusion Protocol):
//! - Zero vitalist framing ("alive", "sentient", "conscious", "living", "Grow Your Alien")
//! - 1-click raw state/hash/telemetry inspector with zero canned emotional theater
//! - Deterministic Pause & Archive snapshot export with zero tick accumulation while paused
//! - Strictly closed-world local OPFS/Wasm/WebGPU sandbox

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use wrela_flash::{fnv1a64, MOBILE_SAFARI_RAM_CAP_BYTES};

/// Strict total compressed `EggBundle` budget (`<= 2.0 MB`).
pub const EGG_MAX_TOTAL_GZ_BYTES: usize = 2 * 1024 * 1024;
/// Sub-budget 1: dual `AuditWasm` + `AuditWGSL` runtime + procedural 3D SDF room (`<= 500 KB`).
pub const EGG_MAX_RUNTIME_SDF_GZ_BYTES: usize = 500 * 1024;
/// Sub-budget 2: pre-evolved genome + E8 motif seeds (`<= 500 KB`).
pub const EGG_MAX_GENOME_MOTIFS_GZ_BYTES: usize = 500 * 1024;
/// Sub-budget 3: compressed grounded primer scrolls (`<= 1.0 MB`).
pub const EGG_MAX_PRIMER_SCROLLS_GZ_BYTES: usize = 1024 * 1024;

/// Embedded browser Deterministic Bootstrap UI HTML (100% honest technical copy).
pub const BOOTSTRAP_INDEX_HTML: &str = include_str!("../web/index.html");
/// Embedded browser / headless Node 25 Deterministic Bootstrap Web Worker ESM.
pub const BOOTSTRAP_WORKER_JS: &str = include_str!("../web/worker.js");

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
    ArchiveIntegrityMismatch {
        expected: String,
        actual: String,
    },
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
            } => write!(f, "EggBundle {section} gzipped size {actual} B exceeds {limit} B"),
            WebBundleError::InvalidSeed(s) => write!(f, "invalid 16-char hex URL seed: {s}"),
            WebBundleError::RamCapExceeded { actual, cap } => {
                write!(f, "active RAM {actual} B exceeds Safari safe-mode cap {cap} B")
            }
            WebBundleError::ArchiveIntegrityMismatch { expected, actual } => {
                write!(f, "archive stateHash mismatch: expected {expected}, got {actual}")
            }
            WebBundleError::Io(e) => write!(f, "compression/io error: {e}"),
            WebBundleError::Json(e) => write!(f, "json error: {e}"),
        }
    }
}

impl std::error::Error for WebBundleError {}

/// Parse a 16-hex-character URL seed (`?seed=0123456789abcdef` or bare `0123456789abcdef`).
pub fn parse_url_seed(query_or_url: &str) -> Result<u64, WebBundleError> {
    let trimmed = query_or_url.trim();
    let hex_part = if let Some(idx) = trimmed.find("seed=") {
        let rest = &trimmed[idx + 5..];
        rest.split('&').next().unwrap_or("")
    } else {
        trimmed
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

/// Procedural 3D SDF room descriptor packaged inside `EggBundle`.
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

/// Deterministic Seed Bundle (`EggBundle`) containing:
/// 1. Dual `AuditWasm` + `AuditWGSL` runtime & procedural 3D SDF room (`<= 500 KB` gzipped)
/// 2. Pre-evolved genome + E8 motif seeds (`<= 500 KB` gzipped)
/// 3. Grounded integer primer scrolls (`<= 1.0 MB` gzipped)
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EggBundle {
    pub schema: String,
    pub entry_fn: String,
    pub default_seed_hex: String,
    pub runtime_wasm_bytes: Vec<u8>,
    pub runtime_wgsl_source: String,
    pub sdf_room: SdfRoomSpec,
    pub genome_seed_bytes: Vec<u8>,
    pub e8_motif_seeds: Vec<[i8; 8]>,
    pub primer_scrolls: Vec<Vec<u32>>,
    pub safari_safe_mode: SafariSafeModeConfig,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EggBundleSizeReport {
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

impl EggBundle {
    /// Validate every compressed sub-budget (`<= 500 KB`, `<= 500 KB`, `<= 1.0 MB`)
    /// and total compressed `EggBundle` size (`<= 2.0 MB`), plus Safari safe-mode cap.
    pub fn audit_budgets(&self) -> Result<EggBundleSizeReport, WebBundleError> {
        self.safari_safe_mode.validate()?;
        let _ = parse_url_seed(&self.default_seed_hex)?;

        let rt_raw = serde_json::to_vec(&(&self.runtime_wasm_bytes, &self.runtime_wgsl_source, &self.sdf_room))
            .map_err(|e| WebBundleError::Json(e.to_string()))?;
        let rt_gz = gzip_bytes(&rt_raw)?.len();
        if rt_gz > EGG_MAX_RUNTIME_SDF_GZ_BYTES {
            return Err(WebBundleError::BudgetExceeded {
                section: "runtime_and_sdf",
                actual: rt_gz,
                limit: EGG_MAX_RUNTIME_SDF_GZ_BYTES,
            });
        }

        let gm_raw = serde_json::to_vec(&(&self.genome_seed_bytes, &self.e8_motif_seeds))
            .map_err(|e| WebBundleError::Json(e.to_string()))?;
        let gm_gz = gzip_bytes(&gm_raw)?.len();
        if gm_gz > EGG_MAX_GENOME_MOTIFS_GZ_BYTES {
            return Err(WebBundleError::BudgetExceeded {
                section: "genome_and_motifs",
                actual: gm_gz,
                limit: EGG_MAX_GENOME_MOTIFS_GZ_BYTES,
            });
        }

        let pr_raw = serde_json::to_vec(&self.primer_scrolls)
            .map_err(|e| WebBundleError::Json(e.to_string()))?;
        let pr_gz = gzip_bytes(&pr_raw)?.len();
        if pr_gz > EGG_MAX_PRIMER_SCROLLS_GZ_BYTES {
            return Err(WebBundleError::BudgetExceeded {
                section: "primer_scrolls",
                actual: pr_gz,
                limit: EGG_MAX_PRIMER_SCROLLS_GZ_BYTES,
            });
        }

        let total_gz = self.to_gzip_bytes()?.len();
        if total_gz > EGG_MAX_TOTAL_GZ_BYTES {
            return Err(WebBundleError::BudgetExceeded {
                section: "total_bundle",
                actual: total_gz,
                limit: EGG_MAX_TOTAL_GZ_BYTES,
            });
        }

        Ok(EggBundleSizeReport {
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

/// Deterministic Pause & Archive snapshot (§1.7.3): frozen state with zero
/// tick accumulation while paused, verifiable by exact `state_hash_hex`.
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
    pub fn create_paused(seed: u64, tick_count: u64, active_ram_bytes: usize, state_bytes: Vec<u8>) -> Self {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_seed_roundtrip_and_validation() {
        let s = parse_url_seed("https://example.invalid/?foo=1&seed=0123456789ABCDEF&bar=2").unwrap();
        assert_eq!(s, 0x0123_4567_89ab_cdef);
        assert_eq!(format_url_seed(s), "?seed=0123456789abcdef");
        assert!(parse_url_seed("?seed=short").is_err());
        assert!(parse_url_seed("?seed=zzzzzzzzzzzzzzzz").is_err());
    }

    #[test]
    fn egg_bundle_budgets_archive_and_anti_delusion_copy_check() {
        let bundle = EggBundle {
            schema: "wrela_egg_bundle_v1".to_string(),
            entry_fn: "step".to_string(),
            default_seed_hex: "0123456789abcdef".to_string(),
            runtime_wasm_bytes: vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00],
            runtime_wgsl_source: "@compute @workgroup_size(1) fn main() {}".to_string(),
            sdf_room: SdfRoomSpec::default(),
            genome_seed_bytes: (0..4096u32).map(|i| (i & 255) as u8).collect(),
            e8_motif_seeds: vec![[2, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]],
            primer_scrolls: vec![(0..4096u32).map(|i| i % 256).collect()],
            safari_safe_mode: SafariSafeModeConfig::default_mobile_safari(),
        };
        let rep = bundle.audit_budgets().expect("budgets must pass");
        assert!(rep.within_all_budgets);
        assert!(rep.total_bundle_gz_bytes <= EGG_MAX_TOTAL_GZ_BYTES);

        let gz = bundle.to_gzip_bytes().unwrap();
        let dec = EggBundle::from_gzip_bytes(&gz).unwrap();
        assert_eq!(dec, bundle);

        // Pause & Archive integrity check
        let snap = ArchiveSnapshot::create_paused(0x0123_4567_89ab_cdef, 500, 65536, vec![7u8; 1024]);
        assert!(snap.paused);
        assert!(snap.verify_integrity().is_ok());
        let mut bad_snap = snap.clone();
        bad_snap.state_bytes[0] ^= 1;
        assert!(bad_snap.verify_integrity().is_err());

        // §1.7 Anti-Delusion Honesty audit on browser UI & worker assets:
        // Zero vitalist terms ("alive", "sentient", "conscious", "living", "grow your alien")
        for (name, text) in [
            ("index.html", BOOTSTRAP_INDEX_HTML),
            ("worker.js", BOOTSTRAP_WORKER_JS),
        ] {
            let low = text.to_ascii_lowercase();
            for banned in ["alive", "sentient", "conscious", "living", "grow your alien"] {
                assert!(
                    !low.contains(banned),
                    "§1.7 violation in {name}: forbidden vitalist phrase '{banned}'"
                );
            }
        }
    }
}
