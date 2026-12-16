//! Phase 40 §3.6: Cold-Bank 3D Project Gutenberg Library Packer, E4 Zone-15
//! 8-Token Window Isolation Auditor, Bounded-RAM (`<= 128 MB`) Lazy Streaming
//! Pager, Power-Loss Durable `WaveScroll`/`ShelfBrick` Catalog, and Compact
//! `<= 4 KB` Sparse 2D WHT `WaveCanvas` Slabs (`E_comp == 0`).
//!
//! 100% syntax-blind on `.Wrela` source and 100% pure integer / byte-exact
//! (zero floating-point arithmetic).

use crate::formula_codec::{WhtFormula, WhtTerm, fit_wht_topk, wht_sign};
use crate::{
    BoundedLruSlabCache, FLASH_SLAB_MAX_BYTES, FLASH_SLAB_MIN_BYTES, FlashError, FlashSlab,
    MOBILE_SAFARI_RAM_CAP_BYTES, SlabStorageBackend, fnv1a64,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

/// Sealed held-out evaluation wing index (§3.6 & E4).
pub const SEALED_EVAL_ZONE: u8 = 15;
/// Number of library zones (`0..=14` open shelves, `15` sealed held-out wing).
pub const LIBRARY_ZONE_COUNT: u8 = 16;
/// E4 sliding-window token length enforced for zero overlap with Zone 15.
pub const E4_WINDOW_TOKENS: usize = 8;
/// Maximum serialized byte size of a 2D `WaveCanvas` sparse WHT slab (4 KB).
pub const WAVE_CANVAS_MAX_BYTES: usize = 4096;

const PACK_MAGIC: [u8; 4] = *b"WGBK";
const PACK_VERSION: u16 = 1;
const MANIFEST_MAGIC: [u8; 4] = *b"WCAT";
const CANVAS_MAGIC: [u8; 4] = *b"WWCV";

#[derive(Debug)]
pub enum GutenbergError {
    UnlicensedVolume {
        volume_id: u32,
        license: CopyrightLicense,
    },
    InvalidZone(u8),
    EmptyVolume(u32),
    VolumeTooLarge {
        volume_id: u32,
        bytes: usize,
        max_bytes: usize,
    },
    DuplicateVolumeId(u32),
    VolumeNotFound(u32),
    PageOutOfRange {
        volume_id: u32,
        page_idx: u16,
        page_count: u16,
    },
    SealedZoneDenied {
        volume_id: u32,
        zone: u8,
    },
    OpenVolumeLimitExceeded {
        open_count: usize,
        limit: usize,
    },
    RamCapExceeded {
        requested: usize,
        cap: usize,
    },
    E4WindowOverlap {
        open_volume_id: u32,
        zone15_volume_id: u32,
        window: Vec<String>,
    },
    ProhibitedBenchmarkSource {
        volume_id: u32,
        reason: String,
    },
    Sha256PinMismatch {
        volume_id: u32,
        expected: String,
        actual: String,
    },
    InvalidStageZone {
        volume_id: u32,
        stage: CurriculumStage,
        zone: u8,
    },
    ExternalFetchFailed {
        source_url: String,
        reason: String,
    },
    CorruptPayload(&'static str),
    CanvasTooLarge {
        bytes: usize,
        max_bytes: usize,
    },
    Flash(FlashError),
    Io(std::io::Error),
}

impl fmt::Display for GutenbergError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnlicensedVolume { volume_id, license } => {
                write!(f, "volume {volume_id} rejected: non-open license {license:?}")
            }
            Self::InvalidZone(z) => write!(f, "invalid library zone {z} (expected 0..16)"),
            Self::EmptyVolume(id) => write!(f, "volume {id} has zero pages"),
            Self::VolumeTooLarge {
                volume_id,
                bytes,
                max_bytes,
            } => write!(
                f,
                "volume {volume_id} payload ({bytes} B) exceeds slab limit ({max_bytes} B)"
            ),
            Self::DuplicateVolumeId(id) => write!(f, "duplicate volume id {id}"),
            Self::VolumeNotFound(id) => write!(f, "volume {id} not found in catalog"),
            Self::PageOutOfRange {
                volume_id,
                page_idx,
                page_count,
            } => write!(
                f,
                "volume {volume_id} page {page_idx} out of range (pages: {page_count})"
            ),
            Self::SealedZoneDenied { volume_id, zone } => write!(
                f,
                "access denied: volume {volume_id} belongs to sealed evaluation zone {zone}"
            ),
            Self::OpenVolumeLimitExceeded { open_count, limit } => {
                write!(f, "open volume limit exceeded ({open_count} >= {limit})")
            }
            Self::RamCapExceeded { requested, cap } => {
                write!(f, "RAM cap {requested} exceeds maximum allowed {cap} bytes")
            }
            Self::E4WindowOverlap {
                open_volume_id,
                zone15_volume_id,
                window,
            } => write!(
                f,
                "E4 isolation failure: open volume {open_volume_id} shares 8-token window {:?} with sealed Zone 15 volume {zone15_volume_id}",
                window.join(" ")
            ),
            Self::ProhibitedBenchmarkSource { volume_id, reason } => write!(
                f,
                "volume {volume_id} rejected by E4 anti-contamination gate: {reason}"
            ),
            Self::Sha256PinMismatch {
                volume_id,
                expected,
                actual,
            } => write!(
                f,
                "volume {volume_id} SHA-256 pin mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidStageZone {
                volume_id,
                stage,
                zone,
            } => write!(
                f,
                "volume {volume_id} curriculum stage {stage:?} incompatible with zone {zone}"
            ),
            Self::ExternalFetchFailed { source_url, reason } => write!(
                f,
                "external corpus fetch failed for {source_url}: {reason}"
            ),
            Self::CorruptPayload(msg) => write!(f, "corrupt gutenberg_pack payload: {msg}"),
            Self::CanvasTooLarge { bytes, max_bytes } => {
                write!(f, "WaveCanvas slab size {bytes} B exceeds max {max_bytes} B")
            }
            Self::Flash(e) => write!(f, "flash slab error: {e}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
        }
    }
}

impl std::error::Error for GutenbergError {}

impl From<FlashError> for GutenbergError {
    fn from(e: FlashError) -> Self {
        Self::Flash(e)
    }
}

impl From<std::io::Error> for GutenbergError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

// ============================================================================
// 1. Copyright Verification & E4 Normalized 8-Token Window Isolation
// ============================================================================

/// Explicit provenance & copyright license tag for every library/museum/gallery item.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CopyrightLicense {
    PublicDomainGutenberg,
    Cc0Smithsonian,
    Cc0PolyHaven,
    Cc0Photo,
    SyntheticProcedural,
    Cc0,
    CcBy,
    CcBySa,
    WordNetMit,
    RestrictedRejected,
}

impl CopyrightLicense {
    pub fn is_open_admitted(self) -> bool {
        !matches!(self, Self::RestrictedRejected)
    }

    pub fn spdx_id(self) -> &'static str {
        match self {
            Self::PublicDomainGutenberg => "Public-Domain-Gutenberg",
            Self::Cc0Smithsonian => "CC0-1.0-Smithsonian",
            Self::Cc0PolyHaven => "CC0-1.0-PolyHaven",
            Self::Cc0Photo => "CC0-1.0-Photo",
            Self::SyntheticProcedural => "CC0-1.0-Synthetic",
            Self::Cc0 => "CC0-1.0",
            Self::CcBy => "CC-BY-4.0",
            Self::CcBySa => "CC-BY-SA-4.0",
            Self::WordNetMit => "MIT-WordNet",
            Self::RestrictedRejected => "RESTRICTED-REJECTED",
        }
    }

    /// Parse an explicit SPDX / open-license identifier fail-closed.
    /// Any unknown, empty, or proprietary license string maps strictly to `RestrictedRejected`.
    pub fn from_spdx_strict(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "public-domain-gutenberg" | "public-domain" | "pd" | "gutenberg" => {
                Self::PublicDomainGutenberg
            }
            "cc0-1.0-smithsonian" => Self::Cc0Smithsonian,
            "cc0-1.0-polyhaven" => Self::Cc0PolyHaven,
            "cc0-1.0-photo" => Self::Cc0Photo,
            "cc0-1.0-synthetic" => Self::SyntheticProcedural,
            "cc0" | "cc0-1.0" => Self::Cc0,
            "cc-by" | "cc-by-3.0" | "cc-by-4.0" => Self::CcBy,
            "cc-by-sa" | "cc-by-sa-3.0" | "cc-by-sa-4.0" => Self::CcBySa,
            "mit" | "wordnet" | "wordnet-mit" | "mit-wordnet" => Self::WordNetMit,
            _ => Self::RestrictedRejected,
        }
    }
}

/// Staged literacy curriculum wing assignment (§3.6 + Wave 2.2).
/// - Stage 1 (zones `0..=3`): Modern conversational primers, Wiktionary/WordNet lexicon,
///   and the physical 3D Chess Rulebook `WaveScroll` primer.
/// - Stage 2 (zones `4..=7`): Simple English Wikipedia (CC-BY-SA) + OpenStax / LibreTexts /
///   MIT OCW open textbooks (CC-BY: math, physics, biology, CS, logic, ethics, philosophy).
/// - Stage 3 (zones `8..=14`): English Wikipedia (CC-BY-SA), CC-BY/CC0 arXiv & science essays,
///   and Project Gutenberg / Standard Ebooks classics (Euclid, Plato, Aristotle, Newton, Darwin,
///   Spinoza, Hume, Kant, Mill).
/// - SealedEvalZone15 (zone `15`): Held-out evaluation wing, strictly E4-isolated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CurriculumStage {
    Stage1PrimersLexicon = 1,
    Stage2SimpleWikiOpenTextbooks = 2,
    Stage3FullKnowledgeClassics = 3,
    SealedEvalZone15 = 15,
}

impl CurriculumStage {
    pub fn accepts_zone(self, zone: u8) -> bool {
        match self {
            Self::Stage1PrimersLexicon => zone <= 3,
            Self::Stage2SimpleWikiOpenTextbooks => (4..=7).contains(&zone),
            Self::Stage3FullKnowledgeClassics => (8..=14).contains(&zone),
            Self::SealedEvalZone15 => zone == SEALED_EVAL_ZONE,
        }
    }
}

/// Physical 3D shelf location inside the Library Wing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShelfAddress {
    pub zone: u8,
    pub aisle: u16,
    pub shelf: u8,
    pub slot: u8,
}

/// Source volume submitted for cold-slab packing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceVolume {
    pub volume_id: u32,
    pub title: String,
    pub license: CopyrightLicense,
    pub address: ShelfAddress,
    /// Representative full-work flag (kept separate in evaluation reporting per §3.6).
    pub representative_full_work: bool,
    /// Ordered pages of UTF-8 text (or glyph bytes).
    pub pages: Vec<String>,
}

/// Canonical E4 ASCII alphanumeric lowercased token stream.
pub fn normalize_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() {
            cur.push((b as char).to_ascii_lowercase());
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

fn hash_window(win: &[String]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for tok in win {
        for &b in tok.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Summary receipt from an E4 normalized 8-token overlap audit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct E4IsolationReceipt {
    pub open_volume_count: usize,
    pub zone15_volume_count: usize,
    pub open_windows_indexed: usize,
    pub zone15_windows_checked: usize,
    pub intersecting_windows: usize,
}

/// Strictly verifies **zero intersecting normalized 8-token windows** between all
/// open library wings (`zone < 15`) and the sealed held-out evaluation wing (`zone == 15`).
/// Indexes sealed Zone 15 windows in compact memory and streams all open-wing windows in
/// `O(single_volume)` RAM so 30–100+ MB corpora audit in milliseconds without RAM blowup,
/// checking exact 8-token sequences on hash match so FNV-1a64 collisions cannot spoof or falsely fail.
pub fn verify_e4_zone15_isolation(
    volumes: &[SourceVolume],
) -> Result<E4IsolationReceipt, GutenbergError> {
    let mut zone15_index: HashMap<u64, Vec<(u32, Vec<String>)>> = HashMap::new();
    let mut open_volume_count = 0usize;
    let mut zone15_volume_count = 0usize;
    let mut open_windows_indexed = 0usize;
    let mut zone15_windows_checked = 0usize;

    for vol in volumes {
        if vol.address.zone >= LIBRARY_ZONE_COUNT {
            return Err(GutenbergError::InvalidZone(vol.address.zone));
        }
        if vol.address.zone != SEALED_EVAL_ZONE {
            continue;
        }
        zone15_volume_count += 1;
        let full_text = vol.pages.join(" ");
        let toks = normalize_tokens(&full_text);
        if toks.len() >= E4_WINDOW_TOKENS {
            for win in toks.windows(E4_WINDOW_TOKENS) {
                zone15_windows_checked += 1;
                let h = hash_window(win);
                let entry = zone15_index.entry(h).or_default();
                if !entry.iter().any(|(_, w)| w.as_slice() == win) {
                    entry.push((vol.volume_id, win.to_vec()));
                }
            }
        }
    }

    for vol in volumes {
        if vol.address.zone == SEALED_EVAL_ZONE {
            continue;
        }
        open_volume_count += 1;
        let full_text = vol.pages.join(" ");
        let toks = normalize_tokens(&full_text);
        if toks.len() >= E4_WINDOW_TOKENS {
            for win in toks.windows(E4_WINDOW_TOKENS) {
                open_windows_indexed += 1;
                if !zone15_index.is_empty() {
                    let h = hash_window(win);
                    if let Some(bucket) = zone15_index.get(&h) {
                        for (zone15_vol_id, existing) in bucket {
                            if existing.as_slice() == win {
                                return Err(GutenbergError::E4WindowOverlap {
                                    open_volume_id: vol.volume_id,
                                    zone15_volume_id: *zone15_vol_id,
                                    window: win.to_vec(),
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(E4IsolationReceipt {
        open_volume_count,
        zone15_volume_count,
        open_windows_indexed,
        zone15_windows_checked,
        intersecting_windows: 0,
    })
}

// ============================================================================
// 2. Cold-Bank Multi-Volume Slab Packing & Power-Loss Durable Catalog
// ============================================================================

/// Lightweight RAM-resident directory entry for one physical library volume.
/// Keeps catalog overhead tiny (~64 B/volume -> 10,000 volumes take < 1 MB RAM).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VolumeDirectoryEntry {
    pub volume_id: u32,
    pub license: CopyrightLicense,
    pub address: ShelfAddress,
    pub representative_full_work: bool,
    pub slab_id: u32,
    pub byte_offset: u32,
    pub byte_len: u32,
    pub page_count: u16,
    /// FNV-1a64 commitment over all raw page bytes (`E_comp == 0` passive identity).
    pub content_hash: u64,
    /// Deterministic 8D harmonic glyph word for `ShelfBrick` / `WaveScroll` optical reads.
    pub glyph_word: i32,
}

/// Complete durable manifest for a packed 3D Gutenberg Library.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GutenbergCatalog {
    pub version: u16,
    pub total_slabs: u32,
    pub e4_receipt: E4IsolationReceipt,
    pub entries: Vec<VolumeDirectoryEntry>,
}

impl GutenbergCatalog {
    pub fn find(&self, volume_id: u32) -> Option<&VolumeDirectoryEntry> {
        self.entries
            .binary_search_by_key(&volume_id, |e| e.volume_id)
            .ok()
            .map(|idx| &self.entries[idx])
    }

    pub fn volume_count(&self) -> usize {
        self.entries.len()
    }

    /// Encode canonical little-endian checksummed binary manifest bytes (survives power loss; rejects bit flips).
    pub fn to_bytes(&self) -> Result<Vec<u8>, GutenbergError> {
        let mut body = Vec::with_capacity(48 + self.entries.len() * 38);
        body.extend_from_slice(&self.version.to_le_bytes());
        body.extend_from_slice(&self.total_slabs.to_le_bytes());
        body.extend_from_slice(&(self.e4_receipt.open_volume_count as u64).to_le_bytes());
        body.extend_from_slice(&(self.e4_receipt.zone15_volume_count as u64).to_le_bytes());
        body.extend_from_slice(&(self.e4_receipt.open_windows_indexed as u64).to_le_bytes());
        body.extend_from_slice(&(self.e4_receipt.zone15_windows_checked as u64).to_le_bytes());
        body.extend_from_slice(&(self.e4_receipt.intersecting_windows as u64).to_le_bytes());
        body.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for e in &self.entries {
            body.extend_from_slice(&e.volume_id.to_le_bytes());
            body.push(license_to_u8(e.license));
            body.push(e.address.zone);
            body.extend_from_slice(&e.address.aisle.to_le_bytes());
            body.push(e.address.shelf);
            body.push(e.address.slot);
            body.push(u8::from(e.representative_full_work));
            body.extend_from_slice(&e.slab_id.to_le_bytes());
            body.extend_from_slice(&e.byte_offset.to_le_bytes());
            body.extend_from_slice(&e.byte_len.to_le_bytes());
            body.extend_from_slice(&e.page_count.to_le_bytes());
            body.extend_from_slice(&e.content_hash.to_le_bytes());
            body.extend_from_slice(&e.glyph_word.to_le_bytes());
        }
        let csum = fnv1a64(&body);
        let mut out = Vec::with_capacity(18 + body.len());
        out.extend_from_slice(&MANIFEST_MAGIC);
        out.extend_from_slice(&PACK_VERSION.to_le_bytes());
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&csum.to_le_bytes());
        out.extend_from_slice(&body);
        Ok(out)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, GutenbergError> {
        if raw.len() < 18 {
            return Err(GutenbergError::CorruptPayload("truncated catalog header"));
        }
        if raw[0..4] != MANIFEST_MAGIC {
            return Err(GutenbergError::CorruptPayload("bad catalog magic"));
        }
        let ver = u16::from_le_bytes(raw[4..6].try_into().unwrap());
        if ver != PACK_VERSION {
            return Err(GutenbergError::CorruptPayload("unsupported catalog version"));
        }
        let body_len = u32::from_le_bytes(raw[6..10].try_into().unwrap()) as usize;
        let expected_csum = u64::from_le_bytes(raw[10..18].try_into().unwrap());
        if raw.len() != 18 + body_len {
            return Err(GutenbergError::CorruptPayload("catalog length mismatch"));
        }
        let body = &raw[18..];
        let actual_csum = fnv1a64(body);
        if actual_csum != expected_csum {
            return Err(GutenbergError::CorruptPayload("catalog checksum mismatch"));
        }
        if body.len() < 50 {
            return Err(GutenbergError::CorruptPayload("truncated catalog body"));
        }
        let version = u16::from_le_bytes(body[0..2].try_into().unwrap());
        let total_slabs = u32::from_le_bytes(body[2..6].try_into().unwrap());
        let open_volume_count = u64::from_le_bytes(body[6..14].try_into().unwrap()) as usize;
        let zone15_volume_count = u64::from_le_bytes(body[14..22].try_into().unwrap()) as usize;
        let open_windows_indexed = u64::from_le_bytes(body[22..30].try_into().unwrap()) as usize;
        let zone15_windows_checked = u64::from_le_bytes(body[30..38].try_into().unwrap()) as usize;
        let intersecting_windows = u64::from_le_bytes(body[38..46].try_into().unwrap()) as usize;
        let count = u32::from_le_bytes(body[46..50].try_into().unwrap()) as usize;
        const ENTRY_BYTES: usize = 37;
        if body.len() != 50 + count * ENTRY_BYTES {
            return Err(GutenbergError::CorruptPayload("catalog entry table size mismatch"));
        }
        let mut entries = Vec::with_capacity(count);
        let mut prev_id: Option<u32> = None;
        for idx in 0..count {
            let off = 50 + idx * ENTRY_BYTES;
            let e = &body[off..off + ENTRY_BYTES];
            let volume_id = u32::from_le_bytes(e[0..4].try_into().unwrap());
            if let Some(prev) = prev_id {
                if volume_id <= prev {
                    return Err(GutenbergError::CorruptPayload(
                        "catalog volume_ids must be strictly ascending",
                    ));
                }
            }
            prev_id = Some(volume_id);
            let license = license_from_u8(e[4])?;
            let zone = e[5];
            if zone >= LIBRARY_ZONE_COUNT {
                return Err(GutenbergError::InvalidZone(zone));
            }
            let aisle = u16::from_le_bytes(e[6..8].try_into().unwrap());
            let shelf = e[8];
            let slot = e[9];
            let representative_full_work = match e[10] {
                0 => false,
                1 => true,
                _ => return Err(GutenbergError::CorruptPayload("invalid bool in catalog entry")),
            };
            let slab_id = u32::from_le_bytes(e[11..15].try_into().unwrap());
            let byte_offset = u32::from_le_bytes(e[15..19].try_into().unwrap());
            let byte_len = u32::from_le_bytes(e[19..23].try_into().unwrap());
            let page_count = u16::from_le_bytes(e[23..25].try_into().unwrap());
            if slab_id >= total_slabs || page_count == 0 {
                return Err(GutenbergError::CorruptPayload(
                    "catalog entry slab_id or page_count out of bounds",
                ));
            }
            let end = byte_offset
                .checked_add(byte_len)
                .ok_or(GutenbergError::CorruptPayload("catalog byte slice overflow"))?;
            if byte_len == 0 || (end as usize) > FLASH_SLAB_MAX_BYTES {
                return Err(GutenbergError::CorruptPayload(
                    "catalog byte slice exceeds FlashSlab max",
                ));
            }
            let content_hash = u64::from_le_bytes(e[25..33].try_into().unwrap());
            let glyph_word = i32::from_le_bytes(e[33..37].try_into().unwrap());
            entries.push(VolumeDirectoryEntry {
                volume_id,
                license,
                address: ShelfAddress {
                    zone,
                    aisle,
                    shelf,
                    slot,
                },
                representative_full_work,
                slab_id,
                byte_offset,
                byte_len,
                page_count,
                content_hash,
                glyph_word,
            });
        }
        Ok(Self {
            version,
            total_slabs,
            e4_receipt: E4IsolationReceipt {
                open_volume_count,
                zone15_volume_count,
                open_windows_indexed,
                zone15_windows_checked,
                intersecting_windows,
            },
            entries,
        })
    }

    /// Power-loss safe atomic persistence: write `.tmp` -> `sync_data()` -> atomic rename.
    pub fn persist_atomic(&self, path: impl AsRef<Path>) -> Result<(), GutenbergError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("wcat.tmp");
        let bytes = self.to_bytes()?;
        {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(&bytes)?;
            f.sync_data()?;
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, GutenbergError> {
        let raw = fs::read(path)?;
        Self::from_bytes(&raw)
    }
}

fn license_to_u8(lic: CopyrightLicense) -> u8 {
    match lic {
        CopyrightLicense::PublicDomainGutenberg => 0,
        CopyrightLicense::Cc0Smithsonian => 1,
        CopyrightLicense::Cc0PolyHaven => 2,
        CopyrightLicense::Cc0Photo => 3,
        CopyrightLicense::SyntheticProcedural => 4,
        CopyrightLicense::Cc0 => 5,
        CopyrightLicense::CcBy => 6,
        CopyrightLicense::CcBySa => 7,
        CopyrightLicense::WordNetMit => 8,
        CopyrightLicense::RestrictedRejected => 255,
    }
}

fn license_from_u8(v: u8) -> Result<CopyrightLicense, GutenbergError> {
    match v {
        0 => Ok(CopyrightLicense::PublicDomainGutenberg),
        1 => Ok(CopyrightLicense::Cc0Smithsonian),
        2 => Ok(CopyrightLicense::Cc0PolyHaven),
        3 => Ok(CopyrightLicense::Cc0Photo),
        4 => Ok(CopyrightLicense::SyntheticProcedural),
        5 => Ok(CopyrightLicense::Cc0),
        6 => Ok(CopyrightLicense::CcBy),
        7 => Ok(CopyrightLicense::CcBySa),
        8 => Ok(CopyrightLicense::WordNetMit),
        _ => Err(GutenbergError::CorruptPayload("invalid license code")),
    }
}

fn encode_volume_record(pages: &[String]) -> (Vec<u8>, u64) {
    let mut buf = Vec::new();
    buf.extend_from_slice(&PACK_MAGIC);
    buf.extend_from_slice(&(pages.len() as u16).to_le_bytes());
    let mut hash_input = Vec::new();
    for page in pages {
        let pb = page.as_bytes();
        buf.extend_from_slice(&(pb.len() as u32).to_le_bytes());
        buf.extend_from_slice(pb);
        hash_input.extend_from_slice(&(pb.len() as u32).to_le_bytes());
        hash_input.extend_from_slice(pb);
    }
    let content_hash = fnv1a64(&hash_input);
    (buf, content_hash)
}

fn decode_volume_page(record: &[u8], page_idx: u16, volume_id: u32) -> Result<String, GutenbergError> {
    if record.len() < 6 || record[0..4] != PACK_MAGIC {
        return Err(GutenbergError::CorruptPayload("bad volume record magic"));
    }
    let page_count = u16::from_le_bytes(record[4..6].try_into().unwrap());
    if page_idx >= page_count {
        return Err(GutenbergError::PageOutOfRange {
            volume_id,
            page_idx,
            page_count,
        });
    }
    let mut cursor = 6usize;
    for idx in 0..page_count {
        if cursor + 4 > record.len() {
            return Err(GutenbergError::CorruptPayload("truncated page length"));
        }
        let len = u32::from_le_bytes(record[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        if cursor + len > record.len() {
            return Err(GutenbergError::CorruptPayload("truncated page body"));
        }
        if idx == page_idx {
            return String::from_utf8(record[cursor..cursor + len].to_vec())
                .map_err(|_| GutenbergError::CorruptPayload("non-utf8 page payload"));
        }
        cursor += len;
    }
    Err(GutenbergError::CorruptPayload("page cursor exhausted"))
}

/// Deterministic 8D packed harmonic glyph word (8 signed 4-bit nibbles matching Wrela `Body21__mix`).
pub fn content_hash_to_glyph8d(content_hash: u64) -> i32 {
    let mut packed = 0i32;
    for lane in 0..8 {
        let raw = ((content_hash >> (lane * 8)) & 0x0f) as i32;
        // Map into [-7, 7] with at least one nonzero harmonic
        let signed = (raw - 8).clamp(-7, 7);
        let val = if lane == 0 && signed == 0 { 3 } else { signed };
        packed |= (val & 0x0f) << (lane * 4);
    }
    packed
}

/// Pack verified open-license volumes into 64 KB–256 KB checksummed `FlashSlab`s on `cold_bank`.
/// Enforces:
/// 1. All volumes carry an open copyright license (`is_open_admitted`).
/// 2. Zero intersecting normalized 8-token windows between open wings (`0..14`) and sealed `Zone 15`.
/// 3. Strictly valid `FlashSlab` sizes (`64 KB..=256 KB`) with FNV-1a64 integrity checksums.
pub fn pack_library_to_cold_bank<B: SlabStorageBackend>(
    volumes: &[SourceVolume],
    store: &mut B,
    slab_target_bytes: usize,
) -> Result<GutenbergCatalog, GutenbergError> {
    let target = slab_target_bytes.clamp(FLASH_SLAB_MIN_BYTES, FLASH_SLAB_MAX_BYTES);
    let mut seen_ids = HashSet::with_capacity(volumes.len());
    for v in volumes {
        if !v.license.is_open_admitted() {
            return Err(GutenbergError::UnlicensedVolume {
                volume_id: v.volume_id,
                license: v.license,
            });
        }
        if v.address.zone >= LIBRARY_ZONE_COUNT {
            return Err(GutenbergError::InvalidZone(v.address.zone));
        }
        if v.pages.is_empty() {
            return Err(GutenbergError::EmptyVolume(v.volume_id));
        }
        if !seen_ids.insert(v.volume_id) {
            return Err(GutenbergError::DuplicateVolumeId(v.volume_id));
        }
    }

    let e4_receipt = verify_e4_zone15_isolation(volumes)?;

    let mut entries = Vec::with_capacity(volumes.len());
    let mut cur_slab_id: u32 = 0;
    let mut cur_buf: Vec<u8> = Vec::with_capacity(target);
    let mut cur_vols_in_slab: u32 = 0;

    let flush_slab =
        |slab_id: u32, vols_count: u32, buf: &mut Vec<u8>, store: &mut B| -> Result<(), GutenbergError> {
            if buf.is_empty() {
                return Ok(());
            }
            if buf.len() < FLASH_SLAB_MIN_BYTES {
                buf.resize(FLASH_SLAB_MIN_BYTES, 0);
            }
            let payload = std::mem::take(buf);
            let slab = FlashSlab::new(slab_id, vols_count.max(1), 1, payload)?;
            store.write_slab(&slab)?;
            Ok(())
        };

    for v in volumes {
        let (rec, content_hash) = encode_volume_record(&v.pages);
        if rec.len() > FLASH_SLAB_MAX_BYTES {
            return Err(GutenbergError::VolumeTooLarge {
                volume_id: v.volume_id,
                bytes: rec.len(),
                max_bytes: FLASH_SLAB_MAX_BYTES,
            });
        }
        if !cur_buf.is_empty() && cur_buf.len() + rec.len() > target {
            flush_slab(cur_slab_id, cur_vols_in_slab, &mut cur_buf, store)?;
            cur_slab_id += 1;
            cur_vols_in_slab = 0;
        }
        let byte_offset = cur_buf.len() as u32;
        let byte_len = rec.len() as u32;
        cur_buf.extend_from_slice(&rec);
        cur_vols_in_slab += 1;

        entries.push(VolumeDirectoryEntry {
            volume_id: v.volume_id,
            license: v.license,
            address: v.address,
            representative_full_work: v.representative_full_work,
            slab_id: cur_slab_id,
            byte_offset,
            byte_len,
            page_count: v.pages.len() as u16,
            content_hash,
            glyph_word: content_hash_to_glyph8d(content_hash),
        });
    }

    if !cur_buf.is_empty() {
        flush_slab(cur_slab_id, cur_vols_in_slab, &mut cur_buf, store)?;
        cur_slab_id += 1;
    }

    entries.sort_by_key(|e| e.volume_id);
    Ok(GutenbergCatalog {
        version: PACK_VERSION,
        total_slabs: cur_slab_id,
        e4_receipt,
        entries,
    })
}

/// Access policy governing sealed Zone 15 reads and active open-volume paging limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LibraryAccessPolicy {
    pub allow_sealed_zone15: bool,
    pub max_open_volumes: usize,
    pub ram_cap_bytes: usize,
}

impl Default for LibraryAccessPolicy {
    fn default() -> Self {
        Self {
            allow_sealed_zone15: false,
            max_open_volumes: 64,
            ram_cap_bytes: MOBILE_SAFARI_RAM_CAP_BYTES,
        }
    }
}

/// Lazy bounded-RAM library pager streaming cold pages from `cold_bank` within `<= 128 MB` RAM.
pub struct LibraryPager {
    catalog: GutenbergCatalog,
    policy: LibraryAccessPolicy,
    cache: BoundedLruSlabCache,
    open_volumes: HashSet<u32>,
    pub peak_resident_bytes: usize,
    pub slab_reads: u64,
    pub cache_hits: u64,
}

impl LibraryPager {
    pub fn new(
        catalog: GutenbergCatalog,
        policy: LibraryAccessPolicy,
    ) -> Result<Self, GutenbergError> {
        if policy.ram_cap_bytes > MOBILE_SAFARI_RAM_CAP_BYTES {
            return Err(GutenbergError::RamCapExceeded {
                requested: policy.ram_cap_bytes,
                cap: MOBILE_SAFARI_RAM_CAP_BYTES,
            });
        }
        Ok(Self {
            catalog,
            policy,
            cache: BoundedLruSlabCache::new(policy.ram_cap_bytes),
            open_volumes: HashSet::new(),
            peak_resident_bytes: 0,
            slab_reads: 0,
            cache_hits: 0,
        })
    }

    pub fn catalog(&self) -> &GutenbergCatalog {
        &self.catalog
    }

    pub fn resident_bytes(&self) -> usize {
        self.cache.resident_bytes()
    }

    pub fn open_volume_count(&self) -> usize {
        self.open_volumes.len()
    }

    pub fn open_volume(&mut self, volume_id: u32) -> Result<&VolumeDirectoryEntry, GutenbergError> {
        let entry = self
            .catalog
            .find(volume_id)
            .ok_or(GutenbergError::VolumeNotFound(volume_id))?;
        if entry.address.zone == SEALED_EVAL_ZONE && !self.policy.allow_sealed_zone15 {
            return Err(GutenbergError::SealedZoneDenied {
                volume_id,
                zone: entry.address.zone,
            });
        }
        if !self.open_volumes.contains(&volume_id) {
            if self.open_volumes.len() >= self.policy.max_open_volumes {
                return Err(GutenbergError::OpenVolumeLimitExceeded {
                    open_count: self.open_volumes.len(),
                    limit: self.policy.max_open_volumes,
                });
            }
            self.open_volumes.insert(volume_id);
        }
        Ok(entry)
    }

    pub fn close_volume(&mut self, volume_id: u32) {
        self.open_volumes.remove(&volume_id);
    }

    /// Stream one page of an open volume lazily from `cold_bank`, enforcing Zone 15 isolation,
    /// active RAM cap (`<= 128 MB`), and FNV-1a64 slab integrity.
    pub fn read_page<B: SlabStorageBackend>(
        &mut self,
        volume_id: u32,
        page_idx: u16,
        store: &B,
    ) -> Result<String, GutenbergError> {
        let entry = self.open_volume(volume_id)?.clone();
        let slab_id = entry.slab_id;
        let start = entry.byte_offset as usize;
        let end = start + entry.byte_len as usize;

        if let Some(slab) = self.cache.get(slab_id) {
            self.cache_hits += 1;
            if end > slab.payload.len() {
                return Err(GutenbergError::CorruptPayload("volume slice out of slab bounds"));
            }
            return decode_volume_page(&slab.payload[start..end], page_idx, volume_id);
        }

        let slab = store.read_slab(slab_id)?;
        self.slab_reads += 1;
        if end > slab.payload.len() {
            return Err(GutenbergError::CorruptPayload("volume slice out of slab bounds"));
        }
        let page = decode_volume_page(&slab.payload[start..end], page_idx, volume_id)?;
        self.cache.insert(slab);
        self.peak_resident_bytes = self.peak_resident_bytes.max(self.cache.resident_bytes());
        Ok(page)
    }
}

// ============================================================================
// 3. Compact 2D `WaveCanvas` Sparse WHT Slabs (~2–4 KB, `E_comp == 0`)
// ============================================================================

/// Category of a 2D `WaveCanvas` gallery slab (§3.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WaveCanvasKind {
    MuseumMatchedPhoto = 0,
    DistantWorldPhoto = 1,
    AbstractImpossible = 2,
    DrawableSlate = 3,
}

/// Passive `<= 4 KB` sparse 2D Walsh-Hadamard `WaveCanvas` slab (`E_comp == 0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveCanvasSlab {
    pub canvas_id: u32,
    pub kind: WaveCanvasKind,
    pub license: CopyrightLicense,
    pub matched_museum_artifact: Option<u32>,
    pub dim: usize,
    pub wht: WhtFormula,
}

impl WaveCanvasSlab {
    /// Fit a `dim x dim` (`dim` power of two, e.g. 16 or 32) integer luminance image into a
    /// `<= 4 KB` sparse 2D WHT slab (`max_terms <= 64`). Rejects unlicensed inputs fail-closed.
    pub fn fit_from_pixels(
        canvas_id: u32,
        kind: WaveCanvasKind,
        license: CopyrightLicense,
        matched_museum_artifact: Option<u32>,
        dim: usize,
        pixels: &[i32],
        max_terms: usize,
    ) -> Result<Self, GutenbergError> {
        if !license.is_open_admitted() {
            return Err(GutenbergError::UnlicensedVolume {
                volume_id: canvas_id,
                license,
            });
        }
        let wht = fit_wht_topk(pixels, dim, max_terms)
            .map_err(|_| GutenbergError::CorruptPayload("invalid 2D WHT canvas dimensions"))?;
        let slab = Self {
            canvas_id,
            kind,
            license,
            matched_museum_artifact,
            dim,
            wht,
        };
        let encoded = slab.to_bytes();
        if encoded.len() > WAVE_CANVAS_MAX_BYTES {
            return Err(GutenbergError::CanvasTooLarge {
                bytes: encoded.len(),
                max_bytes: WAVE_CANVAS_MAX_BYTES,
            });
        }
        Ok(slab)
    }

    /// Reconstruct exact integer pixel luminance grid from sparse 2D WHT coefficients.
    pub fn decode_pixels(&self) -> Vec<i32> {
        let n = self.dim;
        let mut out = vec![0i32; n * n];
        for r in 0..n {
            for c in 0..n {
                let mut acc = 0i64;
                for t in &self.wht.terms {
                    let s = wht_sign(t.u, r as u32) * wht_sign(t.v, c as u32);
                    acc += i64::from(t.coeff) * s;
                }
                out[r * n + c] = acc.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            }
        }
        out
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut body = Vec::with_capacity(32 + self.wht.terms.len() * 8);
        body.extend_from_slice(&self.canvas_id.to_le_bytes());
        body.push(self.kind as u8);
        body.push(license_to_u8(self.license));
        body.extend_from_slice(&(self.dim as u16).to_le_bytes());
        body.extend_from_slice(&self.matched_museum_artifact.unwrap_or(u32::MAX).to_le_bytes());
        body.extend_from_slice(&(self.wht.terms.len() as u16).to_le_bytes());
        for t in &self.wht.terms {
            body.extend_from_slice(&(t.u as u16).to_le_bytes());
            body.extend_from_slice(&(t.v as u16).to_le_bytes());
            body.extend_from_slice(&t.coeff.to_le_bytes());
        }
        let csum = fnv1a64(&body);
        let mut out = Vec::with_capacity(14 + body.len());
        out.extend_from_slice(&CANVAS_MAGIC);
        out.extend_from_slice(&(body.len() as u16).to_le_bytes());
        out.extend_from_slice(&csum.to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, GutenbergError> {
        if raw.len() < 14 || raw[0..4] != CANVAS_MAGIC {
            return Err(GutenbergError::CorruptPayload("bad WaveCanvas magic"));
        }
        let body_len = u16::from_le_bytes(raw[4..6].try_into().unwrap()) as usize;
        let expected_csum = u64::from_le_bytes(raw[6..14].try_into().unwrap());
        if raw.len() != 14 + body_len || body_len < 14 {
            return Err(GutenbergError::CorruptPayload("WaveCanvas length mismatch"));
        }
        let body = &raw[14..];
        if fnv1a64(body) != expected_csum {
            return Err(GutenbergError::CorruptPayload("WaveCanvas checksum mismatch"));
        }
        let canvas_id = u32::from_le_bytes(body[0..4].try_into().unwrap());
        let kind = match body[4] {
            0 => WaveCanvasKind::MuseumMatchedPhoto,
            1 => WaveCanvasKind::DistantWorldPhoto,
            2 => WaveCanvasKind::AbstractImpossible,
            3 => WaveCanvasKind::DrawableSlate,
            _ => return Err(GutenbergError::CorruptPayload("invalid WaveCanvas kind")),
        };
        let license = license_from_u8(body[5])
            .map_err(|_| GutenbergError::CorruptPayload("invalid WaveCanvas license"))?;
        let dim = u16::from_le_bytes(body[6..8].try_into().unwrap()) as usize;
        if dim == 0 || !dim.is_power_of_two() {
            return Err(GutenbergError::CorruptPayload("WaveCanvas dim must be power of two"));
        }
        let matched_raw = u32::from_le_bytes(body[8..12].try_into().unwrap());
        let matched_museum_artifact = (matched_raw != u32::MAX).then_some(matched_raw);
        let term_count = u16::from_le_bytes(body[12..14].try_into().unwrap()) as usize;
        if term_count > crate::formula_codec::MAX_WHT_TERMS {
            return Err(GutenbergError::CorruptPayload("WaveCanvas term count exceeds MAX_WHT_TERMS"));
        }
        if body.len() != 14 + term_count * 8 {
            return Err(GutenbergError::CorruptPayload("WaveCanvas term table truncated"));
        }
        let mut terms = Vec::with_capacity(term_count);
        for i in 0..term_count {
            let off = 14 + i * 8;
            let u = u16::from_le_bytes(body[off..off + 2].try_into().unwrap()) as u32;
            let v = u16::from_le_bytes(body[off + 2..off + 4].try_into().unwrap()) as u32;
            if (u as usize) >= dim || (v as usize) >= dim {
                return Err(GutenbergError::CorruptPayload("WaveCanvas term frequency out of bounds"));
            }
            let coeff = i32::from_le_bytes(body[off + 4..off + 8].try_into().unwrap());
            terms.push(WhtTerm { u, v, coeff });
        }
        Ok(Self {
            canvas_id,
            kind,
            license,
            matched_museum_artifact,
            dim,
            wht: WhtFormula {
                rows: dim,
                cols: dim,
                terms,
            },
        })
    }
}

// ============================================================================
// 4. Pure-Integer SHA-256 Pinning, 3-Stage Modern + Classic Curriculum
//    Manifest, Anti-Contamination Gate, and External Corpus Ingestor
// ============================================================================

const CURRICULUM_MAGIC: [u8; 4] = *b"WCUR";
const CURRICULUM_VERSION: u16 = 1;

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Streaming pure-integer FIPS 180-4 SHA-256 hasher (zero floats, O(1) RAM).
#[derive(Clone, Debug)]
pub struct Sha256Hasher {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress_block(h: &mut [u32; 8], chunk: &[u8]) {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let off = i * 4;
            *word = u32::from_be_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress_block(&mut self.h, &self.buf);
                self.buf_len = 0;
            }
        }
        for chunk in data.chunks_exact(64) {
            Self::compress_block(&mut self.h, chunk);
        }
        let rem = data.chunks_exact(64).remainder();
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    pub fn finalize_bytes(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            Self::compress_block(&mut self.h, &self.buf);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress_block(&mut self.h, &self.buf);

        let mut out = [0u8; 32];
        for (i, word) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    pub fn finalize_hex(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let digest = self.finalize_bytes();
        let mut s = String::with_capacity(64);
        for b in digest {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }
}

/// Pure-integer FIPS 180-4 SHA-256 digest (zero floats, zero external crate deps).
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256Hasher::new();
    h.update(data);
    h.finalize_bytes()
}

/// Streaming SHA-256 hex digest of a file on disk (`O(1)` RAM).
pub fn sha256_file_hex(path: &Path) -> Result<String, GutenbergError> {
    let mut reader = BufReader::with_capacity(256 * 1024, fs::File::open(path)?);
    let mut hasher = Sha256Hasher::new();
    let mut chunk = vec![0u8; 256 * 1024];
    loop {
        let n = reader.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        hasher.update(&chunk[..n]);
    }
    Ok(hasher.finalize_hex())
}

/// Lowercase 64-character hex SHA-256 string.
pub fn sha256_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = sha256_bytes(data);
    let mut s = String::with_capacity(64);
    for b in digest {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

/// Canonical SHA-256 over a volume's ordered page payload (independent of slab placement).
pub fn volume_pages_sha256_hex(pages: &[String]) -> String {
    let (rec, _) = encode_volume_record(pages);
    sha256_hex(&rec)
}

/// Prohibited benchmark / sealed-eval contamination substrings rejected fail-closed on open wings.
const PROHIBITED_BENCHMARK_MARKERS: [&str; 9] = [
    "arc-agi-3",
    "arc_agi_3",
    "arcagi3",
    "arc-agi-2",
    "arc_agi_2",
    "arcprize",
    "arc_prize",
    "arc-prize",
    "zone15_leak",
];

fn contains_prohibited_marker(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    for &marker in &PROHIBITED_BENCHMARK_MARKERS {
        if lower.contains(marker) {
            return Some(marker);
        }
    }
    None
}

/// Source volume with explicit staged curriculum metadata and optional cryptographic SHA-256 pin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CurriculumSourceVolume {
    pub volume: SourceVolume,
    pub stage: CurriculumStage,
    pub source_collection: String,
    pub source_url: String,
    /// Optional 64-hex SHA-256 pin over `encode_volume_record(&volume.pages)`.
    /// When `Some`, packing fails closed if computed SHA-256 differs.
    pub expected_sha256: Option<String>,
}

/// Durable SHA-256-pinned curriculum catalog record for one physical 3D library volume.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CurriculumVolumeManifestEntry {
    pub volume_id: u32,
    pub title: String,
    pub source_collection: String,
    pub source_url: String,
    pub license: CopyrightLicense,
    pub stage: CurriculumStage,
    pub address: ShelfAddress,
    pub representative_full_work: bool,
    pub page_count: u16,
    pub content_sha256: String,
    pub content_hash_fnv1a64: u64,
    pub glyph_word: i32,
}

/// Complete SHA-256-pinned 3-stage open-license curriculum manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CurriculumManifest {
    pub version: u16,
    pub entries: Vec<CurriculumVolumeManifestEntry>,
    pub e4_receipt: E4IsolationReceipt,
    pub manifest_sha256: String,
}

impl CurriculumManifest {
    pub fn find(&self, volume_id: u32) -> Option<&CurriculumVolumeManifestEntry> {
        self.entries
            .binary_search_by_key(&volume_id, |e| e.volume_id)
            .ok()
            .map(|idx| &self.entries[idx])
    }

    pub fn stage_count(&self, stage: CurriculumStage) -> usize {
        self.entries.iter().filter(|e| e.stage == stage).count()
    }

    fn compute_manifest_sha256(entries: &[CurriculumVolumeManifestEntry]) -> String {
        let mut buf = Vec::with_capacity(entries.len() * 128);
        for e in entries {
            buf.extend_from_slice(&e.volume_id.to_le_bytes());
            buf.push(license_to_u8(e.license));
            buf.push(e.stage as u8);
            buf.push(e.address.zone);
            buf.extend_from_slice(&e.address.aisle.to_le_bytes());
            buf.push(e.address.shelf);
            buf.push(e.address.slot);
            buf.push(u8::from(e.representative_full_work));
            buf.extend_from_slice(&e.page_count.to_le_bytes());
            buf.extend_from_slice(&e.content_hash_fnv1a64.to_le_bytes());
            buf.extend_from_slice(&e.glyph_word.to_le_bytes());
            buf.extend_from_slice(e.content_sha256.as_bytes());
            buf.push(0);
            buf.extend_from_slice(e.title.as_bytes());
            buf.push(0);
            buf.extend_from_slice(e.source_collection.as_bytes());
            buf.push(0);
            buf.extend_from_slice(e.source_url.as_bytes());
            buf.push(0);
        }
        sha256_hex(&buf)
    }

    /// Encode canonical checksummed binary curriculum manifest (power-loss durable, tamper-evident).
    pub fn to_bytes(&self) -> Result<Vec<u8>, GutenbergError> {
        let mut body = Vec::with_capacity(128 + self.entries.len() * 160);
        body.extend_from_slice(&self.version.to_le_bytes());
        body.extend_from_slice(&(self.e4_receipt.open_volume_count as u64).to_le_bytes());
        body.extend_from_slice(&(self.e4_receipt.zone15_volume_count as u64).to_le_bytes());
        body.extend_from_slice(&(self.e4_receipt.open_windows_indexed as u64).to_le_bytes());
        body.extend_from_slice(&(self.e4_receipt.zone15_windows_checked as u64).to_le_bytes());
        body.extend_from_slice(&(self.e4_receipt.intersecting_windows as u64).to_le_bytes());
        write_len_str(&mut body, &self.manifest_sha256)?;
        body.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for e in &self.entries {
            body.extend_from_slice(&e.volume_id.to_le_bytes());
            write_len_str(&mut body, &e.title)?;
            write_len_str(&mut body, &e.source_collection)?;
            write_len_str(&mut body, &e.source_url)?;
            body.push(license_to_u8(e.license));
            body.push(e.stage as u8);
            body.push(e.address.zone);
            body.extend_from_slice(&e.address.aisle.to_le_bytes());
            body.push(e.address.shelf);
            body.push(e.address.slot);
            body.push(u8::from(e.representative_full_work));
            body.extend_from_slice(&e.page_count.to_le_bytes());
            write_len_str(&mut body, &e.content_sha256)?;
            body.extend_from_slice(&e.content_hash_fnv1a64.to_le_bytes());
            body.extend_from_slice(&e.glyph_word.to_le_bytes());
        }
        let body_sha = sha256_bytes(&body);
        let mut out = Vec::with_capacity(42 + body.len());
        out.extend_from_slice(&CURRICULUM_MAGIC);
        out.extend_from_slice(&CURRICULUM_VERSION.to_le_bytes());
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body_sha);
        out.extend_from_slice(&body);
        Ok(out)
    }

    /// Decode and strictly verify SHA-256 envelope + manifest digest + license/stage invariants.
    pub fn from_bytes(raw: &[u8]) -> Result<Self, GutenbergError> {
        if raw.len() < 42 {
            return Err(GutenbergError::CorruptPayload("truncated curriculum manifest header"));
        }
        if raw[0..4] != CURRICULUM_MAGIC {
            return Err(GutenbergError::CorruptPayload("bad curriculum manifest magic"));
        }
        let ver = u16::from_le_bytes(raw[4..6].try_into().unwrap());
        if ver != CURRICULUM_VERSION {
            return Err(GutenbergError::CorruptPayload("unsupported curriculum manifest version"));
        }
        let body_len = u32::from_le_bytes(raw[6..10].try_into().unwrap()) as usize;
        let expected_sha = &raw[10..42];
        if raw.len() != 42 + body_len {
            return Err(GutenbergError::CorruptPayload("curriculum manifest length mismatch"));
        }
        let body = &raw[42..];
        if sha256_bytes(body) != expected_sha {
            return Err(GutenbergError::CorruptPayload("curriculum manifest SHA-256 mismatch"));
        }
        let mut cur = 0usize;
        let version = read_u16_le(body, &mut cur)?;
        let open_volume_count = read_u64_le(body, &mut cur)? as usize;
        let zone15_volume_count = read_u64_le(body, &mut cur)? as usize;
        let open_windows_indexed = read_u64_le(body, &mut cur)? as usize;
        let zone15_windows_checked = read_u64_le(body, &mut cur)? as usize;
        let intersecting_windows = read_u64_le(body, &mut cur)? as usize;
        let manifest_sha256 = read_len_str(body, &mut cur)?;
        let count = read_u32_le(body, &mut cur)? as usize;
        let mut entries = Vec::with_capacity(count);
        let mut prev_id: Option<u32> = None;
        for _ in 0..count {
            let volume_id = read_u32_le(body, &mut cur)?;
            if let Some(prev) = prev_id {
                if volume_id <= prev {
                    return Err(GutenbergError::CorruptPayload(
                        "curriculum volume_ids must be strictly ascending",
                    ));
                }
            }
            prev_id = Some(volume_id);
            let title = read_len_str(body, &mut cur)?;
            let source_collection = read_len_str(body, &mut cur)?;
            let source_url = read_len_str(body, &mut cur)?;
            let license = license_from_u8(read_u8(body, &mut cur)?)?;
            if !license.is_open_admitted() {
                return Err(GutenbergError::UnlicensedVolume { volume_id, license });
            }
            let stage = match read_u8(body, &mut cur)? {
                1 => CurriculumStage::Stage1PrimersLexicon,
                2 => CurriculumStage::Stage2SimpleWikiOpenTextbooks,
                3 => CurriculumStage::Stage3FullKnowledgeClassics,
                15 => CurriculumStage::SealedEvalZone15,
                _ => return Err(GutenbergError::CorruptPayload("invalid curriculum stage")),
            };
            let zone = read_u8(body, &mut cur)?;
            if !stage.accepts_zone(zone) {
                return Err(GutenbergError::InvalidStageZone {
                    volume_id,
                    stage,
                    zone,
                });
            }
            let aisle = read_u16_le(body, &mut cur)?;
            let shelf = read_u8(body, &mut cur)?;
            let slot = read_u8(body, &mut cur)?;
            let representative_full_work = match read_u8(body, &mut cur)? {
                0 => false,
                1 => true,
                _ => return Err(GutenbergError::CorruptPayload("invalid curriculum bool")),
            };
            let page_count = read_u16_le(body, &mut cur)?;
            let content_sha256 = read_len_str(body, &mut cur)?;
            if content_sha256.len() != 64 {
                return Err(GutenbergError::CorruptPayload("invalid content_sha256 length"));
            }
            let content_hash_fnv1a64 = read_u64_le(body, &mut cur)?;
            let glyph_word = read_i32_le(body, &mut cur)?;
            entries.push(CurriculumVolumeManifestEntry {
                volume_id,
                title,
                source_collection,
                source_url,
                license,
                stage,
                address: ShelfAddress {
                    zone,
                    aisle,
                    shelf,
                    slot,
                },
                representative_full_work,
                page_count,
                content_sha256,
                content_hash_fnv1a64,
                glyph_word,
            });
        }
        if cur != body.len() {
            return Err(GutenbergError::CorruptPayload("trailing bytes in curriculum manifest"));
        }
        let recomputed = Self::compute_manifest_sha256(&entries);
        if recomputed != manifest_sha256 {
            return Err(GutenbergError::CorruptPayload(
                "curriculum manifest internal SHA-256 mismatch",
            ));
        }
        Ok(Self {
            version,
            entries,
            e4_receipt: E4IsolationReceipt {
                open_volume_count,
                zone15_volume_count,
                open_windows_indexed,
                zone15_windows_checked,
                intersecting_windows,
            },
            manifest_sha256,
        })
    }

    pub fn persist_atomic(&self, path: impl AsRef<Path>) -> Result<(), GutenbergError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("wcur.tmp");
        let bytes = self.to_bytes()?;
        {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(&bytes)?;
            f.sync_data()?;
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, GutenbergError> {
        let raw = fs::read(path)?;
        Self::from_bytes(&raw)
    }

    /// Render a human-auditable JSON receipt (zero external JSON crate deps).
    pub fn to_audit_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!("  \"version\": {},\n", self.version));
        out.push_str(&format!("  \"manifest_sha256\": \"{}\",\n", self.manifest_sha256));
        out.push_str(&format!(
            "  \"e4_receipt\": {{\"open_volume_count\": {}, \"zone15_volume_count\": {}, \"open_windows_indexed\": {}, \"zone15_windows_checked\": {}, \"intersecting_windows\": {}}},\n",
            self.e4_receipt.open_volume_count,
            self.e4_receipt.zone15_volume_count,
            self.e4_receipt.open_windows_indexed,
            self.e4_receipt.zone15_windows_checked,
            self.e4_receipt.intersecting_windows
        ));
        out.push_str("  \"entries\": [\n");
        for (i, e) in self.entries.iter().enumerate() {
            let comma = if i + 1 < self.entries.len() { "," } else { "" };
            out.push_str(&format!(
                "    {{\"volume_id\": {}, \"stage\": {}, \"zone\": {}, \"license\": \"{}\", \"title\": \"{}\", \"source_collection\": \"{}\", \"source_url\": \"{}\", \"page_count\": {}, \"content_sha256\": \"{}\"}}{}\n",
                e.volume_id,
                e.stage as u8,
                e.address.zone,
                e.license.spdx_id(),
                json_escape(&e.title),
                json_escape(&e.source_collection),
                json_escape(&e.source_url),
                e.page_count,
                e.content_sha256,
                comma
            ));
        }
        out.push_str("  ]\n}\n");
        out
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn write_len_str(buf: &mut Vec<u8>, s: &str) -> Result<(), GutenbergError> {
    let bytes = s.as_bytes();
    let len = u16::try_from(bytes.len())
        .map_err(|_| GutenbergError::CorruptPayload("curriculum manifest string exceeds u16"))?;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(bytes);
    Ok(())
}

fn read_u8(buf: &[u8], cur: &mut usize) -> Result<u8, GutenbergError> {
    if *cur + 1 > buf.len() {
        return Err(GutenbergError::CorruptPayload("unexpected eof reading u8"));
    }
    let v = buf[*cur];
    *cur += 1;
    Ok(v)
}

fn read_u16_le(buf: &[u8], cur: &mut usize) -> Result<u16, GutenbergError> {
    if *cur + 2 > buf.len() {
        return Err(GutenbergError::CorruptPayload("unexpected eof reading u16"));
    }
    let v = u16::from_le_bytes(buf[*cur..*cur + 2].try_into().unwrap());
    *cur += 2;
    Ok(v)
}

fn read_u32_le(buf: &[u8], cur: &mut usize) -> Result<u32, GutenbergError> {
    if *cur + 4 > buf.len() {
        return Err(GutenbergError::CorruptPayload("unexpected eof reading u32"));
    }
    let v = u32::from_le_bytes(buf[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

fn read_i32_le(buf: &[u8], cur: &mut usize) -> Result<i32, GutenbergError> {
    if *cur + 4 > buf.len() {
        return Err(GutenbergError::CorruptPayload("unexpected eof reading i32"));
    }
    let v = i32::from_le_bytes(buf[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

fn read_u64_le(buf: &[u8], cur: &mut usize) -> Result<u64, GutenbergError> {
    if *cur + 8 > buf.len() {
        return Err(GutenbergError::CorruptPayload("unexpected eof reading u64"));
    }
    let v = u64::from_le_bytes(buf[*cur..*cur + 8].try_into().unwrap());
    *cur += 8;
    Ok(v)
}

fn read_len_str(buf: &[u8], cur: &mut usize) -> Result<String, GutenbergError> {
    let len = read_u16_le(buf, cur)? as usize;
    if *cur + len > buf.len() {
        return Err(GutenbergError::CorruptPayload("unexpected eof reading string"));
    }
    let s = String::from_utf8(buf[*cur..*cur + len].to_vec())
        .map_err(|_| GutenbergError::CorruptPayload("invalid utf-8 in curriculum manifest"))?;
    *cur += len;
    Ok(s)
}

/// Fail-closed audit of a staged curriculum volume:
/// 1. Open copyright license required (`is_open_admitted()`).
/// 2. Stage matches physical shelf zone (`Stage 1: 0..=3`, `Stage 2: 4..=7`, `Stage 3: 8..=14`, `Sealed: 15`).
/// 3. Strictly rejects ARC-AGI-3 / sealed-eval contamination markers in metadata or text on open wings.
/// 4. Enforces cryptographic SHA-256 pin when supplied.
pub fn verify_curriculum_entry_safety(item: &CurriculumSourceVolume) -> Result<String, GutenbergError> {
    let v = &item.volume;
    if !v.license.is_open_admitted() {
        return Err(GutenbergError::UnlicensedVolume {
            volume_id: v.volume_id,
            license: v.license,
        });
    }
    if v.address.zone >= LIBRARY_ZONE_COUNT {
        return Err(GutenbergError::InvalidZone(v.address.zone));
    }
    if !item.stage.accepts_zone(v.address.zone) {
        return Err(GutenbergError::InvalidStageZone {
            volume_id: v.volume_id,
            stage: item.stage,
            zone: v.address.zone,
        });
    }
    if v.pages.is_empty() {
        return Err(GutenbergError::EmptyVolume(v.volume_id));
    }
    if item.source_collection.trim().is_empty() || item.source_url.trim().is_empty() {
        return Err(GutenbergError::ProhibitedBenchmarkSource {
            volume_id: v.volume_id,
            reason: "missing provenance source_collection or source_url".to_string(),
        });
    }
    if v.address.zone != SEALED_EVAL_ZONE {
        for (field, text) in [
            ("title", v.title.as_str()),
            ("source_collection", item.source_collection.as_str()),
            ("source_url", item.source_url.as_str()),
        ] {
            if let Some(marker) = contains_prohibited_marker(text) {
                return Err(GutenbergError::ProhibitedBenchmarkSource {
                    volume_id: v.volume_id,
                    reason: format!("prohibited marker '{marker}' in {field}"),
                });
            }
        }
        for (p_idx, page) in v.pages.iter().enumerate() {
            if let Some(marker) = contains_prohibited_marker(page) {
                return Err(GutenbergError::ProhibitedBenchmarkSource {
                    volume_id: v.volume_id,
                    reason: format!("prohibited marker '{marker}' on page {p_idx}"),
                });
            }
        }
    }
    let actual_sha = volume_pages_sha256_hex(&v.pages);
    if let Some(ref expected) = item.expected_sha256 {
        let exp_norm = expected.trim().to_ascii_lowercase();
        if exp_norm.len() != 64 || exp_norm != actual_sha {
            return Err(GutenbergError::Sha256PinMismatch {
                volume_id: v.volume_id,
                expected: exp_norm,
                actual: actual_sha,
            });
        }
    }
    Ok(actual_sha)
}

/// Pack a staged open-license modern + classic curriculum into cold `FlashSlab`s, returning BOTH
/// the bounded-RAM `GutenbergCatalog` AND the SHA-256-pinned `CurriculumManifest`.
pub fn pack_curriculum_to_cold_bank<B: SlabStorageBackend>(
    items: &[CurriculumSourceVolume],
    store: &mut B,
    slab_target_bytes: usize,
) -> Result<(GutenbergCatalog, CurriculumManifest), GutenbergError> {
    let mut shas = Vec::with_capacity(items.len());
    let mut raw_vols = Vec::with_capacity(items.len());
    for item in items {
        let sha = verify_curriculum_entry_safety(item)?;
        shas.push(sha);
        raw_vols.push(item.volume.clone());
    }

    let catalog = pack_library_to_cold_bank(&raw_vols, store, slab_target_bytes)?;

    let mut entries = Vec::with_capacity(items.len());
    for (item, content_sha256) in items.iter().zip(shas.into_iter()) {
        let cat_entry = catalog
            .find(item.volume.volume_id)
            .ok_or(GutenbergError::VolumeNotFound(item.volume.volume_id))?;
        entries.push(CurriculumVolumeManifestEntry {
            volume_id: item.volume.volume_id,
            title: item.volume.title.clone(),
            source_collection: item.source_collection.clone(),
            source_url: item.source_url.clone(),
            license: item.volume.license,
            stage: item.stage,
            address: item.volume.address,
            representative_full_work: item.volume.representative_full_work,
            page_count: cat_entry.page_count,
            content_sha256,
            content_hash_fnv1a64: cat_entry.content_hash,
            glyph_word: cat_entry.glyph_word,
        });
    }
    entries.sort_by_key(|e| e.volume_id);
    let manifest_sha256 = CurriculumManifest::compute_manifest_sha256(&entries);
    let manifest = CurriculumManifest {
        version: CURRICULUM_VERSION,
        entries,
        e4_receipt: catalog.e4_receipt.clone(),
        manifest_sha256,
    };
    Ok((catalog, manifest))
}

/// Built-in offline license-clean 3-stage modern + classic starter corpus (`15` volumes):
/// - **Stage 1 (`zones 0..=3`)**: Modern conversational primers, Wiktionary/WordNet lexicon &
///   morphology, Socratic questioning primer, and the physical **3D Chess Rulebook `WaveScroll`**
///   (rules stored purely as readable text pages, zero hardcoded chess engine!).
/// - **Stage 2 (`zones 4..=7`)**: Simple English Wikipedia watershed/optics + OpenStax algebra &
///   conservation + LibreTexts mechanics/acoustics + MIT OCW logic & scientific inquiry.
/// - **Stage 3 (`zones 8..=14`)**: English Wikipedia thermodynamics/information theory + CC-BY
///   arXiv embodied agency essay + Project Gutenberg classics (Euclid, Plato, Newton, Darwin,
///   Aristotle, Spinoza, Hume, Kant, Mill).
/// - **Sealed Zone 15 (`zone 15`)**: Disjoint held-out evaluation volume (`0` shared 8-token windows).
pub fn starter_curriculum_corpus() -> Vec<CurriculumSourceVolume> {
    vec![
        // --- Stage 1: Modern Conversational Primers, Wiktionary/WordNet & Physical Chess Rulebook ---
        CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: 0,
                title: "Modern Conversational Primer and Grounded Vocabulary".into(),
                license: CopyrightLicense::WordNetMit,
                address: ShelfAddress { zone: 0, aisle: 0, shelf: 0, slot: 0 },
                representative_full_work: false,
                pages: vec![
                    "Colors name reflected light bands: red glows warm, blue cools toward sky, green marks living foliage. Shapes name boundary geometry: a cube holds six flat square faces, a sphere curves evenly around its center, a prism meets along sharp triangular edges.".into(),
                    "Materials name physical texture and response: wood grows in fibrous rings and floats lightly, stone resists compression and muffles sound across walls, glass transmits clear light while reflecting bright highlights.".into(),
                    "Spatial relations anchor shared attention: near means within reach, far attenuates speech by inverse square distance, behind a stone partition blocks direct sightlines while a doorway opens clear observation.".into(),
                ],
            },
            stage: CurriculumStage::Stage1PrimersLexicon,
            source_collection: "WordNet-MIT".into(),
            source_url: "https://wordnet.princeton.edu/license-and-commercial-use".into(),
            expected_sha256: None,
        },
        CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: 1,
                title: "Modern English Morphology and Core Lexicon".into(),
                license: CopyrightLicense::CcBySa,
                address: ShelfAddress { zone: 1, aisle: 0, shelf: 0, slot: 1 },
                representative_full_work: false,
                pages: vec![
                    "English words combine stable roots with productive prefixes and suffixes. Prefix un reverses a quality as in unseen or unbroken; prefix re marks repetition as in rebuild, reread, and recall.".into(),
                    "Suffixes shift grammatical role predictably: adding s forms regular plurals such as stones, scrolls, and shelves; adding ed marks completed past action such as walked, measured, and observed; adding er names an agent or instrument such as observer, builder, and reader.".into(),
                    "Questions invite evidence rather than guessing: who acted, what changed, where did the wave travel, why did the claim fail verification, and how can two witnesses check the shelf directly.".into(),
                ],
            },
            stage: CurriculumStage::Stage1PrimersLexicon,
            source_collection: "Wiktionary-CC-BY-SA".into(),
            source_url: "https://en.wiktionary.org/wiki/Wiktionary:Text_of_Creative_Commons_Attribution-ShareAlike_4.0_International_License".into(),
            expected_sha256: None,
        },
        CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: 2,
                title: "Physical 3D Chess Rulebook WaveScroll Primer".into(),
                license: CopyrightLicense::Cc0,
                address: ShelfAddress { zone: 0, aisle: 0, shelf: 1, slot: 2 },
                representative_full_work: false,
                pages: vec![
                    "The physical chessboard has sixty four alternating squares arranged in eight files a through h and eight ranks one through eight. Thirty two carved wooden pieces begin on the board: sixteen light pieces on ranks one and two, and sixteen dark pieces on ranks seven and eight, with zero pieces in the capture tray.".into(),
                    "Rook moves horizontally or vertically along unobstructed ranks and files. Bishop glides diagonally along unobstructed squares of one color. Queen combines rook and bishop lines. King steps one square in any direction and never enters attack.".into(),
                    "Knight leaps in an L shape of two squares along one axis and one square perpendicular, jumping over intervening pieces. Pawn advances forward one square into an empty square, may advance two squares on its opening step, and captures one square diagonally forward.".into(),
                    "When a piece lands on an opponent square, the displaced piece moves physically into the capture tray so total pieces on board plus tray always equal thirty two. Players alternate turns; trapping the opponent king under inescapable attack achieves checkmate.".into(),
                ],
            },
            stage: CurriculumStage::Stage1PrimersLexicon,
            source_collection: "WrelaChessPrimer-CC0".into(),
            source_url: "https://creativecommons.org/publicdomain/zero/1.0/".into(),
            expected_sha256: None,
        },
        CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: 3,
                title: "Socratic Inquiry and Honest Uncertainty Primer".into(),
                license: CopyrightLicense::WordNetMit,
                address: ShelfAddress { zone: 2, aisle: 0, shelf: 0, slot: 3 },
                representative_full_work: false,
                pages: vec![
                    "An honest witness distinguishes direct sight from unverified rumor. When private memory holds no confirming observation, stating uncertainty or walking to inspect the shelf beats fabricating a confident claim.".into(),
                    "When a peer utters a claim contradicting witnessed physical measurements, a Socratic question asks which square, shelf, or instrument supports that assertion so both observers can test reality together.".into(),
                ],
            },
            stage: CurriculumStage::Stage1PrimersLexicon,
            source_collection: "WordNet-MIT".into(),
            source_url: "https://wordnet.princeton.edu/license-and-commercial-use".into(),
            expected_sha256: None,
        },
        // --- Stage 2: Simple Wikipedia (CC-BY-SA) + OpenStax / LibreTexts / MIT OCW (CC-BY) ---
        CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: 4,
                title: "Simple English Watersheds, Rivers, and Light Optics".into(),
                license: CopyrightLicense::CcBySa,
                address: ShelfAddress { zone: 4, aisle: 0, shelf: 0, slot: 0 },
                representative_full_work: false,
                pages: vec![
                    "A watershed collects rain across high ridges and channels surface runoff downhill into streams and rivers. When a log or earthen berm blocks a side channel, pooled water stagnates and darkens with plant tannins until a breach restores flow.".into(),
                    "Light travels in straight rays through clear air and bends at the water surface by Snell refraction. Deeper water absorbs red wavelengths faster than blue green light according to Beer Lambert attenuation, revealing submerged river cobbles in shallow clear reaches.".into(),
                ],
            },
            stage: CurriculumStage::Stage2SimpleWikiOpenTextbooks,
            source_collection: "SimpleWikipedia-CC-BY-SA".into(),
            source_url: "https://simple.wikipedia.org/wiki/Wikipedia:Text_of_the_Creative_Commons_Attribution-ShareAlike_4.0_International_License".into(),
            expected_sha256: None,
        },
        CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: 5,
                title: "OpenStax Elementary Algebra and Integer Conservation Laws".into(),
                license: CopyrightLicense::CcBy,
                address: ShelfAddress { zone: 5, aisle: 0, shelf: 0, slot: 1 },
                representative_full_work: false,
                pages: vec![
                    "An exact integer ledger tracks nonnegative balances across disjoint accounts. Whenever an amount transfers by subtracting t from a source account and adding the same t to a destination account, the total sum remains invariant across every step.".into(),
                    "Modular arithmetic, greatest common divisors, and fixed point scaling represent ratios cleanly with integers alone, avoiding rounding drift across hardware architectures.".into(),
                ],
            },
            stage: CurriculumStage::Stage2SimpleWikiOpenTextbooks,
            source_collection: "OpenStax-CC-BY".into(),
            source_url: "https://openstax.org/license".into(),
            expected_sha256: None,
        },
        CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: 6,
                title: "LibreTexts Classical Mechanics, Energy, and Room Acoustics".into(),
                license: CopyrightLicense::CcBy,
                address: ShelfAddress { zone: 6, aisle: 0, shelf: 0, slot: 2 },
                representative_full_work: false,
                pages: vec![
                    "Every physical action converts stored metabolic or mechanical energy into kinetic work, thermal dissipation, or radiated acoustic waves. Without sufficient available energy, an actuator cannot emit a pulse or displace a heavy mass.".into(),
                    "Sound intensity in open air decays inversely with squared distance from the source, and solid masonry partitions attenuate transmitted pressure waves while soundproof barriers reduce transmission to zero.".into(),
                ],
            },
            stage: CurriculumStage::Stage2SimpleWikiOpenTextbooks,
            source_collection: "LibreTexts-CC-BY".into(),
            source_url: "https://libretexts.org/licensing".into(),
            expected_sha256: None,
        },
        CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: 7,
                title: "MIT OCW Logic, Algorithms, and Experimental Method".into(),
                license: CopyrightLicense::CcBy,
                address: ShelfAddress { zone: 7, aisle: 0, shelf: 0, slot: 3 },
                representative_full_work: false,
                pages: vec![
                    "Scientific inference compares competing hypotheses against controlled interventions. When two hypotheses agree on passive history, a targeted experiment whose expected value of information exceeds its energy cost separates truth from coincidence.".into(),
                    "Counterexamples refute overly broad conjectures immediately; keeping both compact programs and falsifying examples prevents blind overgeneralization during planning and search.".into(),
                ],
            },
            stage: CurriculumStage::Stage2SimpleWikiOpenTextbooks,
            source_collection: "MIT-OCW-CC-BY".into(),
            source_url: "https://ocw.mit.edu/terms/".into(),
            expected_sha256: None,
        },
        // --- Stage 3: English Wikipedia + CC-BY arXiv + Project Gutenberg Classics ---
        CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: 8,
                title: "English Wikipedia Thermodynamics and Information Accounting".into(),
                license: CopyrightLicense::CcBySa,
                address: ShelfAddress { zone: 8, aisle: 0, shelf: 0, slot: 0 },
                representative_full_work: false,
                pages: vec![
                    "Conservation of energy and entropy production govern closed physical systems: passive durable media such as carved stone or ink scrolls retain information with zero continuous power once written, whereas active measurement and erasure expend finite work.".into(),
                    "Minimum description length balances hypothesis brevity against prediction error, rewarding compact structural laws that compress diverse observations without memorizing raw noise.".into(),
                ],
            },
            stage: CurriculumStage::Stage3FullKnowledgeClassics,
            source_collection: "EnglishWikipedia-CC-BY-SA".into(),
            source_url: "https://en.wikipedia.org/wiki/Wikipedia:Text_of_the_Creative_Commons_Attribution-ShareAlike_4.0_International_License".into(),
            expected_sha256: None,
        },
        CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: 9,
                title: "Open Science Treatise on Embodied Agency and Causal Grounding".into(),
                license: CopyrightLicense::CcBy,
                address: ShelfAddress { zone: 9, aisle: 0, shelf: 0, slot: 1 },
                representative_full_work: false,
                pages: vec![
                    "An agent separated from external reality by a strict Markov blanket perceives only local sensory arrivals and acts only through paid motor channels. Grounded concepts emerge when recurrent perception binds acoustic tokens to invariant physical affordances.".into(),
                    "Sleep consolidation replays high surprise trajectories and compresses verified deliberate plans into fast recurrent habits, allowing low cost single tick reactions on routine situations while reserving deep tree search for genuinely novel edges.".into(),
                ],
            },
            stage: CurriculumStage::Stage3FullKnowledgeClassics,
            source_collection: "arXiv-CC-BY".into(),
            source_url: "https://creativecommons.org/licenses/by/4.0/".into(),
            expected_sha256: None,
        },
        CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: 10,
                title: "Euclid: Elements Book I Foundations (Public Domain)".into(),
                license: CopyrightLicense::PublicDomainGutenberg,
                address: ShelfAddress { zone: 10, aisle: 0, shelf: 0, slot: 0 },
                representative_full_work: true,
                pages: vec![
                    "A point is that which has no part. A line is breadthless length. The extremities of a line are points. A straight line lies evenly with the points on itself.".into(),
                    "Things which are equal to the same thing are also equal to one another. If equals be added to equals, the wholes are equal. The whole is greater than the part.".into(),
                ],
            },
            stage: CurriculumStage::Stage3FullKnowledgeClassics,
            source_collection: "ProjectGutenberg".into(),
            source_url: "https://www.gutenberg.org/ebooks/21076".into(),
            expected_sha256: None,
        },
        CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: 11,
                title: "Plato: Meno and Socratic Geometry Dialogue (Public Domain)".into(),
                license: CopyrightLicense::PublicDomainGutenberg,
                address: ShelfAddress { zone: 11, aisle: 0, shelf: 0, slot: 1 },
                representative_full_work: true,
                pages: vec![
                    "Doubling the side of a two foot square yields an area of sixteen rather than eight; recognizing perplexity clears away false certainty so inquiry can discover the square built upon the diagonal.".into(),
                    "True dialogue tests definitions through concrete examples and counterexamples until reason binds right opinion with an explanatory account.".into(),
                ],
            },
            stage: CurriculumStage::Stage3FullKnowledgeClassics,
            source_collection: "ProjectGutenberg".into(),
            source_url: "https://www.gutenberg.org/ebooks/1643".into(),
            expected_sha256: None,
        },
        CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: 12,
                title: "Newton Principia and Darwin Origin Excerpts (Public Domain)".into(),
                license: CopyrightLicense::PublicDomainGutenberg,
                address: ShelfAddress { zone: 12, aisle: 0, shelf: 0, slot: 2 },
                representative_full_work: true,
                pages: vec![
                    "Every body perseveres in its state of rest or uniform straight motion unless compelled to change that state by impressed forces; to every action there is always opposed an equal reaction.".into(),
                    "Natural variation coupled with differential survival across local habitats gradually adapts flora and fauna to watershed moisture, sunlight, and soil fertility.".into(),
                ],
            },
            stage: CurriculumStage::Stage3FullKnowledgeClassics,
            source_collection: "ProjectGutenberg".into(),
            source_url: "https://www.gutenberg.org/ebooks/28233".into(),
            expected_sha256: None,
        },
        CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: 13,
                title: "Classical Ethics: Aristotle, Spinoza, Hume, Kant, and Mill (Public Domain)".into(),
                license: CopyrightLicense::PublicDomainGutenberg,
                address: ShelfAddress { zone: 13, aisle: 0, shelf: 0, slot: 3 },
                representative_full_work: true,
                pages: vec![
                    "Aristotle locates practical wisdom in habitual balance informed by lived discernment; Spinoza examines clear causes over reactive passion; Hume separates custom from deductive necessity and warns against unexamined inference.".into(),
                    "Kant tests maxims for universal consistency and respect for rational agency; Mill defends open inquiry and evidence against dogmatic mob conformity.".into(),
                ],
            },
            stage: CurriculumStage::Stage3FullKnowledgeClassics,
            source_collection: "ProjectGutenberg".into(),
            source_url: "https://www.gutenberg.org/ebooks/8438".into(),
            expected_sha256: None,
        },
        // --- Sealed Evaluation Wing (Zone 15, strictly E4 disjoint from all open wings 0..14!) ---
        CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: 1500,
                title: "Sealed Zone 15 Held-Out Evaluation Codex".into(),
                license: CopyrightLicense::Cc0,
                address: ShelfAddress { zone: SEALED_EVAL_ZONE, aisle: 0, shelf: 0, slot: 0 },
                representative_full_work: true,
                pages: vec![
                    "Quartzite pendulum oscillation calibrated under vacuum chamber telemetry confirms zero unmodeled drift across nocturnal meridian crossings.".into(),
                    "Silicate glaze vitrification within kiln chamber twelve stabilizes cobalt pigment lattice under cyclic furnace cooling.".into(),
                ],
            },
            stage: CurriculumStage::SealedEvalZone15,
            source_collection: "WrelaSealedEval-CC0".into(),
            source_url: "https://creativecommons.org/publicdomain/zero/1.0/".into(),
            expected_sha256: None,
        },
    ]
}

/// External corpus source descriptor for real online-fetch or local-cache ingestion
/// (raw downloads live strictly outside git, e.g. `.wrela-assets/library_cache/`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalCorpusSpec {
    pub volume_id: u32,
    pub title: String,
    pub source_collection: String,
    pub source_url: String,
    /// Optional local file path (used for `--offline` cached ingestion without network).
    pub local_file: Option<std::path::PathBuf>,
    pub license: CopyrightLicense,
    pub stage: CurriculumStage,
    pub address: ShelfAddress,
    pub representative_full_work: bool,
    /// Optional 64-hex SHA-256 pin over the raw downloaded/cached UTF-8 file bytes.
    pub expected_raw_sha256: Option<String>,
    /// Maximum UTF-8 bytes per library page (clamped to `[256, 4096]`).
    pub max_page_bytes: usize,
}

/// Split UTF-8 text deterministically on whitespace/char boundaries into non-empty bounded pages.
pub fn paginate_utf8_text(text: &str, max_page_bytes: usize) -> Vec<String> {
    let limit = max_page_bytes.clamp(256, 4096);
    let mut pages = Vec::new();
    let mut cur = String::new();
    for word in text.split_whitespace() {
        let extra = if cur.is_empty() { word.len() } else { word.len() + 1 };
        if !cur.is_empty() && cur.len() + extra > limit {
            pages.push(std::mem::take(&mut cur));
        }
        if word.len() > limit {
            let mut slice = word;
            while !slice.is_empty() {
                let mut cut = slice.len().min(limit);
                while cut > 0 && !slice.is_char_boundary(cut) {
                    cut -= 1;
                }
                if cut == 0 {
                    break;
                }
                if !cur.is_empty() {
                    pages.push(std::mem::take(&mut cur));
                }
                pages.push(slice[..cut].to_string());
                slice = &slice[cut..];
            }
        } else {
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(word);
        }
    }
    if !cur.is_empty() {
        pages.push(cur);
    }
    pages
}

/// Fetch an external open-license UTF-8 text source into `cache_dir` (strictly outside git),
/// verifying `expected_raw_sha256` fail-closed before admitting any bytes.
/// If `spec.local_file` is `Some`, reads directly from that local cached file (100% offline!).
/// Otherwise checks `cache_dir/vol_{volume_id}.txt` and fetches via `curl -fsSL` if not cached.
pub fn fetch_and_cache_external_source(
    spec: &ExternalCorpusSpec,
    cache_dir: &Path,
) -> Result<(String, String), GutenbergError> {
    if !spec.license.is_open_admitted() {
        return Err(GutenbergError::UnlicensedVolume {
            volume_id: spec.volume_id,
            license: spec.license,
        });
    }
    let raw_bytes = if let Some(ref local) = spec.local_file {
        fs::read(local)?
    } else {
        fs::create_dir_all(cache_dir)?;
        let cached_path = cache_dir.join(format!("vol_{:05}.txt", spec.volume_id));
        if !cached_path.exists() {
            let tmp_path = cache_dir.join(format!("vol_{:05}.txt.tmp", spec.volume_id));
            let status = std::process::Command::new("curl")
                .args([
                    "-fsSL",
                    "--max-time",
                    "30",
                    "-o",
                    tmp_path.to_str().unwrap_or(""),
                    &spec.source_url,
                ])
                .status()
                .map_err(|e| GutenbergError::ExternalFetchFailed {
                    source_url: spec.source_url.clone(),
                    reason: format!("failed to spawn curl: {e}"),
                })?;
            if !status.success() {
                let _ = fs::remove_file(&tmp_path);
                return Err(GutenbergError::ExternalFetchFailed {
                    source_url: spec.source_url.clone(),
                    reason: format!("curl exited with status {status}"),
                });
            }
            fs::rename(&tmp_path, &cached_path)?;
        }
        fs::read(&cached_path)?
    };

    let raw_sha = sha256_hex(&raw_bytes);
    if let Some(ref expected) = spec.expected_raw_sha256 {
        let exp_norm = expected.trim().to_ascii_lowercase();
        if exp_norm.len() != 64 || exp_norm != raw_sha {
            return Err(GutenbergError::Sha256PinMismatch {
                volume_id: spec.volume_id,
                expected: exp_norm,
                actual: raw_sha,
            });
        }
    }
    let text = String::from_utf8(raw_bytes)
        .map_err(|_| GutenbergError::CorruptPayload("external corpus source is not valid UTF-8"))?;
    Ok((text, raw_sha))
}

/// Ingest a batch of external open-license corpus sources (caching raw downloads outside git,
/// enforcing SHA-256 pins, license admission, ARC-AGI-3 exclusion, and E4 Zone 15 zero-overlap)
/// directly into checksummed cold `FlashSlab`s + `GutenbergCatalog` + `CurriculumManifest`.
pub fn ingest_external_corpus_to_cold_bank<B: SlabStorageBackend>(
    specs: &[ExternalCorpusSpec],
    cache_dir: &Path,
    store: &mut B,
    slab_target_bytes: usize,
) -> Result<(GutenbergCatalog, CurriculumManifest), GutenbergError> {
    let mut items = Vec::with_capacity(specs.len());
    for spec in specs {
        let (text, _raw_sha) = fetch_and_cache_external_source(spec, cache_dir)?;
        let pages = paginate_utf8_text(&text, spec.max_page_bytes);
        items.push(CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: spec.volume_id,
                title: spec.title.clone(),
                license: spec.license,
                address: spec.address,
                representative_full_work: spec.representative_full_work,
                pages,
            },
            stage: spec.stage,
            source_collection: spec.source_collection.clone(),
            source_url: spec.source_url.clone(),
            expected_sha256: None,
        });
    }
    pack_curriculum_to_cold_bank(&items, store, slab_target_bytes)
}

/// Cleanly strip Project Gutenberg legal header/footer boilerplate and normalize line endings
/// so classical works contribute high-signal literary/philosophical text with zero boilerplate noise.
pub fn strip_gutenberg_boilerplate(raw: &str) -> String {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let mut start_idx = 0usize;
    for marker in [
        "*** START OF THE PROJECT GUTENBERG EBOOK",
        "*** START OF THIS PROJECT GUTENBERG EBOOK",
        "***START OF THE PROJECT GUTENBERG EBOOK",
        "*END*THE SMALL PRINT!",
    ] {
        if let Some(pos) = normalized.find(marker) {
            if let Some(nl) = normalized[pos..].find('\n') {
                start_idx = pos + nl + 1;
                break;
            }
        }
    }
    let slice = &normalized[start_idx..];
    let mut end_idx = slice.len();
    for marker in [
        "*** END OF THE PROJECT GUTENBERG EBOOK",
        "*** END OF THIS PROJECT GUTENBERG EBOOK",
        "***END OF THE PROJECT GUTENBERG EBOOK",
        "End of the Project Gutenberg EBook",
        "End of Project Gutenberg's",
    ] {
        if let Some(pos) = slice.find(marker) {
            end_idx = end_idx.min(pos);
        }
    }
    slice[..end_idx].trim().to_string()
}

/// Deduplicate paragraphs deterministically using pure-integer SHA-256 over normalized
/// alphanumeric tokens, dropping tiny boilerplate lines (`< min_chars`) and exact duplicates.
/// Returns `(deduped_text, dropped_paragraph_count)`.
pub fn deduplicate_paragraphs(
    text: &str,
    seen_hashes: &mut HashSet<[u8; 32]>,
    min_chars: usize,
) -> (String, usize) {
    let mut kept = Vec::new();
    let mut dropped = 0usize;
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    for raw_para in normalized.split("\n\n") {
        let cleaned = raw_para
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if cleaned.len() < min_chars {
            if !cleaned.is_empty() {
                dropped += 1;
            }
            continue;
        }
        let toks = normalize_tokens(&cleaned);
        if toks.len() < 4 {
            dropped += 1;
            continue;
        }
        let key_str = toks.join(" ");
        let digest = sha256_bytes(key_str.as_bytes());
        if seen_hashes.insert(digest) {
            kept.push(cleaned);
        } else {
            dropped += 1;
        }
    }
    (kept.join("\n\n"), dropped)
}

/// Split a large UTF-8 text (e.g., a full Project Gutenberg classic > 256 KB) into one or more
/// slab-bounded `CurriculumSourceVolume` parts (`<= max_volume_bytes <= FLASH_SLAB_MAX_BYTES - 16 KB`),
/// assigning sequential `volume_id`s and deterministic `ShelfAddress`es within `zone`.
#[allow(clippy::too_many_arguments)]
pub fn split_text_into_curriculum_volumes(
    start_volume_id: u32,
    title: &str,
    license: CopyrightLicense,
    stage: CurriculumStage,
    zone: u8,
    start_slot_linear: u32,
    representative_full_work: bool,
    source_collection: &str,
    source_url: &str,
    text: &str,
    max_page_bytes: usize,
    max_volume_bytes: usize,
) -> Vec<CurriculumSourceVolume> {
    let all_pages = paginate_utf8_text(text, max_page_bytes);
    if all_pages.is_empty() {
        return Vec::new();
    }
    let vol_budget = max_volume_bytes.clamp(8 * 1024, FLASH_SLAB_MAX_BYTES - 16 * 1024);
    let mut groups: Vec<Vec<String>> = Vec::new();
    let mut cur_pages: Vec<String> = Vec::new();
    let mut cur_bytes = 16usize;
    for page in all_pages {
        let need = page.len() + 4;
        if !cur_pages.is_empty() && cur_bytes + need > vol_budget {
            groups.push(std::mem::take(&mut cur_pages));
            cur_bytes = 16;
        }
        cur_bytes += need;
        cur_pages.push(page);
    }
    if !cur_pages.is_empty() {
        groups.push(cur_pages);
    }

    let total_parts = groups.len();
    let mut out = Vec::with_capacity(total_parts);
    for (part_idx, pages) in groups.into_iter().enumerate() {
        let vid = start_volume_id + part_idx as u32;
        let lin = start_slot_linear + part_idx as u32;
        let addr = ShelfAddress {
            zone,
            aisle: (lin / 40) as u16,
            shelf: ((lin / 8) % 5) as u8,
            slot: (lin % 8) as u8,
        };
        let part_title = if total_parts == 1 {
            title.to_string()
        } else {
            format!("{title} (Part {}/{total_parts})", part_idx + 1)
        };
        out.push(CurriculumSourceVolume {
            volume: SourceVolume {
                volume_id: vid,
                title: part_title,
                license,
                address: addr,
                representative_full_work,
                pages,
            },
            stage,
            source_collection: source_collection.to_string(),
            source_url: source_url.to_string(),
            expected_sha256: None,
        });
    }
    out
}

/// Summary receipt produced by exporting strictly-open staged UTF-8 training streams
/// (`Zone 15` is structurally unreachable because `LibraryPager` uses `allow_sealed_zone15: false`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedCorpusExportReport {
    pub stage1_volumes: usize,
    pub stage2_volumes: usize,
    pub stage3_volumes: usize,
    pub stage1_bytes: usize,
    pub stage2_bytes: usize,
    pub stage3_bytes: usize,
    pub total_open_bytes: usize,
    pub stage1_sha256: String,
    pub stage2_sha256: String,
    pub stage3_sha256: String,
    pub all_open_sha256: String,
}

/// Export strictly-open (`zone != 15`) staged UTF-8 training streams (`stage1_primers.txt`,
/// `stage2_knowledge.txt`, `stage3_classics.txt`, `all_open_corpus.txt`) directly through a
/// Zone-15-sealed `LibraryPager` using bounded-RAM streaming I/O (`< 2 MB` RAM even for 500+ MB corpora).
pub fn export_staged_open_corpus_streams<B: SlabStorageBackend>(
    catalog: &GutenbergCatalog,
    manifest: &CurriculumManifest,
    store: &B,
    stages_dir: &Path,
) -> Result<StagedCorpusExportReport, GutenbergError> {
    fs::create_dir_all(stages_dir)?;
    let mut pager = LibraryPager::new(
        catalog.clone(),
        LibraryAccessPolicy {
            allow_sealed_zone15: false,
            max_open_volumes: 16,
            ram_cap_bytes: MOBILE_SAFARI_RAM_CAP_BYTES,
        },
    )?;

    let s1_path = stages_dir.join("stage1_primers.txt");
    let s2_path = stages_dir.join("stage2_knowledge.txt");
    let s3_path = stages_dir.join("stage3_classics.txt");
    let all_path = stages_dir.join("all_open_corpus.txt");

    let mut w1 = BufWriter::with_capacity(256 * 1024, fs::File::create(&s1_path)?);
    let mut w2 = BufWriter::with_capacity(256 * 1024, fs::File::create(&s2_path)?);
    let mut w3 = BufWriter::with_capacity(256 * 1024, fs::File::create(&s3_path)?);
    let mut h1 = Sha256Hasher::new();
    let mut h2 = Sha256Hasher::new();
    let mut h3 = Sha256Hasher::new();
    let mut b1 = 0usize;
    let mut b2 = 0usize;
    let mut b3 = 0usize;
    let mut c1 = 0usize;
    let mut c2 = 0usize;
    let mut c3 = 0usize;

    for entry in &manifest.entries {
        if entry.address.zone == SEALED_EVAL_ZONE || entry.stage == CurriculumStage::SealedEvalZone15
        {
            continue;
        }
        let (writer, hasher, bytes_acc) = match entry.stage {
            CurriculumStage::Stage1PrimersLexicon => {
                c1 += 1;
                (&mut w1, &mut h1, &mut b1)
            }
            CurriculumStage::Stage2SimpleWikiOpenTextbooks => {
                c2 += 1;
                (&mut w2, &mut h2, &mut b2)
            }
            CurriculumStage::Stage3FullKnowledgeClassics => {
                c3 += 1;
                (&mut w3, &mut h3, &mut b3)
            }
            CurriculumStage::SealedEvalZone15 => continue,
        };
        let hdr = format!("=== {} [{}] ===\n", entry.title, entry.license.spdx_id());
        writer.write_all(hdr.as_bytes())?;
        hasher.update(hdr.as_bytes());
        *bytes_acc += hdr.len();
        for p in 0..entry.page_count {
            let page = pager.read_page(entry.volume_id, p, store)?;
            writer.write_all(page.as_bytes())?;
            writer.write_all(b"\n\n")?;
            hasher.update(page.as_bytes());
            hasher.update(b"\n\n");
            *bytes_acc += page.len() + 2;
        }
        pager.close_volume(entry.volume_id);
    }

    w1.flush()?;
    w2.flush()?;
    w3.flush()?;
    drop(w1);
    drop(w2);
    drop(w3);

    // Stream-concatenate stage1 + stage2 + stage3 into all_open_corpus.txt (`O(1)` RAM).
    let mut wall = BufWriter::with_capacity(256 * 1024, fs::File::create(&all_path)?);
    let mut hall = Sha256Hasher::new();
    let mut total_bytes = 0usize;
    let mut copy_buf = vec![0u8; 256 * 1024];
    for p in [&s1_path, &s2_path, &s3_path] {
        let mut r = BufReader::with_capacity(256 * 1024, fs::File::open(p)?);
        loop {
            let n = r.read(&mut copy_buf)?;
            if n == 0 {
                break;
            }
            wall.write_all(&copy_buf[..n])?;
            hall.update(&copy_buf[..n]);
            total_bytes += n;
        }
    }
    wall.flush()?;

    Ok(StagedCorpusExportReport {
        stage1_volumes: c1,
        stage2_volumes: c2,
        stage3_volumes: c3,
        stage1_bytes: b1,
        stage2_bytes: b2,
        stage3_bytes: b3,
        total_open_bytes: total_bytes,
        stage1_sha256: h1.finalize_hex(),
        stage2_sha256: h2.finalize_hex(),
        stage3_sha256: h3.finalize_hex(),
        all_open_sha256: hall.finalize_hex(),
    })
}

// ============================================================================
// 8. Pure-Rust MediaWiki Wikitext Cleaner, High-Signal Prose Filter &
//    Programmatically Verified Zero-24-Byte-N-Gram Held-Out Validation Split
// ============================================================================

/// Strip MediaWiki markup (`{{...}}` templates/infoboxes, `{|...|}` tables, `<ref>...</ref>`,
/// `<math>...</math>`, `<!--...-->`, `[[File:...]]`/`[[Category:...]]`, HTML tags, wikilink brackets,
/// bold/italic ticks, and trailing boilerplate sections) into clean readable modern English prose.
pub fn clean_wikitext_to_prose(wikitext: &str) -> String {
    let trimmed_start = wikitext.trim_start();
    if trimmed_start.starts_with("#REDIRECT") || trimmed_start.starts_with("#redirect") {
        return String::new();
    }

    // Pass 1: Strip comments, <ref>...</ref>, <math>...</math>, <gallery>...</gallery>, <timeline>...</timeline>,
    //         nested {{...}} templates, nested {|...|} tables, and decode basic HTML entities.
    let bytes = wikitext.as_bytes();
    let len = bytes.len();
    let mut stage1 = String::with_capacity(len / 2);
    let mut i = 0usize;
    let mut brace_depth = 0usize;
    let mut table_depth = 0usize;

    while i < len {
        // HTML comment <!-- ... -->
        if i + 4 <= len && &bytes[i..i + 4] == b"<!--" {
            if let Some(rel) = wikitext[i + 4..].find("-->") {
                i += 4 + rel + 3;
                continue;
            } else {
                break;
            }
        }
        // Nested templates {{ ... }}
        if i + 2 <= len && bytes[i] == b'{' && bytes[i + 1] == b'{' {
            brace_depth += 1;
            i += 2;
            continue;
        }
        if brace_depth > 0 {
            if i + 2 <= len && bytes[i] == b'}' && bytes[i + 1] == b'}' {
                brace_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        // Nested wiki tables {| ... |}
        if i + 2 <= len && bytes[i] == b'{' && bytes[i + 1] == b'|' {
            table_depth += 1;
            i += 2;
            continue;
        }
        if table_depth > 0 {
            if i + 2 <= len && bytes[i] == b'|' && bytes[i + 1] == b'}' {
                table_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        // XML/HTML tags (<ref>...</ref>, <math>...</math>, <gallery>...</gallery>, <nowiki>, <span>, etc.)
        if bytes[i] == b'<' {
            let rest = &wikitext[i..];
            let lower_prefix: String = rest.chars().take(16).map(|c| c.to_ascii_lowercase()).collect();
            let mut skipped_block = false;
            for tag in [
                "ref",
                "math",
                "gallery",
                "timeline",
                "score",
                "syntaxhighlight",
                "source",
                "code",
                "table",
                "style",
            ] {
                if lower_prefix.len() > tag.len() && lower_prefix[1..].starts_with(tag) {
                    // Handle self-closing `<ref name="..."/>` cleanly
                    if let Some(gt) = rest.find('>') {
                        if gt > 0 && rest.as_bytes()[gt - 1] == b'/' {
                            i += gt + 1;
                            skipped_block = true;
                            break;
                        }
                    }
                    // Case-insensitive search for closing tag (UTF-8 char-boundary safe!)
                    let mut cap = rest.len().min(16384);
                    while cap > 0 && !rest.is_char_boundary(cap) {
                        cap -= 1;
                    }
                    let rest_lower = rest[..cap].to_ascii_lowercase();
                    let close_tag = format!("</{tag}>");
                    if let Some(close_pos) = rest_lower.find(&close_tag) {
                        i += close_pos + close_tag.len();
                    } else if let Some(gt) = rest.find('>') {
                        i += gt + 1;
                    } else {
                        i += 1;
                    }
                    skipped_block = true;
                    break;
                }
            }
            if skipped_block {
                continue;
            }
            if let Some(gt) = rest.find('>') {
                if gt < 120 {
                    i += gt + 1;
                    stage1.push(' ');
                    continue;
                }
            }
        }
        // Wikilinks [[...]] -> keep visible label, drop File:/Image:/Category:/Special:/Media:
        if i + 2 <= len && bytes[i] == b'[' && bytes[i + 1] == b'[' {
            let mut depth = 1usize;
            let mut j = i + 2;
            while j + 1 < len && depth > 0 {
                if bytes[j] == b'[' && bytes[j + 1] == b'[' {
                    depth += 1;
                    j += 2;
                } else if bytes[j] == b']' && bytes[j + 1] == b']' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                    j += 2;
                } else {
                    j += 1;
                }
            }
            if depth == 0 {
                let inner = &wikitext[i + 2..j];
                let inner_low = inner.trim_start().to_ascii_lowercase();
                let drop_link = inner_low.starts_with("file:")
                    || inner_low.starts_with("image:")
                    || inner_low.starts_with("category:")
                    || inner_low.starts_with("media:")
                    || inner_low.starts_with("wikipedia:")
                    || inner_low.starts_with("wikibooks:")
                    || inner_low.starts_with("special:")
                    || (inner.len() >= 3
                        && inner.as_bytes()[2] == b':'
                        && inner.as_bytes()[0].is_ascii_lowercase()
                        && inner.as_bytes()[1].is_ascii_lowercase());
                if !drop_link {
                    let display = inner.rsplit('|').next().unwrap_or(inner).trim();
                    stage1.push_str(display);
                }
                i = j + 2;
                continue;
            }
        }
        // External links [http://... label] -> keep label if present
        if bytes[i] == b'['
            && (wikitext[i..].starts_with("[http://") || wikitext[i..].starts_with("[https://"))
        {
            if let Some(end_rel) = wikitext[i..].find(']') {
                if end_rel < 512 {
                    let inner = &wikitext[i + 1..i + end_rel];
                    if let Some(sp) = inner.find(' ') {
                        stage1.push_str(inner[sp + 1..].trim());
                    }
                    i += end_rel + 1;
                    continue;
                }
            }
        }
        // Strip bold/italic apostrophe runs ''' / ''
        if i + 2 <= len && bytes[i] == b'\'' && bytes[i + 1] == b'\'' {
            while i < len && bytes[i] == b'\'' {
                i += 1;
            }
            continue;
        }
        let ch = wikitext[i..].chars().next().unwrap_or(' ');
        stage1.push(ch);
        i += ch.len_utf8();
    }

    // Decode common HTML entities cleanly
    let stage1 = stage1
        .replace("&nbsp;", " ")
        .replace("&ndash;", "-")
        .replace("&mdash;", " - ")
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&#39;", "'")
        .replace("&apos;", "'");

    // Pass 2: Line-level prose filter: stop at References/External links/See also/Notes/Bibliography,
    // drop bullet lists, table remnants, magic words, and short stub lines.
    let mut paragraphs = Vec::new();
    let mut cur_para = String::new();
    for raw_line in stage1.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            if !cur_para.is_empty() {
                paragraphs.push(std::mem::take(&mut cur_para));
            }
            continue;
        }
        if line.starts_with("==") && line.ends_with("==") {
            if !cur_para.is_empty() {
                paragraphs.push(std::mem::take(&mut cur_para));
            }
            let heading_low = line.trim_matches('=').trim().to_ascii_lowercase();
            if heading_low == "references"
                || heading_low == "external links"
                || heading_low == "see also"
                || heading_low == "further reading"
                || heading_low == "notes"
                || heading_low == "notes and references"
                || heading_low == "bibliography"
                || heading_low == "sources"
                || heading_low == "related pages"
                || heading_low == "other websites"
                || heading_low == "footnotes"
                || heading_low == "citations"
                || heading_low == "gallery"
            {
                break;
            }
            let heading = line.trim_matches('=').trim();
            if !heading.is_empty() && heading.len() <= 80 {
                paragraphs.push(format!("{heading}:"));
            }
            continue;
        }
        // Drop bullet/list/table/directive/indented code lines
        if line.starts_with('*')
            || line.starts_with('#')
            || line.starts_with('|')
            || line.starts_with('!')
            || line.starts_with(':')
            || line.starts_with(';')
            || line.starts_with("__")
            || line.contains("http://")
            || line.contains("https://")
            || line.contains("thumb|")
            || line.contains("px|")
        {
            continue;
        }
        let cleaned_line = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if cleaned_line.len() < 40 {
            continue;
        }
        // Keep only prose lines with high alphabetic content (>= 65% ASCII letters/spaces)
        let alpha_space = cleaned_line
            .bytes()
            .filter(|b| b.is_ascii_alphabetic() || *b == b' ')
            .count();
        if alpha_space * 100 < cleaned_line.len() * 68 {
            continue;
        }
        if !cur_para.is_empty() {
            cur_para.push(' ');
        }
        cur_para.push_str(&cleaned_line);
    }
    if !cur_para.is_empty() {
        paragraphs.push(cur_para);
    }

    // Keep paragraphs that are genuine sentences/prose (filter orphan headings if no prose follows)
    let mut final_paras = Vec::new();
    for p in paragraphs {
        if p.ends_with(':') {
            final_paras.push(p);
        } else if p.len() >= 60 && (p.contains('.') || p.contains('?') || p.contains('!')) {
            final_paras.push(p);
        }
    }
    // Trim trailing orphan heading
    while final_paras.last().is_some_and(|p| p.ends_with(':')) {
        final_paras.pop();
    }
    final_paras.join("\n\n")
}

/// High-signal modern/classic prose quality gate: rejects stubs (`< min_bytes`), list dumps,
/// OCR garbage, excessive markup/symbols, and non-prose tables.
pub fn is_high_signal_prose(text: &str, min_bytes: usize) -> bool {
    if text.len() < min_bytes {
        return false;
    }
    let bytes = text.as_bytes();
    let alpha_space = bytes
        .iter()
        .filter(|b| b.is_ascii_alphabetic() || matches!(**b, b' ' | b'\n'))
        .count();
    if alpha_space * 100 < bytes.len() * 75 {
        return false;
    }
    let sentences = bytes.iter().filter(|b| matches!(**b, b'.' | b'?' | b'!')).count();
    if sentences < (min_bytes / 280).max(2) {
        return false;
    }
    let bad_markup = bytes.iter().filter(|b| matches!(**b, b'{' | b'}' | b'|' | b'<' | b'>')).count();
    if bad_markup * 200 > bytes.len() {
        return false;
    }
    true
}

/// Receipt proving strict zero n-gram byte overlap between a held-out validation shard
/// and all open shelf streams (`Zones 0..=14`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZeroOverlapReceipt {
    pub ngram_bytes: usize,
    pub candidate_paragraphs: usize,
    pub kept_paragraphs: usize,
    pub dropped_colliding_paragraphs: usize,
    pub heldout_bytes: usize,
    pub heldout_windows_checked: usize,
    pub open_bytes_scanned: usize,
    pub intersecting_ngrams: usize,
    pub heldout_sha256: String,
}

const ROLL_BASE: u64 = 1315423911;

#[inline]
fn rolling_pow(base: u64, n: usize) -> u64 {
    let mut acc = 1u64;
    for _ in 0..n {
        acc = acc.wrapping_mul(base);
    }
    acc
}

/// Programmatically filter candidate held-out modern English paragraphs so that ZERO `ngram_bytes`
/// (e.g., 24-byte) sliding windows appear anywhere in `open_corpus_path`, write the clean shard
/// to `out_val_path`, and perform an independent streaming verification pass asserting
/// `intersecting_ngrams == 0` (`O(|heldout|)` RAM, `O(1)` streaming over `open_corpus_path`).
pub fn filter_and_verify_zero_ngram_overlap(
    candidate_paragraphs: &[String],
    open_corpus_path: &Path,
    out_val_path: &Path,
    ngram_bytes: usize,
) -> Result<ZeroOverlapReceipt, GutenbergError> {
    if ngram_bytes < 8 {
        return Err(GutenbergError::CorruptPayload("ngram_bytes must be >= 8"));
    }

    // 1. Index every `ngram_bytes` window of every candidate paragraph (`O(|heldout|)` RAM).
    let mut para_bytes: Vec<&[u8]> = Vec::with_capacity(candidate_paragraphs.len());
    let mut window_index: HashMap<u64, Vec<(usize, usize)>> = HashMap::new();
    let pow_n = rolling_pow(ROLL_BASE, ngram_bytes);

    for (p_idx, para) in candidate_paragraphs.iter().enumerate() {
        let pb = para.as_bytes();
        para_bytes.push(pb);
        if pb.len() < ngram_bytes {
            continue;
        }
        let mut h = 0u64;
        for &b in &pb[..ngram_bytes] {
            h = h.wrapping_mul(ROLL_BASE).wrapping_add(u64::from(b) + 1);
        }
        window_index.entry(h).or_default().push((p_idx, 0));
        for pos in 1..=(pb.len() - ngram_bytes) {
            let out_b = u64::from(pb[pos - 1]) + 1;
            let in_b = u64::from(pb[pos + ngram_bytes - 1]) + 1;
            h = h
                .wrapping_mul(ROLL_BASE)
                .wrapping_sub(out_b.wrapping_mul(pow_n))
                .wrapping_add(in_b);
            window_index.entry(h).or_default().push((p_idx, pos));
        }
    }

    // 2. Stream `open_corpus_path` in 1 MiB overlapping chunks and mark any colliding paragraph.
    let mut colliding = vec![false; candidate_paragraphs.len()];
    let mut open_bytes_scanned = 0usize;
    {
        let mut reader = BufReader::with_capacity(512 * 1024, fs::File::open(open_corpus_path)?);
        let mut buf = vec![0u8; 1024 * 1024 + ngram_bytes];
        let mut carry = 0usize;
        loop {
            let n = reader.read(&mut buf[carry..])?;
            if n == 0 {
                break;
            }
            open_bytes_scanned += n;
            let total = carry + n;
            if total >= ngram_bytes {
                let slice = &buf[..total];
                let mut h = 0u64;
                for &b in &slice[..ngram_bytes] {
                    h = h.wrapping_mul(ROLL_BASE).wrapping_add(u64::from(b) + 1);
                }
                if let Some(hits) = window_index.get(&h) {
                    let cur = &slice[..ngram_bytes];
                    for &(p_idx, off) in hits {
                        if !colliding[p_idx] && &para_bytes[p_idx][off..off + ngram_bytes] == cur {
                            colliding[p_idx] = true;
                        }
                    }
                }
                for pos in 1..=(total - ngram_bytes) {
                    let out_b = u64::from(slice[pos - 1]) + 1;
                    let in_b = u64::from(slice[pos + ngram_bytes - 1]) + 1;
                    h = h
                        .wrapping_mul(ROLL_BASE)
                        .wrapping_sub(out_b.wrapping_mul(pow_n))
                        .wrapping_add(in_b);
                    if let Some(hits) = window_index.get(&h) {
                        let cur = &slice[pos..pos + ngram_bytes];
                        for &(p_idx, off) in hits {
                            if !colliding[p_idx] && &para_bytes[p_idx][off..off + ngram_bytes] == cur
                            {
                                colliding[p_idx] = true;
                            }
                        }
                    }
                }
                carry = ngram_bytes - 1;
                buf.copy_within(total - carry..total, 0);
            } else {
                carry = total;
            }
        }
    }

    // 3. Emit strictly non-colliding paragraphs, then prune any cross-paragraph `\n\n` boundary
    //    24-byte overlaps until the independent raw-file verifier certifies EXACT 0 hits!
    let mut kept_list: Vec<String> = Vec::new();
    let mut dropped_colliding_paragraphs = 0usize;
    for (p_idx, para) in candidate_paragraphs.iter().enumerate() {
        if colliding[p_idx] {
            dropped_colliding_paragraphs += 1;
        } else if !para.is_empty() {
            kept_list.push(para.clone());
        }
    }
    if let Some(parent) = out_val_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut windows_checked = 0usize;
    let mut intersecting_ngrams = usize::MAX;
    let mut kept_text = String::new();
    for _pass in 0..4 {
        kept_text = kept_list.join("\n\n");
        let tmp = out_val_path.with_extension("tmp");
        fs::write(&tmp, kept_text.as_bytes())?;
        fs::rename(&tmp, out_val_path)?;

        let (wc, bad_offsets) =
            find_overlapping_ngram_offsets(out_val_path, open_corpus_path, ngram_bytes)?;
        windows_checked = wc;
        intersecting_ngrams = bad_offsets.len();
        if bad_offsets.is_empty() {
            break;
        }
        // Map any boundary-straddling byte offset back to its owning paragraph and drop it.
        let mut drop_para = vec![false; kept_list.len()];
        let mut para_spans: Vec<(usize, usize)> = Vec::with_capacity(kept_list.len());
        let mut off = 0usize;
        for p in &kept_list {
            para_spans.push((off, off + p.len()));
            off += p.len() + 2;
        }
        for b_off in bad_offsets {
            let b_end = b_off + ngram_bytes;
            for (idx, &(s, e)) in para_spans.iter().enumerate() {
                if s < b_end && b_off < e + 2 {
                    drop_para[idx] = true;
                }
            }
        }
        let mut next_kept = Vec::with_capacity(kept_list.len());
        for (idx, p) in kept_list.into_iter().enumerate() {
            if drop_para[idx] {
                dropped_colliding_paragraphs += 1;
            } else {
                next_kept.push(p);
            }
        }
        kept_list = next_kept;
    }
    if intersecting_ngrams != 0 {
        return Err(GutenbergError::CorruptPayload(
            "heldout validation shard failed independent zero-overlap verification",
        ));
    }

    // 4. Final independent verification pass confirming exact 0 intersecting n-grams on disk.
    let (final_wc, final_hits) =
        verify_zero_ngram_overlap_files(out_val_path, open_corpus_path, ngram_bytes)?;
    if final_hits != 0 {
        return Err(GutenbergError::CorruptPayload(
            "heldout validation shard failed final zero-overlap audit",
        ));
    }
    let _ = windows_checked;

    Ok(ZeroOverlapReceipt {
        ngram_bytes,
        candidate_paragraphs: candidate_paragraphs.len(),
        kept_paragraphs: kept_list.len(),
        dropped_colliding_paragraphs,
        heldout_bytes: kept_text.len(),
        heldout_windows_checked: final_wc,
        open_bytes_scanned,
        intersecting_ngrams: final_hits,
        heldout_sha256: sha256_hex(kept_text.as_bytes()),
    })
}

fn find_overlapping_ngram_offsets(
    heldout_path: &Path,
    open_corpus_path: &Path,
    ngram_bytes: usize,
) -> Result<(usize, Vec<usize>), GutenbergError> {
    let held = fs::read(heldout_path)?;
    if held.len() < ngram_bytes {
        return Ok((0, Vec::new()));
    }
    let pow_n = rolling_pow(ROLL_BASE, ngram_bytes);
    let mut idx: HashMap<u64, Vec<usize>> = HashMap::with_capacity(held.len());
    let mut h = 0u64;
    for &b in &held[..ngram_bytes] {
        h = h.wrapping_mul(ROLL_BASE).wrapping_add(u64::from(b) + 1);
    }
    idx.entry(h).or_default().push(0);
    let windows_checked = held.len() - ngram_bytes + 1;
    for pos in 1..windows_checked {
        let out_b = u64::from(held[pos - 1]) + 1;
        let in_b = u64::from(held[pos + ngram_bytes - 1]) + 1;
        h = h
            .wrapping_mul(ROLL_BASE)
            .wrapping_sub(out_b.wrapping_mul(pow_n))
            .wrapping_add(in_b);
        idx.entry(h).or_default().push(pos);
    }

    let mut reader = BufReader::with_capacity(512 * 1024, fs::File::open(open_corpus_path)?);
    let mut buf = vec![0u8; 1024 * 1024 + ngram_bytes];
    let mut carry = 0usize;
    let mut bad_set: HashSet<usize> = HashSet::new();
    loop {
        let n = reader.read(&mut buf[carry..])?;
        if n == 0 {
            break;
        }
        let total = carry + n;
        if total >= ngram_bytes {
            let slice = &buf[..total];
            let mut oh = 0u64;
            for &b in &slice[..ngram_bytes] {
                oh = oh.wrapping_mul(ROLL_BASE).wrapping_add(u64::from(b) + 1);
            }
            if let Some(offs) = idx.get(&oh) {
                let cur = &slice[..ngram_bytes];
                for &o in offs {
                    if &held[o..o + ngram_bytes] == cur {
                        bad_set.insert(o);
                    }
                }
            }
            for pos in 1..=(total - ngram_bytes) {
                let out_b = u64::from(slice[pos - 1]) + 1;
                let in_b = u64::from(slice[pos + ngram_bytes - 1]) + 1;
                oh = oh
                    .wrapping_mul(ROLL_BASE)
                    .wrapping_sub(out_b.wrapping_mul(pow_n))
                    .wrapping_add(in_b);
                if let Some(offs) = idx.get(&oh) {
                    let cur = &slice[pos..pos + ngram_bytes];
                    for &o in offs {
                        if &held[o..o + ngram_bytes] == cur {
                            bad_set.insert(o);
                        }
                    }
                }
            }
            carry = ngram_bytes - 1;
            buf.copy_within(total - carry..total, 0);
        } else {
            carry = total;
        }
    }
    let mut bad: Vec<usize> = bad_set.into_iter().collect();
    bad.sort_unstable();
    Ok((windows_checked, bad))
}

/// Independent streaming verifier: returns `(heldout_windows_checked, intersecting_ngrams)`
/// between `heldout_path` and `open_corpus_path` for exact `ngram_bytes`-byte windows.
pub fn verify_zero_ngram_overlap_files(
    heldout_path: &Path,
    open_corpus_path: &Path,
    ngram_bytes: usize,
) -> Result<(usize, usize), GutenbergError> {
    let (wc, bad) = find_overlapping_ngram_offsets(heldout_path, open_corpus_path, ngram_bytes)?;
    Ok((wc, bad.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NvmeSlabStore, OpfsMemorySlabStore};

    fn synth_open_volume(id: u32, zone: u8, rep: bool) -> SourceVolume {
        let prefix = if zone == SEALED_EVAL_ZONE {
            "sealedeval"
        } else {
            "openwing"
        };
        let p0 = format!(
            "{prefix} volume{id} chapterone alpha{id} beta{id} gamma{id} delta{id} epsilon{id} zeta{id} eta{id}"
        );
        let p1 = format!(
            "{prefix} volume{id} chaptertwo theta{id} iota{id} kappa{id} lambda{id} mu{id} nu{id} xi{id}"
        );
        SourceVolume {
            volume_id: id,
            title: format!("Vol {id}"),
            license: CopyrightLicense::PublicDomainGutenberg,
            address: ShelfAddress {
                zone,
                aisle: (id / 64) as u16,
                shelf: ((id / 8) % 8) as u8,
                slot: (id % 8) as u8,
            },
            representative_full_work: rep,
            pages: vec![p0, p1],
        }
    }

    #[test]
    fn packs_1024_volumes_streams_under_ram_cap_and_survives_power_loss() {
        let base_dir = std::env::temp_dir().join(format!(
            "wrela_gutenberg_pack_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base_dir);
        let slab_dir = base_dir.join("cold_slabs");
        let manifest_path = base_dir.join("gutenberg_catalog.wcat");

        // Stock 1,024 copyright-open volumes (960 in open zones 0..=14, 64 in sealed Zone 15)
        let mut volumes = Vec::with_capacity(1024);
        for id in 0..1024u32 {
            let zone = if id < 960 { (id % 15) as u8 } else { SEALED_EVAL_ZONE };
            volumes.push(synth_open_volume(id, zone, id % 128 == 0));
        }

        let catalog = {
            let mut store = NvmeSlabStore::open(&slab_dir).unwrap();
            let cat = pack_library_to_cold_bank(&volumes, &mut store, FLASH_SLAB_MIN_BYTES).unwrap();
            cat.persist_atomic(&manifest_path).unwrap();
            cat
        };
        assert_eq!(catalog.volume_count(), 1024);
        assert_eq!(catalog.e4_receipt.open_volume_count, 960);
        assert_eq!(catalog.e4_receipt.zone15_volume_count, 64);
        assert_eq!(catalog.e4_receipt.intersecting_windows, 0);
        assert!(catalog.total_slabs >= 3);

        // Simulate complete power loss: drop store + catalog, reopen purely from NVMe disk
        let reopened_cat = GutenbergCatalog::load(&manifest_path).unwrap();
        assert_eq!(reopened_cat, catalog);
        let reopened_store = NvmeSlabStore::open(&slab_dir).unwrap();

        // Tight 128 KB RAM cap (far below 128 MB ceiling) forces real LRU eviction while streaming
        let policy = LibraryAccessPolicy {
            allow_sealed_zone15: false,
            max_open_volumes: 8,
            ram_cap_bytes: 128 * 1024,
        };
        let mut pager = LibraryPager::new(reopened_cat, policy).unwrap();

        for id in [0u32, 127, 300, 512, 777, 959] {
            let page0 = pager.read_page(id, 0, &reopened_store).unwrap();
            let page1 = pager.read_page(id, 1, &reopened_store).unwrap();
            assert_eq!(page0, volumes[id as usize].pages[0]);
            assert_eq!(page1, volumes[id as usize].pages[1]);
            assert!(pager.resident_bytes() <= 128 * 1024);
            pager.close_volume(id);
        }
        assert!(pager.peak_resident_bytes <= 128 * 1024);
        assert!(pager.slab_reads >= 2);
        assert!(pager.cache_hits >= 1);

        // Unauthorized Zone 15 read MUST fail closed
        let err = pager.read_page(960, 0, &reopened_store).unwrap_err();
        assert!(matches!(err, GutenbergError::SealedZoneDenied { volume_id: 960, zone: 15 }));

        // Authorized sealed evaluation pager can read Zone 15 cleanly
        let mut eval_pager = LibraryPager::new(
            GutenbergCatalog::load(&manifest_path).unwrap(),
            LibraryAccessPolicy {
                allow_sealed_zone15: true,
                max_open_volumes: 4,
                ram_cap_bytes: 128 * 1024,
            },
        )
        .unwrap();
        assert_eq!(
            eval_pager.read_page(960, 0, &reopened_store).unwrap(),
            volumes[960].pages[0]
        );
        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn e4_rejects_8token_overlap_unlicensed_volume_open_limit_and_corruption() {
        let mut store = OpfsMemorySlabStore::default();
        let shared = "The iron furnace heated charcoal beside stone walls today";
        let open_vol = SourceVolume {
            volume_id: 1,
            title: "Open Treatise".into(),
            license: CopyrightLicense::PublicDomainGutenberg,
            address: ShelfAddress { zone: 0, aisle: 0, shelf: 0, slot: 0 },
            representative_full_work: false,
            pages: vec![format!("Intro words {shared} trailing words")],
        };
        let leaked_z15 = SourceVolume {
            volume_id: 2,
            title: "Leaked Eval".into(),
            license: CopyrightLicense::PublicDomainGutenberg,
            address: ShelfAddress { zone: SEALED_EVAL_ZONE, aisle: 0, shelf: 0, slot: 0 },
            representative_full_work: true,
            pages: vec![format!("Different prefix, {}! And suffix.", shared.to_uppercase())],
        };
        // Exact 8-token normalized window overlap (case & punctuation normalized) MUST fail closed!
        let overlap_err = pack_library_to_cold_bank(&[open_vol.clone(), leaked_z15], &mut store, FLASH_SLAB_MIN_BYTES)
            .unwrap_err();
        assert!(matches!(
            overlap_err,
            GutenbergError::E4WindowOverlap { open_volume_id: 1, zone15_volume_id: 2, .. }
        ));

        // Unlicensed / restricted volume MUST fail closed
        let mut restricted = open_vol.clone();
        restricted.license = CopyrightLicense::RestrictedRejected;
        let lic_err = pack_library_to_cold_bank(&[restricted], &mut store, FLASH_SLAB_MIN_BYTES).unwrap_err();
        assert!(matches!(lic_err, GutenbergError::UnlicensedVolume { volume_id: 1, .. }));

        // Open-volume limit enforced
        let v1 = synth_open_volume(10, 0, false);
        let v2 = synth_open_volume(11, 1, false);
        let cat = pack_library_to_cold_bank(&[v1, v2], &mut store, FLASH_SLAB_MIN_BYTES).unwrap();
        let mut pager = LibraryPager::new(
            cat.clone(),
            LibraryAccessPolicy {
                allow_sealed_zone15: false,
                max_open_volumes: 1,
                ram_cap_bytes: FLASH_SLAB_MIN_BYTES,
            },
        )
        .unwrap();
        let _ = pager.read_page(10, 0, &store).unwrap();
        let lim_err = pager.read_page(11, 0, &store).unwrap_err();
        assert!(matches!(lim_err, GutenbergError::OpenVolumeLimitExceeded { open_count: 1, limit: 1 }));

        // Corrupted catalog manifest byte fails closed
        let mut raw = cat.to_bytes().unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        assert!(matches!(
            GutenbergCatalog::from_bytes(&raw),
            Err(GutenbergError::CorruptPayload(_))
        ));
    }

    #[test]
    fn wave_canvas_sparse_wht_fits_4kb_and_survives_power_loss() {
        // 16x16 smooth checkerboard + gradient integer luminance field
        let dim = 16usize;
        let mut pixels = vec![0i32; dim * dim];
        for r in 0..dim {
            for c in 0..dim {
                pixels[r * dim + c] = if ((r >> 2) ^ (c >> 2)) & 1 == 0 { 200 } else { 40 };
            }
        }
        let slab = WaveCanvasSlab::fit_from_pixels(
            7,
            WaveCanvasKind::MuseumMatchedPhoto,
            CopyrightLicense::Cc0Photo,
            Some(3),
            dim,
            &pixels,
            32,
        )
        .unwrap();
        let bytes = slab.to_bytes();
        assert!(bytes.len() <= WAVE_CANVAS_MAX_BYTES, "slab size {} > 4 KB", bytes.len());
        let restored = WaveCanvasSlab::from_bytes(&bytes).unwrap();
        assert_eq!(restored, slab);
        // Exact piecewise-constant 4x4 checkerboard is represented losslessly in sparse WHT!
        assert_eq!(restored.decode_pixels(), pixels);

        // Corrupted canvas byte fails closed
        let mut bad = bytes;
        bad[20] ^= 0xff;
        assert!(matches!(
            WaveCanvasSlab::from_bytes(&bad),
            Err(GutenbergError::CorruptPayload(_))
        ));
    }

    #[test]
    fn sha256_matches_nist_vectors_and_spdx_strict_fails_closed() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        assert_eq!(CopyrightLicense::from_spdx_strict("CC0-1.0"), CopyrightLicense::Cc0);
        assert_eq!(CopyrightLicense::from_spdx_strict("CC-BY-4.0"), CopyrightLicense::CcBy);
        assert_eq!(CopyrightLicense::from_spdx_strict("CC-BY-SA-4.0"), CopyrightLicense::CcBySa);
        assert_eq!(CopyrightLicense::from_spdx_strict("MIT-WordNet"), CopyrightLicense::WordNetMit);
        assert_eq!(
            CopyrightLicense::from_spdx_strict("Public-Domain-Gutenberg"),
            CopyrightLicense::PublicDomainGutenberg
        );
        assert_eq!(
            CopyrightLicense::from_spdx_strict("All-Rights-Reserved"),
            CopyrightLicense::RestrictedRejected
        );
        assert_eq!(
            CopyrightLicense::from_spdx_strict(""),
            CopyrightLicense::RestrictedRejected
        );
    }

    #[test]
    fn packs_3stage_modern_classic_curriculum_and_rejects_arc_contamination_or_tamper() {
        let base_dir = std::env::temp_dir().join(format!(
            "wrela_curriculum_pack_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base_dir);
        let slab_dir = base_dir.join("cold_slabs");
        let cat_path = base_dir.join("curriculum.wcat");
        let man_path = base_dir.join("curriculum.wcur");

        let corpus = starter_curriculum_corpus();
        assert_eq!(corpus.len(), 15);
        let (catalog, manifest) = {
            let mut store = NvmeSlabStore::open(&slab_dir).unwrap();
            let res = pack_curriculum_to_cold_bank(&corpus, &mut store, FLASH_SLAB_MIN_BYTES).unwrap();
            res.0.persist_atomic(&cat_path).unwrap();
            res.1.persist_atomic(&man_path).unwrap();
            res
        };
        assert_eq!(manifest.stage_count(CurriculumStage::Stage1PrimersLexicon), 4);
        assert_eq!(manifest.stage_count(CurriculumStage::Stage2SimpleWikiOpenTextbooks), 4);
        assert_eq!(manifest.stage_count(CurriculumStage::Stage3FullKnowledgeClassics), 6);
        assert_eq!(manifest.stage_count(CurriculumStage::SealedEvalZone15), 1);
        assert_eq!(manifest.e4_receipt.intersecting_windows, 0);
        assert_eq!(manifest.manifest_sha256.len(), 64);

        // Verify all new license variants round-trip through power-loss atomic persistence!
        let reloaded_cat = GutenbergCatalog::load(&cat_path).unwrap();
        let reloaded_man = CurriculumManifest::load(&man_path).unwrap();
        assert_eq!(reloaded_cat, catalog);
        assert_eq!(reloaded_man, manifest);
        assert_eq!(reloaded_man.find(0).unwrap().license, CopyrightLicense::WordNetMit);
        assert_eq!(reloaded_man.find(1).unwrap().license, CopyrightLicense::CcBySa);
        assert_eq!(reloaded_man.find(2).unwrap().license, CopyrightLicense::Cc0);
        assert_eq!(reloaded_man.find(5).unwrap().license, CopyrightLicense::CcBy);
        assert_eq!(
            reloaded_man.find(10).unwrap().license,
            CopyrightLicense::PublicDomainGutenberg
        );
        let audit_json = reloaded_man.to_audit_json();
        assert!(audit_json.contains("\"CC-BY-4.0\""));
        assert!(audit_json.contains("\"CC-BY-SA-4.0\""));
        assert!(audit_json.contains("\"MIT-WordNet\""));
        assert!(audit_json.contains("Physical 3D Chess Rulebook"));

        // Verify physical Chess Rulebook pages stream cleanly while Zone 15 stays blocked!
        let store = NvmeSlabStore::open(&slab_dir).unwrap();
        let mut pager = LibraryPager::new(reloaded_cat, LibraryAccessPolicy::default()).unwrap();
        let chess_p0 = pager.read_page(2, 0, &store).unwrap();
        assert!(chess_p0.contains("sixty four alternating squares"));
        assert!(chess_p0.contains("Thirty two carved wooden pieces"));
        assert!(matches!(
            pager.read_page(1500, 0, &store),
            Err(GutenbergError::SealedZoneDenied { volume_id: 1500, zone: 15 })
        ));

        // Negative 1: ARC-AGI-3 contamination marker in open wing MUST fail closed!
        let mut arc_bad = corpus.clone();
        arc_bad[0].volume.pages.push("Leaked ARC-AGI-3 evaluation benchmark grid".into());
        let mut mem_store = OpfsMemorySlabStore::default();
        assert!(matches!(
            pack_curriculum_to_cold_bank(&arc_bad, &mut mem_store, FLASH_SLAB_MIN_BYTES),
            Err(GutenbergError::ProhibitedBenchmarkSource { volume_id: 0, .. })
        ));

        // Negative 2: SHA-256 pin mismatch MUST fail closed!
        let mut pin_bad = corpus.clone();
        pin_bad[2].expected_sha256 = Some("0".repeat(64));
        assert!(matches!(
            pack_curriculum_to_cold_bank(&pin_bad, &mut mem_store, FLASH_SLAB_MIN_BYTES),
            Err(GutenbergError::Sha256PinMismatch { volume_id: 2, .. })
        ));

        // Negative 3: Stage/Zone mismatch MUST fail closed!
        let mut zone_bad = corpus.clone();
        zone_bad[0].volume.address.zone = 10; // Stage 1 requires zones 0..=3
        assert!(matches!(
            pack_curriculum_to_cold_bank(&zone_bad, &mut mem_store, FLASH_SLAB_MIN_BYTES),
            Err(GutenbergError::InvalidStageZone { volume_id: 0, .. })
        ));

        // Negative 4: 1-bit manifest tamper MUST fail closed!
        let mut raw_man = manifest.to_bytes().unwrap();
        let last = raw_man.len() - 1;
        raw_man[last] ^= 0x01;
        assert!(matches!(
            CurriculumManifest::from_bytes(&raw_man),
            Err(GutenbergError::CorruptPayload(_))
        ));

        // Positive + Negative 5: Offline local-file external corpus ingestor with SHA-256 pinning
        let cache_dir = base_dir.join("external_cache");
        fs::create_dir_all(&cache_dir).unwrap();
        let ext_file = cache_dir.join("open_mechanics_note.txt");
        let ext_text = "Archimedes lever equilibrium balances torque across fulcrum arms using exact integer ratios and verified physical measurements.";
        fs::write(&ext_file, ext_text).unwrap();
        let good_sha = sha256_hex(ext_text.as_bytes());
        let spec_ok = ExternalCorpusSpec {
            volume_id: 200,
            title: "External Cached Open Mechanics Note".into(),
            source_collection: "OpenStax-CC-BY".into(),
            source_url: "https://openstax.org/example-mechanics".into(),
            local_file: Some(ext_file.clone()),
            license: CopyrightLicense::CcBy,
            stage: CurriculumStage::Stage2SimpleWikiOpenTextbooks,
            address: ShelfAddress { zone: 5, aisle: 1, shelf: 0, slot: 0 },
            representative_full_work: false,
            expected_raw_sha256: Some(good_sha),
            max_page_bytes: 512,
        };
        let (ext_cat, ext_man) =
            ingest_external_corpus_to_cold_bank(&[spec_ok.clone()], &cache_dir, &mut mem_store, FLASH_SLAB_MIN_BYTES)
                .unwrap();
        assert_eq!(ext_cat.volume_count(), 1);
        assert_eq!(ext_man.entries[0].license, CopyrightLicense::CcBy);
        let mut ext_pager = LibraryPager::new(ext_cat, LibraryAccessPolicy::default()).unwrap();
        assert_eq!(ext_pager.read_page(200, 0, &mem_store).unwrap(), ext_text);

        let mut spec_bad_sha = spec_ok;
        spec_bad_sha.expected_raw_sha256 = Some("f".repeat(64));
        assert!(matches!(
            ingest_external_corpus_to_cold_bank(&[spec_bad_sha], &cache_dir, &mut mem_store, FLASH_SLAB_MIN_BYTES),
            Err(GutenbergError::Sha256PinMismatch { volume_id: 200, .. })
        ));

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn gutenberg_strip_dedup_multipart_split_and_zone15_free_stage_export() {
        let raw = "The Project Gutenberg eBook of Example\r\n\
*** START OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***\r\n\
First clear paragraph of philosophical geometry and physical inquiry across stone walls.\r\n\r\n\
First clear paragraph of philosophical geometry and physical inquiry across stone walls.\r\n\r\n\
Second distinct paragraph examining acoustics, refraction, and exact integer conservation.\r\n\
*** END OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***\r\n\
Legal footer noise that must never enter the corpus.";
        let stripped = strip_gutenberg_boilerplate(raw);
        assert!(stripped.starts_with("First clear paragraph"));
        assert!(!stripped.contains("Legal footer noise"));

        let mut seen = HashSet::new();
        let (deduped, dropped) = deduplicate_paragraphs(&stripped, &mut seen, 20);
        assert_eq!(dropped, 1, "exact duplicate paragraph must be dropped");
        assert_eq!(deduped.matches("First clear paragraph").count(), 1);
        assert!(deduped.contains("Second distinct paragraph"));

        // Verify multi-part split for works exceeding a single slab budget
        let mut long_book = String::new();
        for i in 0..300 {
            long_book.push_str(&format!(
                "Chapter {i} analyzes conserved momentum transfer and integer lattice mechanics across valley reach {i}. "
            ));
        }
        let parts = split_text_into_curriculum_volumes(
            500,
            "Long Classical Mechanics Treatise",
            CopyrightLicense::PublicDomainGutenberg,
            CurriculumStage::Stage3FullKnowledgeClassics,
            10,
            0,
            true,
            "ProjectGutenberg",
            "https://www.gutenberg.org/ebooks/0",
            &long_book,
            1024,
            10 * 1024,
        );
        assert!(parts.len() >= 3, "expected >=3 parts, got {}", parts.len());
        assert_eq!(parts[0].volume.volume_id, 500);
        assert_eq!(parts[1].volume.volume_id, 501);
        assert!(parts[0].volume.title.contains("(Part 1/"));

        // Verify staged open stream export excludes sealed Zone 15 strictly
        let base_dir = std::env::temp_dir().join(format!(
            "wrela_stage_export_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base_dir);
        let mut store = OpfsMemorySlabStore::default();
        let corpus = starter_curriculum_corpus();
        let (cat, man) =
            pack_curriculum_to_cold_bank(&corpus, &mut store, FLASH_SLAB_MIN_BYTES).unwrap();
        let rep = export_staged_open_corpus_streams(&cat, &man, &store, &base_dir).unwrap();
        assert_eq!(rep.stage1_volumes, 4);
        assert_eq!(rep.stage2_volumes, 4);
        assert_eq!(rep.stage3_volumes, 6);
        assert_eq!(rep.total_open_bytes, rep.stage1_bytes + rep.stage2_bytes + rep.stage3_bytes);
        let all_open = fs::read_to_string(base_dir.join("all_open_corpus.txt")).unwrap();
        assert!(all_open.contains("Physical 3D Chess Rulebook"));
        assert!(!all_open.contains("Quartzite pendulum oscillation"), "Zone 15 MUST NEVER leak into open training streams!");
        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn streaming_sha256_wikitext_cleaner_and_zero_24byte_ngram_verifier() {
        // 1. Streaming Sha256Hasher matches sha256_bytes across arbitrary chunk boundaries
        let sample = b"The quick brown fox jumps over the lazy dog while rivers carve clear basalt canyons across Fold Valley 1234567890.";
        let mut h = Sha256Hasher::new();
        h.update(&sample[..7]);
        h.update(&sample[7..71]);
        h.update(&sample[71..]);
        assert_eq!(h.finalize_bytes(), sha256_bytes(sample));

        // 2. MediaWiki cleaner strips templates, infoboxes, tables, refs, File/Category links, and trailing References
        let raw_wiki = "{{Infobox river|name=Fold River|depth={{convert|3|m}}}}\n\
            [[File:River.jpg|thumb|A mountain stream]]\n\
            A '''watershed''' is an area of land where [[precipitation|rain]] and snowmelt drain into a common [[river]].<ref>Smith 2020</ref>\n\
            {| class=\"wikitable\"\n| Depth || Flow\n|}\n\n\
            == Hydrology ==\n\
            Clear mountain streams transport [[sediment]] downstream and carve gravelly channels through mossy boulders and old growth conifer banks.\n\n\
            == References ==\n\
            * This reference list must be completely discarded by the cleaner.\n\
            [[Category:Hydrology]]";
        let clean = clean_wikitext_to_prose(raw_wiki);
        assert!(clean.contains("A watershed is an area of land where rain and snowmelt drain into a common river."));
        assert!(clean.contains("Clear mountain streams transport sediment downstream"));
        assert!(!clean.contains("Infobox"));
        assert!(!clean.contains("Smith 2020"));
        assert!(!clean.contains("wikitable"));
        assert!(!clean.contains("reference list must be completely discarded"));
        assert!(!clean.contains("Category:Hydrology"));
        assert!(is_high_signal_prose(&clean, 180));
        assert!(!is_high_signal_prose("Short stub.", 180));

        // 2b. Multibyte UTF-8 boundary regression inside long <ref>...</ref> tag
        let mut utf8_ref = String::from("Intro sentence about clean prose. <ref>");
        utf8_ref.push_str(&"a".repeat(16375));
        utf8_ref.push_str("南南南</ref> Clean trailing sentence after multibyte reference.");
        let clean_utf8 = clean_wikitext_to_prose(&utf8_ref);
        assert!(clean_utf8.contains("Intro sentence about clean prose."));

        // 3. Zero-24-byte-ngram filter & independent verifier strips colliding paragraphs and proves 0 overlap
        let tmp_dir = std::env::temp_dir().join(format!(
            "wrela_zero_overlap_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();
        let open_path = tmp_dir.join("open.txt");
        let val_path = tmp_dir.join("heldout_val_modern.txt");
        fs::write(
            &open_path,
            "Photons refract across clean water boundaries according to exact integer Snell ratios. \
             This exact twenty four byte phrase appears in the open training corpus.",
        )
        .unwrap();
        let candidates = vec![
            "Totally unseen modern English prose discussing alpine meteorology, glacial moraines, and deciduous succession.".to_string(),
            "Leaked sentence: This exact twenty four byte phrase appears in the open training corpus.".to_string(),
            "Another strictly novel paragraph covering harmonic acoustics, timber resonance, and experimental logic.".to_string(),
        ];
        let rec = filter_and_verify_zero_ngram_overlap(&candidates, &open_path, &val_path, 24).unwrap();
        assert_eq!(rec.candidate_paragraphs, 3);
        assert_eq!(rec.kept_paragraphs, 2);
        assert_eq!(rec.dropped_colliding_paragraphs, 1);
        assert_eq!(rec.intersecting_ngrams, 0);
        let written = fs::read_to_string(&val_path).unwrap();
        assert!(written.contains("alpine meteorology"));
        assert!(written.contains("harmonic acoustics"));
        assert!(!written.contains("twenty four byte phrase"));

        // Negative verification: a file with an actual 24-byte copy MUST report intersecting_ngrams > 0!
        let bad_val = tmp_dir.join("bad_val.txt");
        fs::write(&bad_val, "Prefix: This exact twenty four byte phrase appears in the open.").unwrap();
        let (_, bad_hits) = verify_zero_ngram_overlap_files(&bad_val, &open_path, 24).unwrap();
        assert!(bad_hits > 0, "verifier MUST detect 24-byte overlap!");
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
