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
use std::io::Write;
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
    RestrictedRejected,
}

impl CopyrightLicense {
    pub fn is_open_admitted(self) -> bool {
        !matches!(self, Self::RestrictedRejected)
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
/// Checks exact token sequences on hash match so FNV-1a64 collisions cannot spoof or falsely fail.
pub fn verify_e4_zone15_isolation(
    volumes: &[SourceVolume],
) -> Result<E4IsolationReceipt, GutenbergError> {
    let mut open_index: HashMap<u64, Vec<(u32, Vec<String>)>> = HashMap::new();
    let mut open_volume_count = 0usize;
    let mut zone15_volume_count = 0usize;
    let mut open_windows_indexed = 0usize;
    let mut zone15_windows_checked = 0usize;

    for vol in volumes {
        if vol.address.zone >= LIBRARY_ZONE_COUNT {
            return Err(GutenbergError::InvalidZone(vol.address.zone));
        }
        if vol.address.zone == SEALED_EVAL_ZONE {
            continue;
        }
        open_volume_count += 1;
        let full_text = vol.pages.join(" ");
        let toks = normalize_tokens(&full_text);
        if toks.len() >= E4_WINDOW_TOKENS {
            for win in toks.windows(E4_WINDOW_TOKENS) {
                let h = hash_window(win);
                let entry = open_index.entry(h).or_default();
                if !entry.iter().any(|(_, w)| w.as_slice() == win) {
                    entry.push((vol.volume_id, win.to_vec()));
                    open_windows_indexed += 1;
                }
            }
        }
    }

    for vol in volumes {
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
                if let Some(bucket) = open_index.get(&h) {
                    for (open_vol_id, existing) in bucket {
                        if existing.as_slice() == win {
                            return Err(GutenbergError::E4WindowOverlap {
                                open_volume_id: *open_vol_id,
                                zone15_volume_id: vol.volume_id,
                                window: win.to_vec(),
                            });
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
        body.push(match self.license {
            CopyrightLicense::PublicDomainGutenberg => 0,
            CopyrightLicense::Cc0Smithsonian => 1,
            CopyrightLicense::Cc0PolyHaven => 2,
            CopyrightLicense::Cc0Photo => 3,
            CopyrightLicense::SyntheticProcedural => 4,
            CopyrightLicense::RestrictedRejected => 255,
        });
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
        let license = match body[5] {
            0 => CopyrightLicense::PublicDomainGutenberg,
            1 => CopyrightLicense::Cc0Smithsonian,
            2 => CopyrightLicense::Cc0PolyHaven,
            3 => CopyrightLicense::Cc0Photo,
            4 => CopyrightLicense::SyntheticProcedural,
            _ => return Err(GutenbergError::CorruptPayload("invalid WaveCanvas license")),
        };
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
}
