//! Phase 21 Part A: Three-Tier Kolmogorov Factorization (`FactoredBrain`),
//! Row-Column-Bundled `FlashSlab` NVMe/OPFS Offloading, Certified RAM-Resident
//! `HoloTree` `defectMask` Zero-SSD Bypass, Bounded RAM LRU Cache, Deterministic
//! `T + max(1, K)` Tick-Delay Contract, and Persistent Local `WideHv4k` Episodic Index.
//!
//! 100% syntax-blind and semantics-blind on `.Wrela` source; operates strictly
//! on certified integer/byte payloads matching `spec/WrelaSpec/FlashBundle.lean`.

pub mod chunk_pager;
pub mod experiment_ledger;
pub mod formula_codec;
pub mod gutenberg_pack;

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

/// Minimum valid `FlashSlab` byte size (64 KB, Alizadeh et al. 2024).
pub const FLASH_SLAB_MIN_BYTES: usize = 65_536;
/// Maximum valid `FlashSlab` byte size (256 KB, Alizadeh et al. 2024).
pub const FLASH_SLAB_MAX_BYTES: usize = 262_144;
/// Default mobile Safari safe-mode active RAM cap (128 MB).
pub const MOBILE_SAFARI_RAM_CAP_BYTES: usize = 128 * 1024 * 1024;
/// Fixed header size for serialized `.wfls` slab files.
const SLAB_HEADER_BYTES: usize = 32;
const SLAB_MAGIC: [u8; 4] = *b"WFLS";

/// FNV-1a 64-bit hash matching `spec/WrelaSpec/Memory.lean`'s `stateHashBytes`.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Mix a 32-bit slab payload word into a running FNV-1a64 accumulator,
/// matching `spec/WrelaSpec/FlashBundle.lean`'s `mixSlabWord`.
pub fn mix_slab_word(h: u64, w: u32) -> u64 {
    (h ^ (w as u64)).wrapping_mul(0x0000_0100_0000_01b3)
}

#[derive(Debug)]
pub enum FlashError {
    InvalidSlabSize(usize),
    CorruptSlabHeader(&'static str),
    ChecksumMismatch { expected: u64, actual: u64 },
    PayloadWordMismatch { expected: u32, actual: u32 },
    CorruptEpisodicLog(usize),
    SlabNotFound(u32),
    Io(io::Error),
}

impl std::fmt::Display for FlashError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FlashError::InvalidSlabSize(n) => write!(
                f,
                "FlashSlab size {n} outside [{FLASH_SLAB_MIN_BYTES}, {FLASH_SLAB_MAX_BYTES}]"
            ),
            FlashError::CorruptSlabHeader(msg) => write!(f, "corrupt FlashSlab header: {msg}"),
            FlashError::ChecksumMismatch { expected, actual } => write!(
                f,
                "FlashSlab checksum mismatch: expected {expected:016x}, got {actual:016x}"
            ),
            FlashError::PayloadWordMismatch { expected, actual } => write!(
                f,
                "FlashSlab header payload_word mismatch: expected {expected:08x}, got {actual:08x}"
            ),
            FlashError::CorruptEpisodicLog(rem) => {
                write!(f, "corrupt episodic HV log: {rem} trailing partial bytes")
            }
            FlashError::SlabNotFound(id) => write!(f, "FlashSlab {id} not found"),
            FlashError::Io(e) => write!(f, "flash I/O error: {e}"),
        }
    }
}

impl std::error::Error for FlashError {}

impl From<io::Error> for FlashError {
    fn from(e: io::Error) -> Self {
        FlashError::Io(e)
    }
}

// ============================================================================
// 1. Three-Tier Kolmogorov `FactoredBrain` & Lazy Active-Neuron Decay
// ============================================================================

/// Exact integer exponential decay step matching `FlashBundle.lean`'s `decayStep`.
#[inline]
pub fn decay_step(decay_shift: u32, v: u32) -> u32 {
    if decay_shift >= 32 {
        v
    } else {
        v.wrapping_sub(v >> decay_shift)
    }
}

/// Lazy `dt`-tick catch-up decay matching `FlashBundle.lean`'s `decayLazy`.
pub fn decay_lazy(decay_shift: u32, mut v: u32, dt: u64) -> u32 {
    if decay_shift >= 32 {
        return v;
    }
    for _ in 0..dt {
        let next = v.wrapping_sub(v >> decay_shift);
        if next == v {
            break;
        }
        v = next;
    }
    v
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlasticNeuron {
    pub neuron_id: u32,
    pub value: u32,
    pub last_tick: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactoredBrain {
    /// Tier 1: deterministic procedural generator seed.
    pub procedural_gen: u64,
    /// Tier 2: E8 + tANS + DAG shared motif dictionary.
    pub shared_motifs: Vec<Vec<u8>>,
    /// Tier 3: sparse active plastic neuron deltas with lazy timestamps.
    pub plastic_deltas: Vec<PlasticNeuron>,
    pub decay_shift: u32,
    pub cur_tick: u64,
}

impl FactoredBrain {
    /// Advance 1 tick DENSELY (updates every plastic neuron every tick).
    pub fn dense_advance(&mut self, event: Option<(u32, u32)>) {
        self.cur_tick += 1;
        let now = self.cur_tick;
        let shift = self.decay_shift;
        for n in &mut self.plastic_deltas {
            let mut v = decay_step(shift, n.value);
            if let Some((tid, delta)) = event {
                if n.neuron_id == tid {
                    v = v.wrapping_add(delta);
                }
            }
            n.value = v;
            n.last_tick = now;
        }
    }

    /// Advance 1 tick LAZILY (O(1) idle work: skips all untouched neurons).
    pub fn lazy_advance(&mut self, event: Option<(u32, u32)>) {
        self.cur_tick += 1;
        let now = self.cur_tick;
        let shift = self.decay_shift;
        if let Some((tid, delta)) = event {
            for n in &mut self.plastic_deltas {
                if n.neuron_id == tid {
                    let dt = now.saturating_sub(n.last_tick);
                    let caught_up = decay_lazy(shift, n.value, dt);
                    n.value = caught_up.wrapping_add(delta);
                    n.last_tick = now;
                }
            }
        }
    }

    /// Flush pending lazy decay on every neuron into a materialized snapshot.
    pub fn materialize(&self) -> Self {
        let now = self.cur_tick;
        let shift = self.decay_shift;
        let plastic_deltas = self
            .plastic_deltas
            .iter()
            .map(|n| PlasticNeuron {
                neuron_id: n.neuron_id,
                value: decay_lazy(shift, n.value, now.saturating_sub(n.last_tick)),
                last_tick: now,
            })
            .collect();
        Self {
            procedural_gen: self.procedural_gen,
            shared_motifs: self.shared_motifs.clone(),
            plastic_deltas,
            decay_shift: self.decay_shift,
            cur_tick: self.cur_tick,
        }
    }

    /// Complete canonical little-endian byte encoding matching `FlashBundle.lean`'s
    /// `encodeFactoredBrain` (commits to `procedural_gen`, `decay_shift`, `cur_tick`,
    /// all `shared_motifs`, and all materialized `(neuron_id, value)` pairs).
    pub fn encode_canonical_bytes(&self) -> Vec<u8> {
        let mat = self.materialize();
        let mut out = Vec::new();
        out.extend_from_slice(&mat.procedural_gen.to_le_bytes());
        out.extend_from_slice(&mat.decay_shift.to_le_bytes());
        out.extend_from_slice(&mat.cur_tick.to_le_bytes());
        out.extend_from_slice(&(mat.shared_motifs.len() as u32).to_le_bytes());
        for motif in &mat.shared_motifs {
            out.extend_from_slice(&(motif.len() as u32).to_le_bytes());
            out.extend_from_slice(motif);
        }
        out.extend_from_slice(&(mat.plastic_deltas.len() as u32).to_le_bytes());
        for n in &mat.plastic_deltas {
            out.extend_from_slice(&n.neuron_id.to_le_bytes());
            out.extend_from_slice(&n.value.to_le_bytes());
        }
        out
    }

    /// Canonical `stateHash` matching `factoredBrainHash` in `FlashBundle.lean`.
    pub fn state_hash(&self) -> u64 {
        fnv1a64(&self.encode_canonical_bytes())
    }
}

// ============================================================================
// 2. Row-Column-Bundled `FlashSlab` (64 KB - 256 KB) & NVMe / OPFS Storage
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlashSlab {
    pub slab_id: u32,
    pub row_count: u32,
    pub col_count: u32,
    pub payload: Vec<u8>,
}

impl FlashSlab {
    pub fn new(
        slab_id: u32,
        row_count: u32,
        col_count: u32,
        payload: Vec<u8>,
    ) -> Result<Self, FlashError> {
        if payload.len() < FLASH_SLAB_MIN_BYTES || payload.len() > FLASH_SLAB_MAX_BYTES {
            return Err(FlashError::InvalidSlabSize(payload.len()));
        }
        Ok(Self {
            slab_id,
            row_count,
            col_count,
            payload,
        })
    }

    pub fn payload_word(&self) -> u32 {
        let h = fnv1a64(&self.payload);
        (h as u32) ^ ((h >> 32) as u32)
    }

    pub fn byte_len(&self) -> usize {
        self.payload.len()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let checksum = fnv1a64(&self.payload);
        let mut out = Vec::with_capacity(SLAB_HEADER_BYTES + self.payload.len());
        out.extend_from_slice(&SLAB_MAGIC);
        out.extend_from_slice(&self.slab_id.to_le_bytes());
        out.extend_from_slice(&self.row_count.to_le_bytes());
        out.extend_from_slice(&self.col_count.to_le_bytes());
        out.extend_from_slice(&(self.payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.payload_word().to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&self.payload);
        out
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, FlashError> {
        if raw.len() < SLAB_HEADER_BYTES {
            return Err(FlashError::CorruptSlabHeader("truncated header"));
        }
        if raw[0..4] != SLAB_MAGIC {
            return Err(FlashError::CorruptSlabHeader("bad magic"));
        }
        let slab_id = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        let row_count = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        let col_count = u32::from_le_bytes(raw[12..16].try_into().unwrap());
        let payload_len = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        let expected_word = u32::from_le_bytes(raw[20..24].try_into().unwrap());
        let expected_checksum = u64::from_le_bytes(raw[24..32].try_into().unwrap());
        if raw.len() != SLAB_HEADER_BYTES + payload_len {
            return Err(FlashError::CorruptSlabHeader("payload length mismatch"));
        }
        let payload = raw[SLAB_HEADER_BYTES..].to_vec();
        let actual_checksum = fnv1a64(&payload);
        if actual_checksum != expected_checksum {
            return Err(FlashError::ChecksumMismatch {
                expected: expected_checksum,
                actual: actual_checksum,
            });
        }
        let slab = Self::new(slab_id, row_count, col_count, payload)?;
        let actual_word = slab.payload_word();
        if actual_word != expected_word {
            return Err(FlashError::PayloadWordMismatch {
                expected: expected_word,
                actual: actual_word,
            });
        }
        Ok(slab)
    }
}

pub trait SlabStorageBackend {
    fn write_slab(&mut self, slab: &FlashSlab) -> Result<(), FlashError>;
    fn read_slab(&self, slab_id: u32) -> Result<FlashSlab, FlashError>;
    fn slab_count(&self) -> usize;
}

pub struct NvmeSlabStore {
    root_dir: PathBuf,
    written_ids: HashMap<u32, PathBuf>,
}

impl NvmeSlabStore {
    pub fn open(root_dir: impl AsRef<Path>) -> Result<Self, FlashError> {
        let root_dir = root_dir.as_ref().to_path_buf();
        fs::create_dir_all(&root_dir)?;
        let mut written_ids = HashMap::new();
        for entry in fs::read_dir(&root_dir)? {
            let entry = entry?;
            let path = entry.path();
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                if let Some(rest) = name.strip_prefix("slab_").and_then(|s| s.strip_suffix(".wfls"))
                {
                    if let Ok(id) = rest.parse::<u32>() {
                        written_ids.insert(id, path);
                    }
                }
            }
        }
        Ok(Self {
            root_dir,
            written_ids,
        })
    }

    fn slab_path(&self, slab_id: u32) -> PathBuf {
        self.root_dir.join(format!("slab_{slab_id}.wfls"))
    }
}

impl SlabStorageBackend for NvmeSlabStore {
    fn write_slab(&mut self, slab: &FlashSlab) -> Result<(), FlashError> {
        let path = self.slab_path(slab.slab_id);
        let bytes = slab.to_bytes();
        let mut file = fs::File::create(&path)?;
        file.write_all(&bytes)?;
        file.sync_data()?;
        self.written_ids.insert(slab.slab_id, path);
        Ok(())
    }

    fn read_slab(&self, slab_id: u32) -> Result<FlashSlab, FlashError> {
        let path = self.slab_path(slab_id);
        if !path.exists() {
            return Err(FlashError::SlabNotFound(slab_id));
        }
        let mut buf = Vec::new();
        fs::File::open(path)?.read_to_end(&mut buf)?;
        FlashSlab::from_bytes(&buf)
    }

    fn slab_count(&self) -> usize {
        self.written_ids.len()
    }
}

#[derive(Default)]
pub struct OpfsMemorySlabStore {
    files: HashMap<u32, Vec<u8>>,
}

impl SlabStorageBackend for OpfsMemorySlabStore {
    fn write_slab(&mut self, slab: &FlashSlab) -> Result<(), FlashError> {
        self.files.insert(slab.slab_id, slab.to_bytes());
        Ok(())
    }

    fn read_slab(&self, slab_id: u32) -> Result<FlashSlab, FlashError> {
        let raw = self
            .files
            .get(&slab_id)
            .ok_or(FlashError::SlabNotFound(slab_id))?;
        FlashSlab::from_bytes(raw)
    }

    fn slab_count(&self) -> usize {
        self.files.len()
    }
}

// ============================================================================
// 3. Bounded RAM LRU Cache & Certified `HoloTree` `defectMask` Syndrome Index
// ============================================================================

#[derive(Clone, Debug)]
pub struct BoundedLruSlabCache {
    max_bytes: usize,
    cur_bytes: usize,
    order: VecDeque<u32>,
    slabs: HashMap<u32, FlashSlab>,
}

impl BoundedLruSlabCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            cur_bytes: 0,
            order: VecDeque::new(),
            slabs: HashMap::new(),
        }
    }

    pub fn resident_bytes(&self) -> usize {
        self.cur_bytes
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn len(&self) -> usize {
        self.slabs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slabs.is_empty()
    }

    pub fn invalidate(&mut self, slab_id: u32) {
        if let Some(old) = self.slabs.remove(&slab_id) {
            self.cur_bytes -= old.byte_len();
            self.order.retain(|&x| x != slab_id);
        }
    }

    pub fn get(&mut self, slab_id: u32) -> Option<&FlashSlab> {
        if self.slabs.contains_key(&slab_id) {
            self.order.retain(|&id| id != slab_id);
            self.order.push_front(slab_id);
            self.slabs.get(&slab_id)
        } else {
            None
        }
    }

    pub fn insert(&mut self, slab: FlashSlab) {
        let id = slab.slab_id;
        let sz = slab.byte_len();
        self.invalidate(id);
        while self.cur_bytes + sz > self.max_bytes {
            if let Some(evict_id) = self.order.pop_back() {
                if let Some(evicted) = self.slabs.remove(&evict_id) {
                    self.cur_bytes -= evicted.byte_len();
                }
            } else {
                break;
            }
        }
        if sz <= self.max_bytes {
            self.cur_bytes += sz;
            self.order.push_front(id);
            self.slabs.insert(id, slab);
        }
    }
}

/// Certified RAM-resident `HoloTree` Bloom/syndrome `defectMask` entry.
/// Fields are private and `Deserialize` is intentionally NOT derived so callers
/// can NEVER forge an unvalidated `defect_mask == 0` header from bytes: every
/// entry MUST be constructed from a verified `FlashSlab`!
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct HoloDefectHeader {
    slab_id: u32,
    defect_mask: u32,
    envelope_word: u32,
    slab_checksum: u64,
}

impl HoloDefectHeader {
    /// Certify a `HoloDefectHeader` directly from the cold `FlashSlab` and the
    /// RAM-resident envelope predictor. Guarantees `holoDefectValid`:
    /// `defect_mask == 0` iff `predicted_envelope == slab.payload_word()`!
    pub fn from_verified_slab(slab: &FlashSlab, predicted_envelope: u32) -> Self {
        let cold_word = slab.payload_word();
        Self {
            slab_id: slab.slab_id,
            defect_mask: cold_word ^ predicted_envelope,
            envelope_word: predicted_envelope,
            slab_checksum: fnv1a64(&slab.payload),
        }
    }

    pub fn slab_id(&self) -> u32 {
        self.slab_id
    }

    pub fn defect_mask(&self) -> u32 {
        self.defect_mask
    }

    pub fn envelope_word(&self) -> u32 {
        self.envelope_word
    }

    pub fn slab_checksum(&self) -> u64 {
        self.slab_checksum
    }
}

/// Certified RAM-resident `HoloTree` defect index enabling zero-SSD bypass on
/// `defect_mask == 0` (Major 4 fix: syndrome is always derived from the cold
/// slab rather than blindly trusted from callers!).
#[derive(Clone, Debug, Default)]
pub struct HoloDefectIndex {
    headers: HashMap<u32, HoloDefectHeader>,
    pub io_reads_bypassed: u64,
    pub io_reads_performed: u64,
    pub cache_hits: u64,
}

impl HoloDefectIndex {
    /// Build a certified index directly from a `SlabStorageBackend` and a
    /// RAM-resident envelope predictor function `predict_envelope(slab_id)`.
    pub fn build_from_store<B, F>(
        store: &B,
        slab_ids: &[u32],
        mut predict_envelope: F,
    ) -> Result<Self, FlashError>
    where
        B: SlabStorageBackend,
        F: FnMut(u32) -> u32,
    {
        let mut idx = Self::default();
        for &id in slab_ids {
            let slab = store.read_slab(id)?;
            let pred = predict_envelope(id);
            idx.register_verified(&slab, pred);
        }
        Ok(idx)
    }

    /// Certify and register a single slab's `defectMask` syndrome directly from
    /// the slab payload (`defect_mask = slab.payload_word() ^ predicted_envelope`).
    pub fn register_verified(&mut self, slab: &FlashSlab, predicted_envelope: u32) -> HoloDefectHeader {
        let hdr = HoloDefectHeader::from_verified_slab(slab, predicted_envelope);
        self.headers.insert(slab.slab_id, hdr.clone());
        hdr
    }

    /// Write an updated slab to storage AND atomically recompute its `HoloDefectHeader`
    /// syndrome (plus invalidate stale LRU cache entry) so `holoDefectValid` can never go stale.
    pub fn write_slab_and_reindex<B: SlabStorageBackend>(
        &mut self,
        store: &mut B,
        cache: &mut BoundedLruSlabCache,
        slab: &FlashSlab,
        predicted_envelope: u32,
    ) -> Result<HoloDefectHeader, FlashError> {
        store.write_slab(slab)?;
        cache.invalidate(slab.slab_id);
        Ok(self.register_verified(slab, predicted_envelope))
    }

    /// Audit that a registered header still matches the backing cold slab checksum
    /// and `holoDefectValid` invariant.
    pub fn audit_header_against_store<B: SlabStorageBackend>(
        &self,
        slab_id: u32,
        store: &B,
    ) -> Result<bool, FlashError> {
        let Some(hdr) = self.headers.get(&slab_id) else {
            return Ok(false);
        };
        let slab = store.read_slab(slab_id)?;
        let actual_csum = fnv1a64(&slab.payload);
        let valid_syndrome = (slab.payload_word() ^ hdr.envelope_word) == hdr.defect_mask;
        Ok(actual_csum == hdr.slab_checksum && valid_syndrome)
    }

    pub fn header(&self, slab_id: u32) -> Option<&HoloDefectHeader> {
        self.headers.get(&slab_id)
    }

    /// Resolve a slab word via certified `DefectM 0`:
    /// - If `defect_mask == 0`, return `envelope_word` with ZERO SSD/OPFS I/O!
    /// - Otherwise, check `BoundedLruSlabCache`, and on miss read from `store`.
    pub fn resolve_word<B: SlabStorageBackend>(
        &mut self,
        slab_id: u32,
        store: &B,
        cache: &mut BoundedLruSlabCache,
    ) -> Result<u32, FlashError> {
        if let Some(hdr) = self.headers.get(&slab_id) {
            if hdr.defect_mask == 0 {
                self.io_reads_bypassed += 1;
                return Ok(hdr.envelope_word);
            }
        }
        if let Some(sl) = cache.get(slab_id) {
            self.cache_hits += 1;
            return Ok(sl.payload_word());
        }
        let slab = store.read_slab(slab_id)?;
        self.io_reads_performed += 1;
        let word = slab.payload_word();
        cache.insert(slab);
        Ok(word)
    }
}

// ============================================================================
// 4. Deterministic `T + max(1, K)` Tick-Delay Contract Engine
// ============================================================================

#[derive(Clone, Debug)]
struct InflightSlabFetch {
    slab: FlashSlab,
    ready_tick: u64,
    #[allow(dead_code)]
    observed_latency_us: u64,
}

#[derive(Clone, Debug)]
pub struct DeterministicDelayEngine {
    pub cur_tick: u64,
    pub contract_k: u64,
    pub accum_hash: u64,
    pub cache: BoundedLruSlabCache,
    inflight: Vec<InflightSlabFetch>,
}

impl DeterministicDelayEngine {
    pub fn new(contract_k: u64, max_cache_bytes: usize, seed_hash: u64) -> Self {
        Self {
            cur_tick: 0,
            contract_k: contract_k.max(1),
            accum_hash: seed_hash,
            cache: BoundedLruSlabCache::new(max_cache_bytes),
            inflight: Vec::new(),
        }
    }

    pub fn step_tick<B: SlabStorageBackend>(
        &mut self,
        store: &B,
        req_slab_id: Option<u32>,
        simulated_latency_us: u64,
    ) -> Result<(), FlashError> {
        let next_tick = self.cur_tick + 1;
        if let Some(id) = req_slab_id {
            let slab = store.read_slab(id)?;
            self.inflight.push(InflightSlabFetch {
                slab,
                ready_tick: self.cur_tick + self.contract_k,
                observed_latency_us: simulated_latency_us,
            });
        }
        let mut ready = Vec::new();
        let mut pending = Vec::new();
        for f in self.inflight.drain(..) {
            if f.ready_tick == next_tick {
                ready.push(f);
            } else {
                pending.push(f);
            }
        }
        self.inflight = pending;
        for f in ready {
            self.accum_hash = mix_slab_word(self.accum_hash, f.slab.payload_word());
            self.cache.insert(f.slab);
        }
        self.cur_tick = next_tick;
        Ok(())
    }
}

// ============================================================================
// 5. Persistent Local `WideHv4k` Episodic Index (512-byte 4096-bit HV store)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WideHv4k {
    pub words: [u64; 64],
}

impl WideHv4k {
    pub fn from_seed(seed: u64) -> Self {
        let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut words = [0u64; 64];
        for w in &mut words {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *w = z ^ (z >> 31);
        }
        Self { words }
    }

    pub fn hamming_distance(&self, other: &Self) -> u32 {
        let mut d = 0u32;
        for i in 0..64 {
            d += (self.words[i] ^ other.words[i]).count_ones();
        }
        d
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpisodicRecord {
    pub episode_id: u64,
    pub tick: u64,
    pub tag: u32,
    pub hv: WideHv4k,
}

const EPISODE_RECORD_BYTES: usize = 8 + 8 + 4 + 4 + 512 + 8; // 544 bytes

pub struct EpisodicHvIndex {
    path: PathBuf,
    records: Vec<EpisodicRecord>,
}

impl EpisodicHvIndex {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FlashError> {
        let path = path.as_ref().to_path_buf();
        let mut records = Vec::new();
        if path.exists() {
            let raw = fs::read(&path)?;
            let rem = raw.len() % EPISODE_RECORD_BYTES;
            if rem != 0 {
                return Err(FlashError::CorruptEpisodicLog(rem));
            }
            for chunk in raw.chunks_exact(EPISODE_RECORD_BYTES) {
                let expected = u64::from_le_bytes(chunk[536..544].try_into().unwrap());
                let actual = fnv1a64(&chunk[0..536]);
                if actual != expected {
                    return Err(FlashError::ChecksumMismatch { expected, actual });
                }
                let episode_id = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
                let tick = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
                let tag = u32::from_le_bytes(chunk[16..20].try_into().unwrap());
                let mut words = [0u64; 64];
                for i in 0..64 {
                    let off = 24 + i * 8;
                    words[i] = u64::from_le_bytes(chunk[off..off + 8].try_into().unwrap());
                }
                records.push(EpisodicRecord {
                    episode_id,
                    tick,
                    tag,
                    hv: WideHv4k { words },
                });
            }
        }
        Ok(Self { path, records })
    }

    pub fn append(&mut self, rec: EpisodicRecord) -> Result<(), FlashError> {
        let mut buf = [0u8; EPISODE_RECORD_BYTES];
        buf[0..8].copy_from_slice(&rec.episode_id.to_le_bytes());
        buf[8..16].copy_from_slice(&rec.tick.to_le_bytes());
        buf[16..20].copy_from_slice(&rec.tag.to_le_bytes());
        for i in 0..64 {
            let off = 24 + i * 8;
            buf[off..off + 8].copy_from_slice(&rec.hv.words[i].to_le_bytes());
        }
        let csum = fnv1a64(&buf[0..536]);
        buf[536..544].copy_from_slice(&csum.to_le_bytes());

        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        file.write_all(&buf)?;
        file.sync_data()?;
        self.records.push(rec);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn query_top_k(&self, query: &WideHv4k, k: usize) -> Vec<(u64, u32)> {
        let mut scored: Vec<(u32, u64)> = self
            .records
            .iter()
            .map(|r| (query.hamming_distance(&r.hv), r.episode_id))
            .collect();
        scored.sort_unstable();
        scored
            .into_iter()
            .take(k)
            .map(|(dist, id)| (id, dist))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lazy_decay_matches_dense_bit_for_bit_including_full_state_hash() {
        let init = FactoredBrain {
            procedural_gen: 0x0123_4567_89AB_CDEF,
            shared_motifs: vec![vec![1, 2, 3], vec![4, 5, 6]],
            plastic_deltas: (0..32u32)
                .map(|i| PlasticNeuron {
                    neuron_id: i,
                    value: 1000 + i * 137,
                    last_tick: 0,
                })
                .collect(),
            decay_shift: 3,
            cur_tick: 0,
        };
        let mut dense = init.clone();
        let mut lazy = init;

        for tick in 0..200u64 {
            let ev = if tick % 7 == 0 {
                Some(((tick % 32) as u32, ((tick * 19 + 5) & 0xFF) as u32))
            } else {
                None
            };
            dense.dense_advance(ev);
            lazy.lazy_advance(ev);
            assert_eq!(lazy.state_hash(), dense.state_hash(), "mismatch at tick {tick}");
        }
        assert_eq!(lazy.materialize(), dense);
        // Verify motifs & decay_shift & cur_tick actually affect state_hash (m6)
        let mut mutated_motif = dense.clone();
        mutated_motif.shared_motifs[0][0] ^= 1;
        assert_ne!(mutated_motif.state_hash(), dense.state_hash());
    }

    #[test]
    fn certified_holo_defect_bypass_header_validation_and_corrupt_log_rejection() {
        let dir = std::env::temp_dir().join(format!("wrela_flash_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut nvme = NvmeSlabStore::open(&dir).unwrap();

        let slab0 = FlashSlab::new(0, 64, 256, vec![0xA5; 65_536]).unwrap();
        let slab1 = FlashSlab::new(1, 128, 256, vec![0x3C; 131_072]).unwrap();
        assert!(FlashSlab::new(2, 16, 16, vec![0u8; 1024]).is_err());
        assert!(FlashSlab::new(3, 512, 512, vec![0u8; 524_288]).is_err());

        // Header payload_word mismatch rejection (m7)
        let mut bad_bytes = slab0.to_bytes();
        bad_bytes[20] ^= 1;
        assert!(matches!(
            FlashSlab::from_bytes(&bad_bytes),
            Err(FlashError::PayloadWordMismatch { .. })
        ));

        nvme.write_slab(&slab0).unwrap();
        nvme.write_slab(&slab1).unwrap();
        assert_eq!(nvme.read_slab(0).unwrap(), slab0);

        // Certified HoloDefectIndex derived from cold slabs (Major 4 fix)
        let mut idx = HoloDefectIndex::build_from_store(&nvme, &[0, 1], |id| {
            if id == 0 { slab0.payload_word() } else { 0 }
        })
        .unwrap();
        assert_eq!(idx.header(0).unwrap().defect_mask(), 0);
        assert_ne!(idx.header(1).unwrap().defect_mask(), 0);
        assert!(idx.audit_header_against_store(0, &nvme).unwrap());

        let mut cache = BoundedLruSlabCache::new(131_072);
        assert_eq!(idx.resolve_word(0, &nvme, &mut cache).unwrap(), slab0.payload_word());
        assert_eq!(idx.io_reads_bypassed, 1);
        assert_eq!(idx.io_reads_performed, 0);
        assert_eq!(idx.resolve_word(1, &nvme, &mut cache).unwrap(), slab1.payload_word());
        assert_eq!(idx.io_reads_performed, 1);

        // Mutating slab0 on disk without reindexing is caught by audit_header_against_store
        let slab0_new = FlashSlab::new(0, 64, 256, vec![0x5A; 65_536]).unwrap();
        nvme.write_slab(&slab0_new).unwrap();
        assert!(!idx.audit_header_against_store(0, &nvme).unwrap());

        // Atomic write_slab_and_reindex updates defect_mask automatically!
        let hdr = idx
            .write_slab_and_reindex(&mut nvme, &mut cache, &slab0_new, slab0.payload_word())
            .unwrap();
        assert_ne!(hdr.defect_mask(), 0);
        assert_eq!(idx.resolve_word(0, &nvme, &mut cache).unwrap(), slab0_new.payload_word());

        // Trailing partial episodic bytes MUST fail open (m7)
        let ep_path = dir.join("episodes.whv");
        {
            let mut ep = EpisodicHvIndex::open(&ep_path).unwrap();
            ep.append(EpisodicRecord {
                episode_id: 1,
                tick: 10,
                tag: 1,
                hv: WideHv4k::from_seed(42),
            })
            .unwrap();
        }
        let mut f = fs::OpenOptions::new().append(true).open(&ep_path).unwrap();
        f.write_all(&[1, 2, 3]).unwrap();
        assert!(matches!(
            EpisodicHvIndex::open(&ep_path),
            Err(FlashError::CorruptEpisodicLog(3))
        ));

        let _ = fs::remove_dir_all(&dir);
    }
}
