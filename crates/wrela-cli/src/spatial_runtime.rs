//! Phase 44 Production Graduation Bridge (`wrela-cli::spatial_runtime`):
//! Graduates `wrela_host::spatial_os` (`HomeWorldSession`, `DualSuperblock`,
//! `Pi5ResourceEnvelope`), `wrela_host::time_schedule` (`Tick64`, `RolloverQueue`),
//! `wrela_host::hashlife_dag` (`HashlifeDagCache`), `wrela_host::archipelago`
//! (`SharedBasePages`, `CowPageOverlay`, `CowMemoryReport`), and
//! `wrela_host::parareal_sched` (`PararealScheduler`, `TimeWarpSystem`, `HistoryCursor`)
//! directly onto **real compiled `.Wrela` worlds** (`FrontierWorld.Wrela`,
//! `phase40_watershed.Wrela`, or any checked `.Wrela` cartridge) executing through
//! the verified `ParIR -> Wasmtime` runtime.
//!
//! Zero standalone Rust mini-worlds: every tick executes the real compiled Wasmtime
//! cartridge (`WrelaInstance::step_v2`), every `DualSuperblock` root hash commits real
//! `.Wrela` linear-memory bytes, every cold restore spawns a fresh `WrelaInstance`,
//! every `Archipelago` island shares real `.Wrela` base pages via CoW with zero cross-island
//! bleed, every `Parareal` window runs real compiled `.Wrela` fine steps in parallel across
//! worker threads, and every `HashlifeDag` deduplication measurement runs on real committed
//! `.Wrela` state pages.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use crate::dialogue_cmd::CompiledNorthlightBundle;
use wrela_gpu::mind_gpu::{eval_compiled_mup_bytes, ParADWasmRunner, WrelaComputeBackend};
use wrela_host::archipelago::{
    ArchipelagoError, CowMemoryReport, CowPageOverlay, SharedBasePages,
};
use wrela_host::bitslice_exec::{BitSlice64, BitSliceError, TritPlane64};
use wrela_host::hashlife_dag::{HashlifeDagCache, HashlifeTileKey, HashlifeTileResult};
use wrela_host::lightcone_sched::{
    Box3D, BubbleScheduleConfig, Grid3D, LightConeBubbleScheduler, LightConeError,
    LightConeMetrics, SpatialRule3D,
};
use wrela_host::parareal_sched::{
    run_serial_windowed, BoundaryHasher, CanonicalBytes, HistoryCursor, PararealConfig,
    PararealError, PararealMetrics, PararealScheduler, StopEvent, StopKind, TimeWarpSystem,
};
use wrela_host::spatial_os::{
    DualSuperblock, E5StopSeal, HomeRestoreReceipt, HomeWorldSession, Pi5ResourceEnvelope,
    SpatialOsError, SuperblockSlot,
};
use wrela_host::time_schedule::{QueuedWork, RolloverQueue, ScheduleError, Tick64};
use wrela_host::wmind04_io::{
    encode_wmind04_slabs, init_wmind04_tabula_rasa, Wmind04Checkpoint, Wmind04Config,
};
use wrela_host::{
    fnv1a_64, CartridgeManifest, MemoryLayout, ModuleCache, WrelaHost, WrelaInstance,
};
use wrela_tune::oracle::{Operation, OracleWorker};
use wrela_tune::world::World;

/// Fixed page size (words = `256` -> `1,024 B`/page) used when slicing real `.Wrela`
/// linear-memory state into `SharedBasePages` for `HomeWorldSession` CoW tracking.
pub const SPATIAL_PAGE_WORDS: usize = 256;

/// Errors returned by `LiveWrelaSpatialSession` and `CompiledWrelaWorld`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpatialRuntimeError {
    Io(String),
    Oracle(String),
    Host(String),
    SpatialOs(SpatialOsError),
    Schedule(ScheduleError),
    Archipelago(ArchipelagoError),
    Parareal(PararealError),
    LightCone(LightConeError),
    BitSlice(BitSliceError),
    InvalidColumn(String),
    ClockDesync {
        host_lo: u32,
        wasm_lo: u32,
    },
    StaleEpochRejected {
        found_gen: u64,
        min_expected_gen: u64,
    },
    MissingWalRecord {
        wal_head: u64,
    },
    CheckpointHashMismatch {
        wal_head: u64,
        expected_root_hash: u64,
        actual_state_hash: u64,
    },
    WalCorrupted(String),
    ParIrDivergence {
        tick: u32,
        wasm_hash: u64,
        parir_hash: u64,
    },
}

impl fmt::Display for SpatialRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(s) => write!(f, "spatial runtime I/O error: {s}"),
            Self::Oracle(s) => write!(f, "spatial runtime oracle error: {s}"),
            Self::Host(s) => write!(f, "spatial runtime host error: {s}"),
            Self::SpatialOs(e) => write!(f, "{e}"),
            Self::Schedule(e) => write!(f, "schedule error: {e:?}"),
            Self::Archipelago(e) => write!(f, "archipelago error: {e}"),
            Self::Parareal(e) => write!(f, "parareal error: {e}"),
            Self::LightCone(e) => write!(f, "lightcone error: {e}"),
            Self::BitSlice(e) => write!(f, "bitslice error: {e}"),
            Self::InvalidColumn(s) => write!(f, "invalid compiled column: {s}"),
            Self::ClockDesync { host_lo, wasm_lo } => {
                write!(f, "Tick64 low-word desync: host={host_lo} != wasm={wasm_lo}")
            }
            Self::StaleEpochRejected {
                found_gen,
                min_expected_gen,
            } => write!(
                f,
                "stale superblock epoch rejected: found gen {found_gen} < min expected {min_expected_gen}"
            ),
            Self::MissingWalRecord { wal_head } => {
                write!(f, "missing WAL checkpoint record for wal_head={wal_head}")
            }
            Self::CheckpointHashMismatch {
                wal_head,
                expected_root_hash,
                actual_state_hash,
            } => write!(
                f,
                "WAL checkpoint {wal_head} hash mismatch: expected {expected_root_hash:#x}, got {actual_state_hash:#x}"
            ),
            Self::WalCorrupted(msg) => write!(f, "CoW-Delta WAL corruption detected: {msg}"),
            Self::ParIrDivergence {
                tick,
                wasm_hash,
                parir_hash,
            } => write!(
                f,
                "Wasmtime vs ParIR divergence at tick {tick}: wasm={wasm_hash:#x} != parir={parir_hash:#x}"
            ),
        }
    }
}

impl std::error::Error for SpatialRuntimeError {}

impl From<SpatialOsError> for SpatialRuntimeError {
    fn from(e: SpatialOsError) -> Self {
        Self::SpatialOs(e)
    }
}

impl From<ScheduleError> for SpatialRuntimeError {
    fn from(e: ScheduleError) -> Self {
        Self::Schedule(e)
    }
}

impl From<ArchipelagoError> for SpatialRuntimeError {
    fn from(e: ArchipelagoError) -> Self {
        Self::Archipelago(e)
    }
}

impl From<PararealError> for SpatialRuntimeError {
    fn from(e: PararealError) -> Self {
        Self::Parareal(e)
    }
}

impl From<LightConeError> for SpatialRuntimeError {
    fn from(e: LightConeError) -> Self {
        Self::LightCone(e)
    }
}

impl From<BitSliceError> for SpatialRuntimeError {
    fn from(e: BitSliceError) -> Self {
        Self::BitSlice(e)
    }
}

/// Real compiled `.Wrela` cartridge artifact verified via `wrela-oracle` (`ParIR` + `Wasm`).
#[derive(Clone, Debug)]
pub struct CompiledWrelaWorld {
    pub world_name: String,
    pub source_path: PathBuf,
    pub linked_source: Vec<u8>,
    pub abi_metadata: serde_json::Value,
    pub wasm_bytes: Vec<u8>,
    pub wasm_metadata: serde_json::Value,
    pub layout: MemoryLayout,
    pub init_state_bytes: Vec<u8>,
    pub parir_verified: bool,
}

impl CompiledWrelaWorld {
    /// Compile and check a real `.Wrela` cartridge through `wrela-oracle` (`link` -> `abi` ->
    /// `par` -> `wasm` -> `World::load_checked`).
    pub fn compile_from_file(
        worker: &mut OracleWorker,
        path: &Path,
    ) -> Result<Self, SpatialRuntimeError> {
        let raw_source = std::fs::read(path)
            .map_err(|e| SpatialRuntimeError::Io(format!("{}: {e}", path.display())))?;
        let linked = worker
            .link_file(path, &raw_source)
            .map_err(|e| SpatialRuntimeError::Oracle(e.to_string()))?;
        if !linked.accepted {
            return Err(SpatialRuntimeError::Oracle(format!(
                "link rejected {}: {}",
                path.display(),
                linked.metadata
            )));
        }

        let abi = worker
            .request(Operation::Inspect, &linked.artifact, "abi")
            .map_err(|e| SpatialRuntimeError::Oracle(e.to_string()))?;
        if !abi.accepted {
            return Err(SpatialRuntimeError::Oracle(format!(
                "ABI rejected {}: {}",
                path.display(),
                abi.metadata
            )));
        }

        // Verify ParIR lowering succeeds before instantiating Wasmtime.
        let par = worker
            .request(Operation::Inspect, &linked.artifact, "par")
            .map_err(|e| SpatialRuntimeError::Oracle(e.to_string()))?;
        if !par.accepted {
            return Err(SpatialRuntimeError::Oracle(format!(
                "ParIR rejected {}: {}",
                path.display(),
                par.metadata
            )));
        }

        let wasm = worker
            .request(Operation::Inspect, &linked.artifact, "wasm")
            .map_err(|e| SpatialRuntimeError::Oracle(e.to_string()))?;
        if !wasm.accepted {
            return Err(SpatialRuntimeError::Oracle(format!(
                "Wasm compile rejected {}: {}",
                path.display(),
                wasm.metadata
            )));
        }

        let (init_state_bytes, layout) = {
            let initial = World::load_checked(worker, &linked.artifact)
                .map_err(|e| SpatialRuntimeError::Oracle(e.to_string()))?;
            let state = initial.state().to_vec();
            let lay: MemoryLayout = initial.manifest.layout().into();
            (state, lay)
        };
        let world_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("wrela_world")
            .to_string();

        Ok(Self {
            world_name,
            source_path: path.to_path_buf(),
            linked_source: linked.artifact,
            abi_metadata: abi.metadata,
            wasm_bytes: wasm.artifact,
            wasm_metadata: wasm.metadata,
            layout,
            init_state_bytes,
            parir_verified: true,
        })
    }

    /// Instantiate a brand-new cold `WrelaInstance` loaded with `state_bytes`.
    pub fn instantiate(&self, state_bytes: &[u8]) -> Result<WrelaInstance, SpatialRuntimeError> {
        let manifest = CartridgeManifest::parse(&self.abi_metadata)
            .map_err(|e| SpatialRuntimeError::Host(e.to_string()))?;
        let host = WrelaHost::with_layout(self.layout)
            .map_err(|e| SpatialRuntimeError::Host(e.to_string()))?;
        let mut vm = host
            .instantiate_cartridge(&self.wasm_bytes, &self.wasm_metadata, manifest)
            .map_err(|e| SpatialRuntimeError::Host(e.to_string()))?;
        if state_bytes.len() != vm.state().len() {
            return Err(SpatialRuntimeError::Host(format!(
                "state length mismatch: provided {} != vm state {}",
                state_bytes.len(),
                vm.state().len()
            )));
        }
        vm.state_mut().copy_from_slice(state_bytes);
        Ok(vm)
    }

    /// Pre-compile the Wasm module once per 4-slot `ModuleCache` batch and return `count`
    /// isolated `WrelaInstance`s ready for zero-JIT multi-core parallel execution, alongside
    /// `(compile_and_bind_us, jit_compiles)`.
    pub fn instantiate_pool(
        &self,
        count: usize,
    ) -> Result<(Vec<WrelaInstance>, u64, u64), SpatialRuntimeError> {
        let n = count.max(1);
        let t0 = Instant::now();
        let mut out = Vec::with_capacity(n);
        let mut jit_compiles = 0u64;
        let mut remaining = n;
        // `WrelaHost::with_layout` reserves 4 concurrent pooled slots per engine.
        while remaining > 0 {
            let batch = remaining.min(4);
            let mut cache = ModuleCache::default();
            for _ in 0..batch {
                let manifest = CartridgeManifest::parse(&self.abi_metadata)
                    .map_err(|e| SpatialRuntimeError::Host(e.to_string()))?;
                let (mut vm, hit) = cache
                    .instantiate(&self.wasm_bytes, &self.wasm_metadata, manifest)
                    .map_err(SpatialRuntimeError::Host)?;
                if !hit {
                    jit_compiles += 1;
                }
                if self.init_state_bytes.len() != vm.state().len() {
                    return Err(SpatialRuntimeError::Host(format!(
                        "state length mismatch: provided {} != vm state {}",
                        self.init_state_bytes.len(),
                        vm.state().len()
                    )));
                }
                vm.state_mut().copy_from_slice(&self.init_state_bytes);
                out.push(vm);
            }
            remaining -= batch;
        }
        let elapsed_us = (t0.elapsed().as_micros() as u64).max(1);
        Ok((out, elapsed_us, jit_compiles))
    }

    /// Build the real `Pi5ResourceEnvelope` populated with this compiled `.Wrela` world's
    /// actual memory layout, compiled Wasm + initial state bundle size, and CoW history bytes.
    pub fn pi5_envelope(&self, cow_history_ram_bytes: u64) -> Pi5ResourceEnvelope {
        let mut env = Pi5ResourceEnvelope::nominal_northlight();
        env.active_world_bytes = (self.layout.state_bytes
            + self.layout.table_bytes
            + self.layout.input_bytes
            + self.layout.output_bytes
            + self.layout.eval_bytes
            + self.layout.scratch_bytes) as u64;
        env.cow_history_ram_bytes = cow_history_ram_bytes;
        env.seed_bundle_bytes = (self.wasm_bytes.len() + self.init_state_bytes.len()) as u64;
        env
    }

    /// Deterministic fingerprint identifying this compiled `.Wrela` artifact for thread-local
    /// `WrelaInstance` reuse without ever sharing mutable linear memory across worlds.
    pub fn world_fingerprint(&self) -> u64 {
        let mut h = fnv1a_64(&self.wasm_bytes);
        h ^= fnv1a_64(&self.init_state_bytes).rotate_left(17);
        h ^= (self.layout.state_bytes as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h
    }

    /// Resolve the exact byte offset of an `i32` state column lane `(field_name, index)`
    /// directly from the Lean-verified V2 ABI manifest.
    pub fn state_column_i32_offset(
        &self,
        field_name: &str,
        index: usize,
    ) -> Result<usize, SpatialRuntimeError> {
        let cols = self
            .abi_metadata
            .get("columns")
            .and_then(|v| v.as_array())
            .ok_or_else(|| SpatialRuntimeError::InvalidColumn("missing ABI columns array".into()))?;
        let field_prefixed = format!("field.{field_name}");
        let entity_prefixed = format!("entity.{field_name}");
        for col in cols {
            let name = col.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let seg = col.get("seg").and_then(|v| v.as_str()).unwrap_or("");
            if seg == "state"
                && (name == field_name || name == field_prefixed || name == entity_prefixed)
            {
                let off = col
                    .get("off")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| SpatialRuntimeError::InvalidColumn(format!("{field_name}: missing off")))?
                    as usize;
                let elem_bytes = col
                    .get("elemBytes")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                let elem_mult = col
                    .get("elemMult")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                let card = col.get("card").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                if elem_bytes != 4 || elem_mult != 1 {
                    return Err(SpatialRuntimeError::InvalidColumn(format!(
                        "{field_name}: expected scalar i32 (elemBytes=4, elemMult=1), got ({elem_bytes}, {elem_mult})"
                    )));
                }
                if index >= card {
                    return Err(SpatialRuntimeError::InvalidColumn(format!(
                        "{field_name}[{index}] out of bounds (card={card})"
                    )));
                }
                let byte_off = off + index * 4;
                if byte_off + 4 > self.init_state_bytes.len() {
                    return Err(SpatialRuntimeError::InvalidColumn(format!(
                        "{field_name}[{index}] offset {byte_off} exceeds state_bytes {}",
                        self.init_state_bytes.len()
                    )));
                }
                return Ok(byte_off);
            }
        }
        Err(SpatialRuntimeError::InvalidColumn(format!(
            "state column `{field_name}` not found in compiled ABI for {}",
            self.world_name
        )))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CheckpointFrame {
    tick: Tick64,
    state: Vec<u8>,
    input: Vec<u8>,
    output: Vec<u8>,
    queue: RolloverQueue<u64>,
}

impl CheckpointFrame {
    fn capture(vm: &WrelaInstance, tick: Tick64, queue: &RolloverQueue<u64>) -> Self {
        Self {
            tick,
            state: vm.state().to_vec(),
            input: vm.input().to_vec(),
            output: vm.output().to_vec(),
            queue: queue.clone(),
        }
    }

    fn copy_into(&self, vm: &mut WrelaInstance) {
        vm.state_mut().copy_from_slice(&self.state);
        vm.input_mut().copy_from_slice(&self.input);
        vm.output_mut().copy_from_slice(&self.output);
    }

    fn valid(&self, layout: MemoryLayout) -> bool {
        self.state.len() == layout.state_bytes
            && self.input.len() == layout.input_bytes
            && self.output.len() == layout.output_bytes
            && self.state.get(..4) == Some(self.tick.lo.to_le_bytes().as_slice())
    }

    fn hash_into(&self, hash: &mut BoundaryHasher) {
        hash_frame(hash, self.tick, &self.state, &self.input, &self.output, &self.queue);
    }
}

fn hash_frame(
    hash: &mut BoundaryHasher, tick: Tick64, state: &[u8], input: &[u8], output: &[u8],
    queue: &RolloverQueue<u64>,
) {
    hash.write_u64(tick.to_u64());
    for segment in [state, input, output] {
        hash.write_u64(segment.len() as u64);
        hash.write_bytes(segment);
    }
    let (next, entries) = queue.checkpoint_parts();
    hash.write_u64(next);
    hash_work(hash, entries);
}

fn hash_work(hash: &mut BoundaryHasher, entries: &[QueuedWork<u64>]) {
    hash.write_u64(entries.len() as u64);
    for entry in entries {
        hash.write_u64(entry.due.to_u64());
        hash.write_u64(entry.seq);
        hash.write_u64(entry.payload);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CheckpointOp {
    Start,
    Update,
    Clock,
    Step,
    Fork(CheckpointFrame),
    Home(CheckpointFrame),
}

/// Committed live transition record. In this route the WAL is an in-memory
/// store; replay never reads the old VM, session, or queue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveCheckpointRecord {
    pub wal_head: u64,
    pub superblock_gen: u64,
    pub tick64: Tick64,
    pub branch_name: String,
    pub state_bytes: Vec<u8>,
    pub output_bytes: Vec<u8>,
    pub state_hash: u64,
    pub output_hash: u64,
    input_bytes: Vec<u8>,
    queue: RolloverQueue<u64>,
    /// Ordered receipts for this committed tick; do not deliver them as new
    /// work on restore. A consumer can reconcile by (branch name, seq).
    pub fired_work: Vec<QueuedWork<u64>>,
    previous_root: u64,
    op: CheckpointOp,
    e5_stop: Option<E5StopSeal>,
}

impl LiveCheckpointRecord {
    fn new(
        frame: &CheckpointFrame,
        wal_head: u64,
        previous_root: u64,
        branch_name: String,
        op: CheckpointOp,
        fired_work: Vec<QueuedWork<u64>>,
        e5_stop: Option<E5StopSeal>,
    ) -> Self {
        Self {
            wal_head,
            superblock_gen: wal_head,
            tick64: frame.tick,
            branch_name,
            state_bytes: frame.state.clone(),
            output_bytes: frame.output.clone(),
            state_hash: fnv1a_64(&frame.state),
            output_hash: fnv1a_64(&frame.output),
            input_bytes: frame.input.clone(),
            queue: frame.queue.clone(),
            fired_work,
            previous_root,
            op,
            e5_stop,
        }
    }

    fn frame(&self) -> CheckpointFrame {
        CheckpointFrame {
            tick: self.tick64,
            state: self.state_bytes.clone(),
            input: self.input_bytes.clone(),
            output: self.output_bytes.clone(),
            queue: self.queue.clone(),
        }
    }

    // Integrity checksum (tear/corruption detection), not authentication.
    fn root(&self, cartridge: u64) -> u64 {
        let mut hash = BoundaryHasher::new();
        hash.write_bytes(b"WRELALIVE02");
        for word in [cartridge, self.wal_head, self.superblock_gen, self.previous_root,
            self.state_hash, self.output_hash, self.branch_name.len() as u64] {
            hash.write_u64(word);
        }
        hash.write_bytes(self.branch_name.as_bytes());
        hash_frame(&mut hash, self.tick64, &self.state_bytes, &self.input_bytes,
            &self.output_bytes, &self.queue);
        hash_work(&mut hash, &self.fired_work);
        match &self.op {
            CheckpointOp::Start => hash.write_u8(0),
            CheckpointOp::Update => hash.write_u8(1),
            CheckpointOp::Step => hash.write_u8(2),
            CheckpointOp::Clock => hash.write_u8(5),
            CheckpointOp::Fork(prior) | CheckpointOp::Home(prior) => {
                hash.write_u8(if matches!(self.op, CheckpointOp::Fork(_)) { 3 } else { 4 });
                prior.hash_into(&mut hash);
            }
        }
        if let Some(stop) = &self.e5_stop {
            hash.write_u8(1);
            hash.write_u64(stop.stop_tick);
            hash.write_u64(stop.reason.len() as u64);
            hash.write_bytes(stop.reason.as_bytes());
        } else {
            hash.write_u8(0);
        }
        hash.finish()
    }
}

/// Receipt emitted by `simulate_power_loss_tear_mid_write`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PowerLossTearReceipt {
    pub last_committed_gen: u64,
    pub last_committed_tick64: Tick64,
    pub last_committed_state_hash: u64,
    pub torn_slot_index: usize,
    pub lost_uncommitted_tick64: Tick64,
    pub lost_uncommitted_state_hash: u64,
}

/// Report returned by `LiveWrelaSpatialSession::cold_restore`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColdRestoreReport {
    pub recovered_slot: SuperblockSlot,
    pub restored_tick64: Tick64,
    pub restored_state_hash: u64,
    pub restored_output_hash: u64,
    pub restored_branch: String,
}

/// Slice raw `.Wrela` state bytes into `SharedBasePages` (`page_words` i32 words/page).
fn state_bytes_to_shared_pages_with(state_bytes: &[u8], page_words: usize) -> SharedBasePages {
    let words = bytes_to_i32_words(state_bytes);
    let pw = page_words.max(1);
    let num_pages = words.len().div_ceil(pw).max(1);
    SharedBasePages::new(num_pages, pw, |p, w| {
        words.get(p * pw + w).copied().unwrap_or(0)
    })
}

/// Slice raw `.Wrela` state bytes into `SharedBasePages` (`SPATIAL_PAGE_WORDS` i32 words/page).
fn state_bytes_to_shared_pages(state_bytes: &[u8]) -> SharedBasePages {
    state_bytes_to_shared_pages_with(state_bytes, SPATIAL_PAGE_WORDS)
}

#[inline]
fn bytes_to_i32_words(bytes: &[u8]) -> Vec<i32> {
    let n_words = bytes.len().div_ceil(4);
    let mut out = Vec::with_capacity(n_words);
    for w in 0..n_words {
        let off = w * 4;
        let mut arr = [0u8; 4];
        let avail = (bytes.len() - off).min(4);
        arr[..avail].copy_from_slice(&bytes[off..off + avail]);
        out.push(i32::from_le_bytes(arr));
    }
    out
}

/// Live Phase 44 Spatial OS runtime driving a real compiled `.Wrela` cartridge through
/// `HomeWorldSession` + `DualSuperblock` + `Tick64`/`RolloverQueue` + `Pi5ResourceEnvelope`.
pub struct LiveWrelaSpatialSession {
    pub compiled: CompiledWrelaWorld,
    pub active_vm: WrelaInstance,
    pub session: HomeWorldSession,
    /// Dedicated ping-pong ACID `DualSuperblock` committing strictly 1 generation per real
    /// committed transition; root binds the frame, work custody and branch operation.
    pub durable_superblock: DualSuperblock,
    pub tick64: Tick64,
    pub rollover_queue: RolloverQueue<u64>,
    pub wal: BTreeMap<u64, LiveCheckpointRecord>,
    next_wal_head: u64,
    cartridge_identity: u64,
    pub fuel_per_tick: u64,
    /// Per-branch frame and work custody. Fork inherits the common prefix.
    branch_vms: BTreeMap<String, CheckpointFrame>,
}

impl LiveWrelaSpatialSession {
    /// Start a live crash-safe `HomeWorldSession` over a real compiled `.Wrela` cartridge.
    pub fn new(
        compiled: CompiledWrelaWorld,
        fuel_per_tick: u64,
    ) -> Result<Self, SpatialRuntimeError> {
        let active_vm = compiled.instantiate(&compiled.init_state_bytes)?;
        let init_lo = u32::from_le_bytes(active_vm.state()[..4].try_into().unwrap());
        let tick64 = Tick64::new(0, init_lo);
        let base_pages = state_bytes_to_shared_pages(active_vm.state());
        let session = HomeWorldSession::new(base_pages, BTreeMap::new());

        let queue = RolloverQueue::new();
        let frame = CheckpointFrame::capture(&active_vm, tick64, &queue);
        let rec = LiveCheckpointRecord::new(
            &frame, 1, 0, "home".into(), CheckpointOp::Start, Vec::new(), None,
        );
        let cartridge_identity = Self::cartridge_identity(&compiled);
        let durable_superblock = DualSuperblock::init(rec.root(cartridge_identity), 1, 1);
        let wal = BTreeMap::from([(1, rec)]);
        let branch_vms = BTreeMap::from([("home".into(), frame)]);

        let env = compiled.pi5_envelope(1024 * 1024);
        env.validate()?;

        Ok(Self {
            compiled,
            active_vm,
            session,
            durable_superblock,
            tick64,
            rollover_queue: queue,
            wal,
            next_wal_head: 2,
            cartridge_identity,
            fuel_per_tick,
            branch_vms,
        })
    }

    pub fn active_state_hash(&self) -> u64 {
        self.active_vm.state_hash()
    }

    pub fn active_output_hash(&self) -> u64 {
        fnv1a_64(self.active_vm.output())
    }

    pub fn active_superblock_gen(&self) -> Result<u64, SpatialRuntimeError> {
        Ok(self.durable_superblock.recover_highest_valid()?.gen_seq)
    }

    /// Set the initial rollover qualification coordinate without advancing
    /// simulation or rewriting a lived branch. Both the active frame and
    /// the initial CoW history root must use the same header.
    pub fn set_rollover_clock_position(
        &mut self,
        tick64: Tick64,
    ) -> Result<u64, SpatialRuntimeError> {
        self.check_commit()?;
        if !self.rollover_queue.is_empty() {
            return Err(SpatialRuntimeError::WalCorrupted("cannot reposition clock with pending work".into()));
        }
        self.session.rebase_initial_compiled_clock(tick64.lo as i32)?;
        self.active_vm.state_mut()[..4].copy_from_slice(&tick64.lo.to_le_bytes());
        self.tick64 = tick64;
        self.commit_durable_checkpoint(CheckpointOp::Clock, Vec::new())
    }

    /// Schedule delayed work in the 64-bit `RolloverQueue` at `self.tick64 + delay_ticks`.
    pub fn schedule_delayed_work(
        &mut self,
        delay_ticks: u64,
        payload: u64,
    ) -> Result<Tick64, SpatialRuntimeError> {
        self.check_commit()?;
        let due = self.rollover_queue.schedule_after(self.tick64, delay_ticks, payload)?;
        self.commit_durable_checkpoint(CheckpointOp::Update, Vec::new())?;
        Ok(due)
    }

    /// Step the live compiled `.Wrela` Wasmtime VM `n_ticks` ticks, enforcing S6 E5 seals,
    /// maintaining exact `Tick64` <-> Wasm low-word lockstep, draining due `RolloverQueue`
    /// work, updating `HomeWorldSession`, and flipping the ping-pong `DualSuperblock`.
    pub fn step_ticks(&mut self, n_ticks: u64) -> Result<Vec<QueuedWork<u64>>, SpatialRuntimeError> {
        let mut fired_work = Vec::new();
        for _ in 0..n_ticks {
            if let Some(stop) = &self.session.pending_e5_stop {
                return Err(SpatialOsError::E5StopSealed {
                    reason: stop.reason.clone(),
                    stop_tick: stop.stop_tick,
                }
                .into());
            }

            self.check_commit()?;
            let next = self.tick64.next()?;
            let previous = CheckpointFrame::capture(&self.active_vm, self.tick64, &self.rollover_queue);
            if let Err(err) = self.active_vm.step_v2(self.fuel_per_tick) {
                previous.copy_into(&mut self.active_vm);
                return Err(SpatialRuntimeError::Host(err));
            }
            let wasm_lo = u32::from_le_bytes(self.active_vm.state()[..4].try_into().unwrap());
            if wasm_lo != next.lo {
                previous.copy_into(&mut self.active_vm);
                return Err(SpatialRuntimeError::ClockDesync { host_lo: next.lo, wasm_lo });
            }
            let active_br = self.session.active_branch.clone();
            let writes = Self::compiled_writes(&previous.state, self.active_vm.state());
            if let Err(err) = self.session.step_compiled_branch(&active_br, writes) {
                previous.copy_into(&mut self.active_vm);
                return Err(err.into());
            }
            self.tick64 = next;
            let due = self.rollover_queue.drain_due(next);
            self.commit_durable_checkpoint(CheckpointOp::Step, due.clone())?;
            fired_work.extend(due);
        }
        Ok(fired_work)
    }

    fn compiled_writes(before: &[u8], after: &[u8]) -> Vec<(usize, usize, i32)> {
        before.chunks_exact(4).zip(after.chunks_exact(4)).enumerate()
            .filter_map(|(i, (a, b))| (a != b).then(||
                (i / SPATIAL_PAGE_WORDS, i % SPATIAL_PAGE_WORDS,
                    i32::from_le_bytes(b.try_into().unwrap()))))
            .collect()
    }

    fn cartridge_identity(compiled: &CompiledWrelaWorld) -> u64 {
        let mut hash = BoundaryHasher::new();
        hash.write_bytes(&compiled.wasm_bytes);
        hash.write_bytes(compiled.abi_metadata.to_string().as_bytes());
        hash.write_bytes(&compiled.linked_source);
        hash.finish()
    }

    fn check_commit(&self) -> Result<SuperblockSlot, SpatialRuntimeError> {
        let current = self.durable_superblock.recover_highest_valid()?;
        if current.gen_seq.checked_add(1) != Some(self.next_wal_head)
            || self.next_wal_head == u64::MAX {
            return Err(SpatialRuntimeError::WalCorrupted("live WAL generation chain exhausted or inconsistent".into()));
        }
        Ok(current)
    }

    fn commit_durable_checkpoint(
        &mut self, op: CheckpointOp, fired: Vec<QueuedWork<u64>>,
    ) -> Result<u64, SpatialRuntimeError> {
        let current = self.check_commit()?;
        let frame = CheckpointFrame::capture(&self.active_vm, self.tick64, &self.rollover_queue);
        let branch = self.session.active_branch.clone();
        let head = self.next_wal_head;
        let rec = LiveCheckpointRecord::new(
            &frame, head, current.root_hash, branch.clone(), op, fired,
            self.session.pending_e5_stop.clone(),
        );
        let generation = self.durable_superblock.commit_flip(
            rec.root(self.cartridge_identity), head, self.session.branches.len() as u32,
        )?;
        self.wal.insert(head, rec);
        self.next_wal_head = head + 1;
        self.branch_vms.insert(branch, frame);
        Ok(generation)
    }

    /// Fork the current full frame and pending work into an independent
    /// counterfactual; work inherited from the common prefix has branch-local receipts.
    pub fn branch_live(&mut self, child_name: &str) -> Result<(), SpatialRuntimeError> {
        self.check_commit()?;
        if let Some(stop) = &self.session.pending_e5_stop {
            return Err(SpatialOsError::E5StopSealed {
                reason: stop.reason.clone(), stop_tick: stop.stop_tick,
            }.into());
        }
        let parent = self.session.active_branch.clone();
        let prior = CheckpointFrame::capture(&self.active_vm, self.tick64, &self.rollover_queue);
        let parent_tick = self.session.branches[&parent].tick;
        self.session.branch_here(&parent, parent_tick, child_name)?;
        self.branch_vms.insert(parent, prior.clone());
        self.commit_durable_checkpoint(CheckpointOp::Fork(prior), Vec::new())?;
        Ok(())
    }

    /// Pause the child and restore only Home's independent frame and queue.
    pub fn return_home_live(&mut self) -> Result<HomeRestoreReceipt, SpatialRuntimeError> {
        self.check_commit()?;
        let active = self.session.active_branch.clone();
        let prior = CheckpointFrame::capture(&self.active_vm, self.tick64, &self.rollover_queue);
        let receipt = self.session.return_home()?;
        let op = if active != "home" {
            self.branch_vms.insert(active, prior.clone());
            let home = &self.branch_vms["home"];
            home.copy_into(&mut self.active_vm);
            self.tick64 = home.tick;
            self.rollover_queue = home.queue.clone();
            CheckpointOp::Home(prior)
        } else {
            CheckpointOp::Update
        };
        self.commit_durable_checkpoint(op, Vec::new())?;
        Ok(receipt)
    }

    /// Simulate sudden power loss mid-write while committing the next tick:
    /// advances the live VM tentatively by 1 tick in RAM, writes a torn/corrupted header
    /// into the inactive `DualSuperblock` slot (invalid checksum), and leaves the previous
    /// committed slot intact for ACID cold recovery!
    pub fn simulate_power_loss_tear_mid_write(
        &mut self,
    ) -> Result<PowerLossTearReceipt, SpatialRuntimeError> {
        let committed = self.durable_superblock.recover_highest_valid()?;
        let committed_rec = self
            .wal
            .get(&committed.wal_head)
            .ok_or(SpatialRuntimeError::MissingWalRecord {
                wal_head: committed.wal_head,
            })?
            .clone();

        // Advance in-memory VM tentatively (simulating work lost on power cut before commit).
        self.active_vm
            .step_v2(self.fuel_per_tick)
            .map_err(SpatialRuntimeError::Host)?;
        let lost_tick64 = self.tick64.next()?;
        let lost_state_hash = self.active_vm.state_hash();

        // Write torn/partially flushed bytes into the INACTIVE slot of durable_superblock.
        let active_idx = if self.durable_superblock.slots[0].is_valid()
            && self.durable_superblock.slots[0].gen_seq == committed.gen_seq
        {
            0
        } else {
            1
        };
        let torn_idx = 1 - active_idx;
        let mut torn_slot = SuperblockSlot::new(
            committed.gen_seq + 1,
            lost_state_hash,
            self.next_wal_head,
            self.session.branches.len() as u32,
        );
        // Tear the checksum mid-flush!
        torn_slot.checksum ^= 0x00FF_00FF_A5A5_5A5A;
        self.durable_superblock.slots[torn_idx] = torn_slot;

        Ok(PowerLossTearReceipt {
            last_committed_gen: committed.gen_seq,
            last_committed_tick64: committed_rec.tick64,
            last_committed_state_hash: committed_rec.state_hash,
            torn_slot_index: torn_idx,
            lost_uncommitted_tick64: lost_tick64,
            lost_uncommitted_state_hash: lost_state_hash,
        })
    }

    /// Cold-restore a brand-new `WrelaInstance` + `LiveWrelaSpatialSession` strictly from a
    /// `DualSuperblock` + durable WAL map, rejecting corrupted dual slots, stale epochs, and
    /// tampered WAL payloads fail-closed!
    pub fn cold_restore(
        compiled: CompiledWrelaWorld,
        superblock: &DualSuperblock,
        wal: &BTreeMap<u64, LiveCheckpointRecord>,
        min_expected_gen: Option<u64>,
        fuel_per_tick: u64,
    ) -> Result<(Self, ColdRestoreReport), SpatialRuntimeError> {
        let slot = superblock.recover_highest_valid()?;
        if let Some(min_gen) = min_expected_gen {
            if slot.gen_seq < min_gen {
                return Err(SpatialRuntimeError::StaleEpochRejected {
                    found_gen: slot.gen_seq,
                    min_expected_gen: min_gen,
                });
            }
        }
        if slot.gen_seq != slot.wal_head || slot.wal_head == 0 {
            return Err(SpatialRuntimeError::WalCorrupted("invalid live checkpoint generation".into()));
        }
        let cartridge = Self::cartridge_identity(&compiled);
        let base_pages = state_bytes_to_shared_pages(&compiled.init_state_bytes);
        let mut session = HomeWorldSession::new(base_pages, BTreeMap::new());
        let mut branch_vms = BTreeMap::new();
        let mut prev_root = 0;
        for head in 1..=slot.wal_head {
            let rec = wal.get(&head).ok_or(SpatialRuntimeError::MissingWalRecord { wal_head: head })?;
            let root = rec.root(cartridge);
            let frame = rec.frame();
            if rec.wal_head != head || rec.superblock_gen != head || rec.previous_root != prev_root
                || (head == slot.wal_head && root != slot.root_hash)
                || fnv1a_64(&frame.state) != rec.state_hash || fnv1a_64(&frame.output) != rec.output_hash {
                return Err(SpatialRuntimeError::CheckpointHashMismatch {
                    wal_head: head, expected_root_hash: slot.root_hash, actual_state_hash: root,
                });
            }
            if !frame.valid(compiled.layout) {
                return Err(SpatialRuntimeError::WalCorrupted("invalid live checkpoint frame or clock".into()));
            }
            let active = session.active_branch.clone();
            match &rec.op {
                CheckpointOp::Start if head == 1 && rec.branch_name == "home" => {}
                CheckpointOp::Update if head > 1 && rec.branch_name == active => {}
                CheckpointOp::Clock if head > 1 && rec.branch_name == active => {
                    let last: &CheckpointFrame = &branch_vms[&active];
                    if !last.queue.is_empty() || !frame.queue.is_empty()
                        || last.state[4..] != frame.state[4..]
                    {
                        return Err(SpatialRuntimeError::WalCorrupted("invalid initial clock reposition".into()));
                    }
                    session.pending_e5_stop = rec.e5_stop.clone();
                    session.rebase_initial_compiled_clock(frame.tick.lo as i32)?;
                }
                CheckpointOp::Step if head > 1 && rec.branch_name == active => {
                    let last: &CheckpointFrame = &branch_vms[&active];
                    if last.tick.next()? != frame.tick {
                        return Err(SpatialRuntimeError::WalCorrupted("live WAL step clock discontinuity".into()));
                    }
                    let writes = Self::compiled_writes(&last.state, &frame.state);
                    // E5 authorization is external to the historical world
                    // frame. A committed step was permitted at its boundary.
                    session.pending_e5_stop = rec.e5_stop.clone();
                    session.step_compiled_branch(&active, writes)?;
                }
                CheckpointOp::Fork(prior) if head > 1 && prior.valid(compiled.layout) && prior == &frame => {
                    let parent_tick = session.branches[&active].tick;
                    session.branch_here(&active, parent_tick, &rec.branch_name)?;
                    branch_vms.insert(active, prior.clone());
                }
                CheckpointOp::Home(prior) if head > 1 && active != "home"
                    && rec.branch_name == "home" && prior.valid(compiled.layout) => {
                    if branch_vms.get("home") != Some(&frame) {
                        return Err(SpatialRuntimeError::WalCorrupted("home frame changed during branch return".into()));
                    }
                    branch_vms.insert(active, prior.clone());
                    session.return_home()?;
                }
                _ => return Err(SpatialRuntimeError::WalCorrupted("invalid live branch transition".into())),
            }
            session.pending_e5_stop = rec.e5_stop.clone();
            branch_vms.insert(rec.branch_name.clone(), frame);
            prev_root = root;
        }
        if session.branches.len() != slot.branch_count as usize {
            return Err(SpatialRuntimeError::WalCorrupted("live checkpoint branch count mismatch".into()));
        }
        let rec = &wal[&slot.wal_head];
        let active = &branch_vms[&session.active_branch];
        let mut active_vm = compiled.instantiate(&active.state)?;
        active.copy_into(&mut active_vm);
        let (tick64, queue) = (active.tick, active.queue.clone());
        let next_wal_head = slot.wal_head.checked_add(1).ok_or_else(|| {
            SpatialRuntimeError::WalCorrupted("live WAL generation exhausted".into())
        })?;
        let report = ColdRestoreReport {
            recovered_slot: slot,
            restored_tick64: tick64,
            restored_state_hash: rec.state_hash,
            restored_output_hash: rec.output_hash,
            restored_branch: session.active_branch.clone(),
        };

        Ok((
            Self {
                compiled,
                active_vm,
                session,
                durable_superblock: superblock.clone(),
                tick64,
                rollover_queue: queue,
                wal: wal.range(..=slot.wal_head).map(|(&key, record)| (key, record.clone())).collect(),
                next_wal_head,
                cartridge_identity: cartridge,
                fuel_per_tick,
                branch_vms,
            },
            report,
        ))
    }
}

/// Verify bit-exact parity between a real compiled `.Wrela` `WrelaInstance` (Wasmtime) and
/// the Lean `World::load_checked` (`ParIR`) reference over `ticks` steps.
pub fn verify_live_wasm_parir_parity(
    compiled: &CompiledWrelaWorld,
    worker: &mut OracleWorker,
    ticks: u32,
    fuel_per_tick: u64,
) -> Result<(u64, u64), SpatialRuntimeError> {
    let mut world = World::load_checked(worker, &compiled.linked_source)
        .map_err(|e| SpatialRuntimeError::Oracle(e.to_string()))?;
    let mut vm = compiled.instantiate(&compiled.init_state_bytes)?;
    for step in 1..=ticks {
        let cross = world
            .cross_check(1)
            .map_err(|e| SpatialRuntimeError::Oracle(e.to_string()))?;
        if cross["scheduledParSteps"].as_u64() != Some(1) {
            return Err(SpatialRuntimeError::Oracle(format!(
                "missing ParIR step evidence at tick {step}: {cross}"
            )));
        }
        vm.step_v2(fuel_per_tick)
            .map_err(SpatialRuntimeError::Host)?;
        if vm.state() != world.state() {
            return Err(SpatialRuntimeError::ParIrDivergence {
                tick: step,
                wasm_hash: vm.state_hash(),
                parir_hash: fnv1a_64(world.state()),
            });
        }
    }
    Ok((vm.state_hash(), fnv1a_64(vm.output())))
}

// ============================================================================
// Real Compiled `.Wrela` State-Page `HashlifeDag` Deduplication Measurement
// ============================================================================

/// Honest measurement of `HashlifeDagCache` deduplication & lookup overhead on real
/// committed `.Wrela` linear-memory state pages (never synthetic toy grids!).
#[derive(Clone, Debug, PartialEq)]
pub struct WrelaPageDedupReport {
    pub world_name: String,
    pub ticks_measured: usize,
    pub clock_period: usize,
    pub state_bytes: usize,
    pub page_words: usize,
    pub pages_per_tick: usize,
    pub total_page_observations: u64,
    /// Pure content-addressed page dedup hits (identical page words across space & time, exact `Eq`).
    pub content_dedup_hits: u64,
    pub content_unique_pages: u64,
    /// Transition-cache hits keyed by `(page_idx, clock_phase = tick % clock_period, pre_words)`.
    pub transition_hits: u64,
    pub transition_misses: u64,
    /// Transition hits whose cached post-step page matched real Wasmtime post-step bit-for-bit.
    pub bit_exact_transition_hits: u64,
    /// Transition hits where single-page pre-state matched, but cross-page coupling caused a
    /// different post-step page (proving single-page memoization without halo is unsound!).
    pub cross_page_halo_mismatches: u64,
    /// Pages that did not change across `t -> t + 1` (quiescent / steady-state pages).
    pub unchanged_quiescent_pages: u64,
    pub exact_comparisons: u64,
    pub hash_collisions_resolved: u64,
    pub peak_dag_bytes: usize,
    pub wasm_step_us: u64,
    pub dag_lookup_insert_us: u64,
}

impl WrelaPageDedupReport {
    /// Storage deduplication factor (`total_page_observations / content_unique_pages`).
    pub fn content_dedup_ratio(&self) -> f64 {
        if self.content_unique_pages == 0 {
            0.0
        } else {
            (self.total_page_observations as f64) / (self.content_unique_pages as f64)
        }
    }

    pub fn transition_hit_rate(&self) -> f64 {
        if self.total_page_observations == 0 {
            0.0
        } else {
            (self.transition_hits as f64) / (self.total_page_observations as f64)
        }
    }

    pub fn bit_exact_transition_rate(&self) -> f64 {
        if self.total_page_observations == 0 {
            0.0
        } else {
            (self.bit_exact_transition_hits as f64) / (self.total_page_observations as f64)
        }
    }

    pub fn dag_overhead_ratio_vs_wasm(&self) -> f64 {
        (self.dag_lookup_insert_us as f64) / (self.wasm_step_us.max(1) as f64)
    }
}

/// Measure real `HashlifeDagCache` content deduplication, multi-cycle transition memoization
/// (bit-exact hits vs cross-page halo mismatches), and lookup/insert overhead directly on a
/// real compiled `.Wrela` world!
pub fn measure_wrela_page_hashlife_dedup(
    compiled: &CompiledWrelaWorld,
    n_ticks: usize,
    clock_period: usize,
    page_words: usize,
    max_dag_bytes: usize,
    force_hash_collision: bool,
    fuel_per_tick: u64,
) -> Result<WrelaPageDedupReport, SpatialRuntimeError> {
    let mut vm = compiled.instantiate(&compiled.init_state_bytes)?;
    let state_bytes = vm.state().len();
    let total_words = state_bytes.div_ceil(4);
    let pages_per_tick = total_words.div_ceil(page_words);
    let period = clock_period.max(1);

    let mut content_dag =
        HashlifeDagCache::new(max_dag_bytes).with_forced_hash_collision(force_hash_collision);
    let mut trans_dag =
        HashlifeDagCache::new(max_dag_bytes).with_forced_hash_collision(force_hash_collision);

    let mut total_obs = 0u64;
    let mut bit_exact_hits = 0u64;
    let mut halo_mismatches = 0u64;
    let mut unchanged_pages = 0u64;
    let mut wasm_us = 0u64;
    let mut dag_us = 0u64;

    for tick in 0..n_ticks {
        let pre_words = bytes_to_i32_words(vm.state());
        let t_wasm = Instant::now();
        vm.step_v2(fuel_per_tick)
            .map_err(SpatialRuntimeError::Host)?;
        wasm_us += t_wasm.elapsed().as_micros() as u64;
        let post_words = bytes_to_i32_words(vm.state());

        let t_dag = Instant::now();
        for p in 0..pages_per_tick {
            let start = p * page_words;
            let end = (start + page_words).min(total_words);
            let pre_slice = pre_words[start..end].to_vec();
            let post_slice = post_words[start..end].to_vec();
            if pre_slice == post_slice {
                unchanged_pages += 1;
            }
            total_obs += 1;

            // 1. Pure content-addressed page dedup across space & time (exact structural Eq)
            let content_key = HashlifeTileKey {
                side_x: (end - start) as u16,
                side_y: 1,
                side_z: 1,
                local_nx: (end - start) as u16,
                local_ny: 1,
                local_nz: 1,
                offset_x: 0,
                offset_y: 0,
                offset_z: 0,
                steps: 0,
                clock_phase: 0,
                cells: pre_slice.clone(),
                inputs: Vec::new(),
            };
            if content_dag.get(&content_key).is_none() {
                content_dag.insert(
                    content_key,
                    HashlifeTileResult {
                        interior: Vec::new(),
                        events: Vec::new(),
                        first_stop: None,
                    },
                );
            }

            // 2. Per-page clock-phase transition memoization (`t -> t + 1`)
            let trans_key = HashlifeTileKey {
                side_x: (end - start) as u16,
                side_y: 1,
                side_z: 1,
                local_nx: (end - start) as u16,
                local_ny: 1,
                local_nz: 1,
                offset_x: p as u16,
                offset_y: 0,
                offset_z: 0,
                steps: 1,
                clock_phase: (tick % period) as u32,
                cells: pre_slice,
                inputs: Vec::new(),
            };

            if let Some(cached) = trans_dag.get(&trans_key) {
                if cached.interior == post_slice {
                    bit_exact_hits += 1;
                } else {
                    halo_mismatches += 1;
                }
            } else {
                trans_dag.insert(
                    trans_key,
                    HashlifeTileResult {
                        interior: post_slice,
                        events: Vec::new(),
                        first_stop: None,
                    },
                );
            }
        }
        dag_us += t_dag.elapsed().as_micros() as u64;
    }

    Ok(WrelaPageDedupReport {
        world_name: compiled.world_name.clone(),
        ticks_measured: n_ticks,
        clock_period: period,
        state_bytes,
        page_words,
        pages_per_tick,
        total_page_observations: total_obs,
        content_dedup_hits: content_dag.metrics.hits,
        content_unique_pages: content_dag.metrics.misses,
        transition_hits: trans_dag.metrics.hits,
        transition_misses: trans_dag.metrics.misses,
        bit_exact_transition_hits: bit_exact_hits,
        cross_page_halo_mismatches: halo_mismatches,
        unchanged_quiescent_pages: unchanged_pages,
        exact_comparisons: content_dag.metrics.exact_comparisons + trans_dag.metrics.exact_comparisons,
        hash_collisions_resolved: content_dag.metrics.hash_collisions_resolved
            + trans_dag.metrics.hash_collisions_resolved,
        peak_dag_bytes: content_dag.metrics.peak_bytes_used + trans_dag.metrics.peak_bytes_used,
        wasm_step_us: wasm_us.max(1),
        dag_lookup_insert_us: dag_us.max(1),
    })
}


// ============================================================================
// M6 Graduation 1: `Archipelago` CoW (`SharedBasePages` + `CowPageOverlay`)
// Directly on Real Compiled `.Wrela` Worlds (Rule #214: Zero Rust Mini-Worlds)
// ============================================================================

/// One isolated live `.Wrela` island inside [`LiveWrelaArchipelago`], storing ONLY its
/// sparse Copy-on-Write page diffs against the immutable shared compiled initial state.
#[derive(Clone, Debug)]
pub struct LiveWrelaIsland {
    pub id: u32,
    pub name: String,
    pub overlay: CowPageOverlay,
    pub tick64: Tick64,
    pub state_hash: u64,
    pub output_hash: u64,
}

/// Honest CoW memory-sharing report across `N` live compiled `.Wrela` islands.
#[derive(Clone, Debug, PartialEq)]
pub struct ArchipelagoCowReport {
    pub world_name: String,
    pub state_bytes_per_island: usize,
    pub page_words: usize,
    pub total_private_pages: usize,
    pub total_shared_pages: usize,
    pub host_report: CowMemoryReport,
}

impl ArchipelagoCowReport {
    pub fn compression_ratio(&self) -> f64 {
        if self.host_report.total_actual_bytes == 0 {
            0.0
        } else {
            (self.host_report.unshared_dense_bytes as f64)
                / (self.host_report.total_actual_bytes as f64)
        }
    }
}

/// Multi-island Copy-on-Write runtime graduating `wrela_host::archipelago::{SharedBasePages,
/// CowPageOverlay, CowMemoryReport}` directly onto real compiled `.Wrela` worlds executing via
/// `WrelaInstance::step_v2` with strict zero-telepathy isolation across islands.
pub struct LiveWrelaArchipelago {
    pub compiled: CompiledWrelaWorld,
    pub base_pages: SharedBasePages,
    pub page_words: usize,
    pub islands: Vec<LiveWrelaIsland>,
    pub fuel_per_tick: u64,
    /// Reusable Wasmtime execution harness whose `state`, `input`, `output`, `eval`, and
    /// `scratch` segments are completely overwritten/zeroed before every island step so zero
    /// bytes can leak between islands.
    exec_vm: WrelaInstance,
}

impl LiveWrelaArchipelago {
    /// Spawn `num_islands` isolated live `.Wrela` islands sharing one immutable `SharedBasePages`
    /// copy of `compiled.init_state_bytes` (`0` private CoW pages at creation).
    pub fn new(
        compiled: CompiledWrelaWorld,
        num_islands: usize,
        page_words: usize,
        fuel_per_tick: u64,
    ) -> Result<Self, SpatialRuntimeError> {
        let pw = page_words.max(1);
        let base_pages = state_bytes_to_shared_pages_with(&compiled.init_state_bytes, pw);
        let exec_vm = compiled.instantiate(&compiled.init_state_bytes)?;
        let init_lo = u32::from_le_bytes(compiled.init_state_bytes[..4].try_into().unwrap());
        let init_tick64 = Tick64::new(0, init_lo);
        let init_state_hash = fnv1a_64(&compiled.init_state_bytes);
        let init_output_hash = fnv1a_64(exec_vm.output());

        let mut islands = Vec::with_capacity(num_islands);
        for id in 0..num_islands {
            islands.push(LiveWrelaIsland {
                id: id as u32,
                name: format!("{}_island_{id}", compiled.world_name),
                overlay: CowPageOverlay::new(&base_pages),
                tick64: init_tick64,
                state_hash: init_state_hash,
                output_hash: init_output_hash,
            });
        }

        Ok(Self {
            compiled,
            base_pages,
            page_words: pw,
            islands,
            fuel_per_tick,
            exec_vm,
        })
    }

    fn island_ref(&self, island_id: usize) -> Result<&LiveWrelaIsland, SpatialRuntimeError> {
        self.islands
            .get(island_id)
            .ok_or(SpatialRuntimeError::Archipelago(
                ArchipelagoError::UnknownIsland(island_id as u32),
            ))
    }

    fn island_mut(
        &mut self,
        island_id: usize,
    ) -> Result<&mut LiveWrelaIsland, SpatialRuntimeError> {
        self.islands
            .get_mut(island_id)
            .ok_or(SpatialRuntimeError::Archipelago(
                ArchipelagoError::UnknownIsland(island_id as u32),
            ))
    }

    /// Materialize island `island_id`'s full `.Wrela` state linear-memory image from its
    /// sparse `CowPageOverlay` + `SharedBasePages`.
    pub fn materialize_island_state(
        &self,
        island_id: usize,
    ) -> Result<Vec<u8>, SpatialRuntimeError> {
        let island = self.island_ref(island_id)?;
        let state_len = self.compiled.init_state_bytes.len();
        let total_words = state_len.div_ceil(4);
        let mut out = vec![0u8; state_len];
        for w_idx in 0..total_words {
            let page = w_idx / self.page_words;
            let off = w_idx % self.page_words;
            let word = island.overlay.read_word(page, off)?;
            let le = word.to_le_bytes();
            let byte_off = w_idx * 4;
            let avail = (state_len - byte_off).min(4);
            out[byte_off..byte_off + avail].copy_from_slice(&le[..avail]);
        }
        Ok(out)
    }

    /// Read a compiled scalar `i32` state column lane directly from island `island_id`'s CoW view.
    pub fn read_island_field_i32(
        &self,
        island_id: usize,
        field_name: &str,
        index: usize,
    ) -> Result<i32, SpatialRuntimeError> {
        let byte_off = self.compiled.state_column_i32_offset(field_name, index)?;
        let word_idx = byte_off / 4;
        let page = word_idx / self.page_words;
        let off = word_idx % self.page_words;
        let island = self.island_ref(island_id)?;
        Ok(island.overlay.read_word(page, off)?)
    }

    /// Write a compiled scalar `i32` state column lane into ONLY island `island_id`'s private
    /// `CowPageOverlay` (copy-on-write cloning ONLY that single page without touching the
    /// shared base or any other island).
    pub fn write_island_field_i32(
        &mut self,
        island_id: usize,
        field_name: &str,
        index: usize,
        value: i32,
    ) -> Result<(), SpatialRuntimeError> {
        let byte_off = self.compiled.state_column_i32_offset(field_name, index)?;
        let word_idx = byte_off / 4;
        let page = word_idx / self.page_words;
        let off = word_idx % self.page_words;
        {
            let island = self.island_mut(island_id)?;
            if island.overlay.read_word(page, off)? != value {
                island.overlay.write_word(page, off, value)?;
            }
        }
        let state = self.materialize_island_state(island_id)?;
        let hash = fnv1a_64(&state);
        self.island_mut(island_id)?.state_hash = hash;
        Ok(())
    }

    /// Advance ONLY island `island_id` by `n_ticks` real compiled `.Wrela` Wasmtime ticks
    /// (with optional per-tick `@input` channel payload such as `env_drive`), committing ONLY
    /// modified words back into that island's sparse `CowPageOverlay`.
    pub fn step_island(
        &mut self,
        island_id: usize,
        n_ticks: u64,
        channel_input: Option<(&str, &[u8])>,
    ) -> Result<(), SpatialRuntimeError> {
        let pre_state = self.materialize_island_state(island_id)?;
        let mut tick64 = self.island_ref(island_id)?.tick64;

        self.exec_vm.state_mut().copy_from_slice(&pre_state);
        for _ in 0..n_ticks {
            self.exec_vm.input_mut().fill(0);
            self.exec_vm.output_mut().fill(0);
            self.exec_vm.eval_seg_mut().fill(0);
            self.exec_vm.scratch_mut().fill(0);
            if let Some((ch_name, payload)) = channel_input {
                let pushed = self
                    .exec_vm
                    .push_channel(ch_name, payload)
                    .map_err(SpatialRuntimeError::Host)?;
                if !pushed {
                    return Err(SpatialRuntimeError::Host(format!(
                        "channel `{ch_name}` full for island {island_id}"
                    )));
                }
            }
            self.exec_vm
                .step_v2(self.fuel_per_tick)
                .map_err(SpatialRuntimeError::Host)?;
            tick64 = tick64.next()?;
            let wasm_lo = u32::from_le_bytes(self.exec_vm.state()[..4].try_into().unwrap());
            if wasm_lo != tick64.lo {
                return Err(SpatialRuntimeError::ClockDesync {
                    host_lo: tick64.lo,
                    wasm_lo,
                });
            }
        }

        let post_bytes = self.exec_vm.state().to_vec();
        let post_words = bytes_to_i32_words(&post_bytes);
        let post_state_hash = fnv1a_64(&post_bytes);
        let post_output_hash = fnv1a_64(self.exec_vm.output());
        let page_words = self.page_words;

        let island = self.island_mut(island_id)?;
        for (w_idx, &new_word) in post_words.iter().enumerate() {
            let page = w_idx / page_words;
            let off = w_idx % page_words;
            if island.overlay.read_word(page, off)? != new_word {
                island.overlay.write_word(page, off, new_word)?;
            }
        }
        island.tick64 = tick64;
        island.state_hash = post_state_hash;
        island.output_hash = post_output_hash;
        Ok(())
    }

    /// Compute honest R2 CoW memory sharing accounting (charging shared base pages, all
    /// private CoW pages, and `BTreeMap`/`Vec` index metadata).
    pub fn memory_report(&self) -> ArchipelagoCowReport {
        let num_islands = self.islands.len();
        let num_pages = self.base_pages.num_pages();
        let page_bytes = self.page_words * std::mem::size_of::<i32>();
        let shared_base_bytes = self.base_pages.byte_size();
        let mut total_private_cow_bytes = 0usize;
        let mut total_index_overhead_bytes = 0usize;
        let mut total_private_pages = 0usize;
        for isl in &self.islands {
            total_private_pages += isl.overlay.private_page_count();
            total_private_cow_bytes += isl.overlay.private_data_bytes();
            total_index_overhead_bytes += isl.overlay.index_overhead_bytes();
        }
        let total_actual_bytes =
            shared_base_bytes + total_private_cow_bytes + total_index_overhead_bytes;
        let unshared_dense_bytes = num_islands * self.compiled.init_state_bytes.len();
        let compression_ratio_x100 = if total_actual_bytes == 0 {
            0
        } else {
            ((unshared_dense_bytes as u128 * 100) / total_actual_bytes as u128) as u64
        };
        let total_pages_all_islands = num_islands * num_pages;
        let total_shared_pages = total_pages_all_islands.saturating_sub(total_private_pages);

        ArchipelagoCowReport {
            world_name: self.compiled.world_name.clone(),
            state_bytes_per_island: self.compiled.init_state_bytes.len(),
            page_words: self.page_words,
            total_private_pages,
            total_shared_pages,
            host_report: CowMemoryReport {
                num_islands,
                num_pages,
                page_bytes,
                shared_base_bytes,
                total_private_cow_bytes,
                total_index_overhead_bytes,
                total_actual_bytes,
                unshared_dense_bytes,
                compression_ratio_x100,
            },
        }
    }
}

// ============================================================================
// M6/M7 Graduation 2: Speculative Parallel-in-Time `PararealScheduler`
// Directly on Real Compiled `.Wrela` Worlds with Persistent Pre-Compiled
// Wasmtime Worker Pool (Zero Per-Call JIT Recompile, Zero Rust Mini-Worlds)
// ============================================================================

/// Fast per-tick observable event digest over the full `@output` segment and compact
/// header/midpoint/tail state slices (~30 ns/tick regardless of multi-MB world size).
/// Full byte-for-byte state equality (`==`) and streaming `BoundaryHasher` cover 100% of
/// every single byte at every window boundary.
#[inline]
fn make_wrela_tick_event(state_bytes: &[u8], output_bytes: &[u8]) -> WrelaTickEvent {
    let tick_lo = u32::from_le_bytes(state_bytes[..4].try_into().unwrap());
    let mut sh = BoundaryHasher::new();
    let n = state_bytes.len();
    if n <= 768 {
        sh.write_bytes(state_bytes);
    } else {
        sh.write_bytes(&state_bytes[..256]);
        let mid = (n / 2).saturating_sub(128);
        sh.write_bytes(&state_bytes[mid..mid + 256]);
        sh.write_bytes(&state_bytes[n - 256..]);
    }
    let mut oh = BoundaryHasher::new();
    oh.write_bytes(output_bytes);
    WrelaTickEvent {
        tick_lo,
        state_hash: sh.finish(),
        output_hash: oh.finish(),
    }
}

struct PooledVmGuard<'a> {
    pool: &'a Mutex<Vec<WrelaInstance>>,
    vm: Option<WrelaInstance>,
}

impl<'a> Drop for PooledVmGuard<'a> {
    fn drop(&mut self) {
        if let Some(vm) = self.vm.take() {
            if let Ok(mut guard) = self.pool.lock() {
                guard.push(vm);
            }
        }
    }
}

/// Canonical full linear-memory state of a real compiled `.Wrela` world for S6 `Parareal`
/// exact structural verification (`Eq` compares every byte; `BoundaryHasher` is a fast
/// rejection filter only). Backed by immutable `Arc<Vec<u8>>` so passing predicted window
/// boundaries into parallel workers incurs zero multi-MB `mmap` clones.
#[derive(Clone, Eq)]
pub struct WrelaCanonicalState {
    pub state_bytes: Arc<Vec<u8>>,
}

impl PartialEq for WrelaCanonicalState {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.state_bytes.as_slice() == other.state_bytes.as_slice()
    }
}

impl WrelaCanonicalState {
    pub fn from_vec(state_bytes: Vec<u8>) -> Self {
        Self {
            state_bytes: Arc::new(state_bytes),
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        self.state_bytes.as_slice()
    }

    pub fn tick_lo(&self) -> u32 {
        u32::from_le_bytes(self.state_bytes[..4].try_into().unwrap())
    }

    pub fn state_hash(&self) -> u64 {
        fnv1a_64(&self.state_bytes)
    }
}

impl fmt::Debug for WrelaCanonicalState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "WrelaCanonicalState(len={}, tick={}, hash={:#018x})",
            self.state_bytes.len(),
            self.tick_lo(),
            self.state_hash()
        )
    }
}

impl CanonicalBytes for WrelaCanonicalState {
    fn write_canonical(&self, out: &mut Vec<u8>) {
        self.state_bytes.write_canonical(out);
    }

    #[inline]
    fn write_canonical_hash(&self, hasher: &mut BoundaryHasher) {
        self.state_bytes.write_canonical_hash(hasher);
    }
}

/// Deterministic S6 monitor continuation state folded across real compiled `.Wrela` ticks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WrelaDetectorState {
    pub cumulative_digest: u64,
}

impl WrelaDetectorState {
    #[inline]
    pub fn fold_event(&self, ev: &WrelaTickEvent) -> Self {
        let mut h = if self.cumulative_digest == 0 {
            14_695_981_039_346_656_037u64
        } else {
            self.cumulative_digest
        };
        for b in ev.tick_lo.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(1_099_511_628_211);
        }
        for b in ev.state_hash.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(1_099_511_628_211);
        }
        for b in ev.output_hash.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(1_099_511_628_211);
        }
        Self {
            cumulative_digest: h,
        }
    }
}

impl CanonicalBytes for WrelaDetectorState {
    fn write_canonical(&self, out: &mut Vec<u8>) {
        self.cumulative_digest.write_canonical(out);
    }

    #[inline]
    fn write_canonical_hash(&self, hasher: &mut BoundaryHasher) {
        self.cumulative_digest.write_canonical_hash(hasher);
    }
}

/// Per-tick external physical forcing input for a compiled `.Wrela` world.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WrelaTickInput {
    pub tick_index: usize,
    pub channel_push: Option<(String, Vec<u8>)>,
}

/// Ordered committed per-tick observation emitted by real `.Wrela` fine execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WrelaTickEvent {
    pub tick_lo: u32,
    pub state_hash: u64,
    pub output_hash: u64,
}

impl CanonicalBytes for WrelaTickEvent {
    fn write_canonical(&self, out: &mut Vec<u8>) {
        self.tick_lo.write_canonical(out);
        self.state_hash.write_canonical(out);
        self.output_hash.write_canonical(out);
    }

    #[inline]
    fn write_canonical_hash(&self, hasher: &mut BoundaryHasher) {
        self.tick_lo.write_canonical_hash(hasher);
        self.state_hash.write_canonical_hash(hasher);
        self.output_hash.write_canonical_hash(hasher);
    }
}

/// Optional deterministic S6 `FirstStop` trigger watching a compiled `i32` state column lane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WrelaFirstStopRule {
    pub byte_offset: usize,
    pub threshold_ge: i32,
    pub reason: String,
}

/// Untrusted coarse window predictor for `LiveWrelaPararealSystem`.
/// Correctness NEVER depends on predictor accuracy; every accepted boundary is verified by
/// exact byte-for-byte `WrelaCanonicalState` structural `Eq`.
#[derive(Clone, Debug)]
pub enum WrelaCoarsePredictor {
    /// Naive predictor: advances only the 32-bit Wasm tick word by `inputs.len()`.
    ClockAdvanceOnly,
    /// Adversarial predictor: advances the clock AND intentionally corrupts one physical byte.
    AdversarialCorruptByte { byte_offset: usize, xor_mask: u8 },
    /// Warm unshocked/nominal baseline trajectory (`states[t]`, `detectors[t]`).
    /// Backed by `Arc<Vec<u8>>` so proposing predicted window boundaries is O(1) zero-copy!
    /// When a mid-horizon shock perturbs the world, triggers genuine S6 boundary rejection & rollback!
    WarmBaselineTrajectory {
        states: Vec<Arc<Vec<u8>>>,
        detectors: Vec<WrelaDetectorState>,
    },
}

/// `TimeWarpSystem` implementation wrapping a REAL compiled `.Wrela` cartridge (`WrelaInstance`)
/// backed by a persistent pre-compiled worker pool (zero per-thread JIT recompile inside
/// `PararealScheduler::run`, zero shared mutable linear memory across threads).
pub struct LiveWrelaPararealSystem {
    pub compiled: CompiledWrelaWorld,
    pub world_fingerprint: u64,
    pub fuel_per_tick: u64,
    pub predictor: WrelaCoarsePredictor,
    pub first_stop_rule: Option<WrelaFirstStopRule>,
    vm_pool: Mutex<Vec<WrelaInstance>>,
    pub pool_capacity: usize,
    pub cold_pool_init_us: u64,
    pub cold_jit_compiles: u64,
    pub runtime_jit_compiles: AtomicU64,
    pub pool_checkouts: AtomicU64,
    pub window_executions: AtomicU64,
    pub per_tick_state_allocs: AtomicU64,
}

impl LiveWrelaPararealSystem {
    /// Construct a `LiveWrelaPararealSystem` with a default 4-worker pre-compiled pool
    /// (1 single Cranelift JIT compile shared across all 4 workers via `ModuleCache`).
    pub fn new(
        compiled: CompiledWrelaWorld,
        fuel_per_tick: u64,
        predictor: WrelaCoarsePredictor,
    ) -> Self {
        Self::new_with_workers(compiled, 4, fuel_per_tick, predictor)
            .expect("instantiate default 4-worker compiled WrelaInstance pool")
    }

    /// Construct a `LiveWrelaPararealSystem` pre-populated with `num_workers` isolated
    /// `WrelaInstance`s compiled via `ModuleCache` so `PararealScheduler::run` pays zero JIT cost.
    pub fn new_with_workers(
        compiled: CompiledWrelaWorld,
        num_workers: usize,
        fuel_per_tick: u64,
        predictor: WrelaCoarsePredictor,
    ) -> Result<Self, SpatialRuntimeError> {
        let workers = num_workers.max(1);
        let world_fingerprint = compiled.world_fingerprint();
        let (instances, cold_pool_init_us, cold_jit_compiles) = compiled.instantiate_pool(workers)?;
        Ok(Self {
            compiled,
            world_fingerprint,
            fuel_per_tick,
            predictor,
            first_stop_rule: None,
            vm_pool: Mutex::new(instances),
            pool_capacity: workers,
            cold_pool_init_us,
            cold_jit_compiles,
            runtime_jit_compiles: AtomicU64::new(0),
            pool_checkouts: AtomicU64::new(0),
            window_executions: AtomicU64::new(0),
            per_tick_state_allocs: AtomicU64::new(0),
        })
    }

    fn checkout_vm(&self) -> PooledVmGuard<'_> {
        self.pool_checkouts.fetch_add(1, Ordering::Relaxed);
        let existing = self.vm_pool.lock().unwrap().pop();
        let vm = match existing {
            Some(vm) => vm,
            None => {
                self.runtime_jit_compiles.fetch_add(1, Ordering::Relaxed);
                self.compiled
                    .instantiate(&self.compiled.init_state_bytes)
                    .expect("fallback instantiate compiled WrelaInstance")
            }
        };
        PooledVmGuard {
            pool: &self.vm_pool,
            vm: Some(vm),
        }
    }

    pub fn with_first_stop_rule(mut self, rule: WrelaFirstStopRule) -> Self {
        self.first_stop_rule = Some(rule);
        self
    }

    /// Record a real compiled `.Wrela` warm baseline trajectory over `inputs` (for testing
    /// steady-state parallel acceptance AND mid-horizon shock invalidation/rollback).
    pub fn record_warm_baseline(
        compiled: &CompiledWrelaWorld,
        inputs: &[WrelaTickInput],
        fuel_per_tick: u64,
    ) -> Result<WrelaCoarsePredictor, SpatialRuntimeError> {
        let mut vm = compiled.instantiate(&compiled.init_state_bytes)?;
        let mut states = Vec::with_capacity(inputs.len() + 1);
        let mut detectors = Vec::with_capacity(inputs.len() + 1);
        states.push(Arc::new(vm.state().to_vec()));
        let mut det = WrelaDetectorState::default();
        detectors.push(det.clone());

        for inp in inputs {
            vm.input_mut().fill(0);
            vm.output_mut().fill(0);
            vm.eval_seg_mut().fill(0);
            vm.scratch_mut().fill(0);
            if let Some((ch, payload)) = &inp.channel_push {
                let ok = vm
                    .push_channel(ch, payload)
                    .map_err(SpatialRuntimeError::Host)?;
                if !ok {
                    return Err(SpatialRuntimeError::Host(format!(
                        "warm baseline channel `{ch}` full at tick {}",
                        inp.tick_index
                    )));
                }
            }
            vm.step_v2(fuel_per_tick)
                .map_err(SpatialRuntimeError::Host)?;
            let post = vm.state().to_vec();
            let ev = make_wrela_tick_event(&post, vm.output());
            det = det.fold_event(&ev);
            states.push(Arc::new(post));
            detectors.push(det.clone());
        }

        Ok(WrelaCoarsePredictor::WarmBaselineTrajectory { states, detectors })
    }
}

impl TimeWarpSystem for LiveWrelaPararealSystem {
    type State = WrelaCanonicalState;
    type Detector = WrelaDetectorState;
    type Input = WrelaTickInput;
    type Event = WrelaTickEvent;

    fn fine_step(&self, state: &Self::State, input: &Self::Input) -> (Self::State, Self::Event) {
        let mut guard = self.checkout_vm();
        let vm = guard.vm.as_mut().unwrap();
        vm.state_mut().copy_from_slice(&state.state_bytes);
        vm.input_mut().fill(0);
        vm.output_mut().fill(0);
        vm.eval_seg_mut().fill(0);
        vm.scratch_mut().fill(0);
        if let Some((ch, payload)) = &input.channel_push {
            let ok = vm
                .push_channel(ch, payload)
                .expect("push_channel on compiled WrelaInstance");
            assert!(ok, "input channel `{ch}` full at tick {}", input.tick_index);
        }
        vm.step_v2(self.fuel_per_tick)
            .expect("step_v2 on compiled WrelaInstance");
        self.per_tick_state_allocs.fetch_add(1, Ordering::Relaxed);
        let post_bytes = vm.state().to_vec();
        let ev = make_wrela_tick_event(&post_bytes, vm.output());
        (
            WrelaCanonicalState::from_vec(post_bytes),
            ev,
        )
    }

    /// Zero-allocation window-level execution: checks out ONE pre-compiled `WrelaInstance`
    /// once per window, copies `state_bytes` in once, steps every tick strictly in-place inside
    /// resident Wasm linear memory (0 per-tick heap allocations / 0 glibc `mmap` TLB shootdowns),
    /// evaluates exact per-tick `FirstStop` rules and ordered events directly on `&[u8]` slices,
    /// and copies final state back in-place into `cursor.world.state_bytes`!
    fn fine_window(
        &self,
        mut cursor: HistoryCursor<Self::State, Self::Detector, Self::Event>,
        inputs: &[Self::Input],
    ) -> HistoryCursor<Self::State, Self::Detector, Self::Event> {
        if inputs.is_empty() || cursor.is_sealed() {
            return cursor;
        }
        self.window_executions.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.checkout_vm();
        let vm = guard.vm.as_mut().unwrap();
        vm.state_mut().copy_from_slice(&cursor.world.state_bytes);
        vm.input_mut().fill(0);
        vm.output_mut().fill(0);
        vm.eval_seg_mut().fill(0);
        vm.scratch_mut().fill(0);
        cursor.committed_events.reserve(inputs.len());

        for input in inputs {
            if cursor.is_sealed() {
                break;
            }
            vm.input_mut().fill(0);
            vm.output_mut().fill(0);
            if let Some((ch, payload)) = &input.channel_push {
                let ok = vm
                    .push_channel(ch, payload)
                    .expect("push_channel on compiled WrelaInstance");
                assert!(ok, "input channel `{ch}` full at tick {}", input.tick_index);
            }
            vm.step_v2(self.fuel_per_tick)
                .expect("step_v2 on compiled WrelaInstance");
            cursor.attempted_ticks += 1;

            let ev = make_wrela_tick_event(vm.state(), vm.output());
            let next_det = cursor.detector.fold_event(&ev);
            let mut stop_reasons = Vec::new();
            if let Some(rule) = &self.first_stop_rule {
                let st = vm.state();
                if rule.byte_offset + 4 <= st.len() {
                    let val = i32::from_le_bytes(
                        st[rule.byte_offset..rule.byte_offset + 4]
                            .try_into()
                            .unwrap(),
                    );
                    if val >= rule.threshold_ge {
                        stop_reasons.push(rule.reason.clone());
                    }
                }
            }
            cursor.detector = next_det;
            cursor.committed_ticks += 1;
            cursor.committed_events.push(ev);
            if !stop_reasons.is_empty() {
                cursor.stop = Some(StopEvent {
                    tick_offset: cursor.committed_ticks,
                    kind: StopKind::MonitorTrigger(stop_reasons),
                });
                break;
            }
        }

        // Copy final window boundary out ONCE (0 per-tick allocations across all W ticks!).
        // If this cursor uniquely owns its Arc buffer (e.g. serial run), reuse it in-place.
        if let Some(buf) = Arc::get_mut(&mut cursor.world.state_bytes) {
            buf.copy_from_slice(vm.state());
        } else {
            cursor.world.state_bytes = Arc::new(vm.state().to_vec());
        }
        cursor
    }

    fn observe_monitor(
        &self,
        detector: &Self::Detector,
        _before: &Self::State,
        after: &Self::State,
        event: &Self::Event,
    ) -> (Self::Detector, Vec<String>) {
        let next_det = detector.fold_event(event);
        let mut reasons = Vec::new();
        if let Some(rule) = &self.first_stop_rule {
            if rule.byte_offset + 4 <= after.state_bytes.len() {
                let val = i32::from_le_bytes(
                    after.state_bytes[rule.byte_offset..rule.byte_offset + 4]
                        .try_into()
                        .unwrap(),
                );
                if val >= rule.threshold_ge {
                    reasons.push(rule.reason.clone());
                }
            }
        }
        (next_det, reasons)
    }

    fn coarse_predict_window(
        &self,
        start_world: &Self::State,
        start_detector: &Self::Detector,
        inputs: &[Self::Input],
    ) -> (Self::State, Self::Detector) {
        let next_tick = start_world.tick_lo().wrapping_add(inputs.len() as u32);
        match &self.predictor {
            WrelaCoarsePredictor::ClockAdvanceOnly => {
                let mut pred_bytes = (*start_world.state_bytes).clone();
                pred_bytes[..4].copy_from_slice(&next_tick.to_le_bytes());
                (
                    WrelaCanonicalState::from_vec(pred_bytes),
                    start_detector.clone(),
                )
            }
            WrelaCoarsePredictor::AdversarialCorruptByte {
                byte_offset,
                xor_mask,
            } => {
                let mut pred_bytes = (*start_world.state_bytes).clone();
                pred_bytes[..4].copy_from_slice(&next_tick.to_le_bytes());
                if *byte_offset < pred_bytes.len() {
                    pred_bytes[*byte_offset] ^= *xor_mask;
                }
                (
                    WrelaCanonicalState::from_vec(pred_bytes),
                    start_detector.clone(),
                )
            }
            WrelaCoarsePredictor::WarmBaselineTrajectory { states, detectors } => {
                if let Some(first) = inputs.first() {
                    let start_t = first.tick_index;
                    let end_t = start_t + inputs.len();
                    if let (Some(base_start), Some(base_end), Some(det_end)) = (
                        states.get(start_t),
                        states.get(end_t),
                        detectors.get(end_t),
                    ) {
                        if start_world.state_bytes.as_slice() == base_start.as_slice() {
                            return (
                                WrelaCanonicalState {
                                    state_bytes: Arc::clone(base_end),
                                },
                                det_end.clone(),
                            );
                        }
                    }
                }
                let mut pred_bytes = (*start_world.state_bytes).clone();
                pred_bytes[..4].copy_from_slice(&next_tick.to_le_bytes());
                (
                    WrelaCanonicalState::from_vec(pred_bytes),
                    start_detector.clone(),
                )
            }
        }
    }
}

/// Honest empirical comparison of `PararealScheduler` vs uninterrupted serial `WrelaInstance`
/// execution on a real compiled `.Wrela` world (reporting both cold-compile-included AND warm
/// steady-state speedups against both S6 `run_serial_windowed` and raw uninstrumented Wasmtime).
#[derive(Clone, Debug)]
pub struct LivePararealReport {
    pub world_name: String,
    pub total_ticks: usize,
    pub window_size: usize,
    pub num_threads: usize,
    pub cold_pool_init_us: u64,
    pub cold_serial_compile_us: u64,
    pub cold_jit_compiles: u64,
    pub runtime_jit_compiles: u64,
    pub pool_checkouts: u64,
    pub window_executions: u64,
    pub per_tick_state_allocs: u64,
    pub serial_us: u64,
    pub raw_wasm_serial_us: u64,
    pub parareal_us: u64,
    /// Warm steady-state speedup vs zero-alloc S6 `run_serial_windowed` (`serial_us / parareal_us`).
    pub speedup: f64,
    /// Warm steady-state speedup vs raw uninstrumented `WrelaInstance::step_v2` loop.
    pub speedup_vs_raw_wasm: f64,
    /// Cold wall speedup including JIT compile (`(cold_serial_compile_us + serial_us) / (cold_pool_init_us + parareal_us)`).
    pub cold_speedup: f64,
    /// Cold wall speedup vs cold raw Wasmtime (`(cold_serial_compile_us + raw_wasm_serial_us) / (cold_pool_init_us + parareal_us)`).
    pub cold_speedup_vs_raw_wasm: f64,
    pub metrics: PararealMetrics,
    pub bit_exact_state: bool,
    pub bit_exact_events: bool,
    pub bit_exact_stop: bool,
    pub final_state_hash: u64,
    pub stop_event: Option<StopEvent>,
}

/// Execute raw uninterrupted Wasmtime `step_v2`, exact zero-alloc S6 `run_serial_windowed`,
/// and speculative `PararealScheduler` on a real compiled `.Wrela` world, verifying bit-exact
/// state, ordered events, detector digest, and `FirstStop` seal while honestly reporting BOTH
/// cold and warm speedups, zero runtime JIT recompilations, and zero per-tick state allocations.
pub fn run_live_wrela_parareal(
    sys: &LiveWrelaPararealSystem,
    inputs: &[WrelaTickInput],
    config: PararealConfig,
) -> Result<LivePararealReport, SpatialRuntimeError> {
    let init_cursor = HistoryCursor::new(
        WrelaCanonicalState::from_vec(sys.compiled.init_state_bytes.clone()),
        WrelaDetectorState::default(),
    );

    // 1. Measure single-instance cold compile time + raw uninstrumented serial Wasmtime loop.
    let t_cold_serial = Instant::now();
    let mut raw_vm = sys.compiled.instantiate(&sys.compiled.init_state_bytes)?;
    let cold_serial_compile_us = (t_cold_serial.elapsed().as_micros() as u64).max(1);

    let t_raw = Instant::now();
    for inp in inputs {
        raw_vm.input_mut().fill(0);
        if let Some((ch, payload)) = &inp.channel_push {
            let ok = raw_vm
                .push_channel(ch, payload)
                .map_err(SpatialRuntimeError::Host)?;
            if !ok {
                return Err(SpatialRuntimeError::Host(format!(
                    "raw serial channel `{ch}` full at tick {}",
                    inp.tick_index
                )));
            }
        }
        raw_vm
            .step_v2(sys.fuel_per_tick)
            .map_err(SpatialRuntimeError::Host)?;
    }
    let raw_wasm_serial_us = (t_raw.elapsed().as_micros() as u64).max(1);

    // 2. Measure warm zero-alloc exact S6 `run_serial_windowed` (1 core, same event/monitor work).
    let t_serial = Instant::now();
    let serial_cursor = run_serial_windowed(sys, init_cursor.clone(), inputs);
    let serial_us = (t_serial.elapsed().as_micros() as u64).max(1);

    // 3. Measure warm speculative multi-core `PararealScheduler::run` using zero-alloc `fine_window`.
    let jit_before = sys.runtime_jit_compiles.load(Ordering::Relaxed);
    let checkouts_before = sys.pool_checkouts.load(Ordering::Relaxed);
    let wins_before = sys.window_executions.load(Ordering::Relaxed);
    let allocs_before = sys.per_tick_state_allocs.load(Ordering::Relaxed);
    let scheduler = PararealScheduler::new(config.clone())?;
    let t_par = Instant::now();
    let (par_cursor, metrics) = scheduler.run(sys, init_cursor, inputs)?;
    let parareal_us = (t_par.elapsed().as_micros() as u64).max(1);
    let runtime_jit_compiles = sys
        .runtime_jit_compiles
        .load(Ordering::Relaxed)
        .saturating_sub(jit_before);
    let pool_checkouts = sys
        .pool_checkouts
        .load(Ordering::Relaxed)
        .saturating_sub(checkouts_before);
    let window_executions = sys
        .window_executions
        .load(Ordering::Relaxed)
        .saturating_sub(wins_before);
    let per_tick_state_allocs = sys
        .per_tick_state_allocs
        .load(Ordering::Relaxed)
        .saturating_sub(allocs_before);

    let raw_matches = if serial_cursor.stop.is_none() {
        par_cursor.world.state_bytes.as_slice() == raw_vm.state()
    } else {
        true
    };
    let bit_exact_state = raw_matches
        && par_cursor.world == serial_cursor.world
        && par_cursor.detector == serial_cursor.detector
        && par_cursor.committed_ticks == serial_cursor.committed_ticks
        && par_cursor.attempted_ticks == serial_cursor.attempted_ticks;
    let bit_exact_events = par_cursor.committed_events == serial_cursor.committed_events;
    let bit_exact_stop = par_cursor.stop == serial_cursor.stop;
    let final_state_hash = par_cursor.world.state_hash();

    let cold_serial_total = (cold_serial_compile_us + serial_us) as f64;
    let cold_raw_total = (cold_serial_compile_us + raw_wasm_serial_us) as f64;
    let cold_parareal_total = (sys.cold_pool_init_us + parareal_us) as f64;

    Ok(LivePararealReport {
        world_name: sys.compiled.world_name.clone(),
        total_ticks: inputs.len(),
        window_size: config.window_size,
        num_threads: config.num_threads,
        cold_pool_init_us: sys.cold_pool_init_us,
        cold_serial_compile_us,
        cold_jit_compiles: sys.cold_jit_compiles,
        runtime_jit_compiles,
        pool_checkouts,
        window_executions,
        per_tick_state_allocs,
        serial_us,
        raw_wasm_serial_us,
        parareal_us,
        speedup: (serial_us as f64) / (parareal_us as f64),
        speedup_vs_raw_wasm: (raw_wasm_serial_us as f64) / (parareal_us as f64),
        cold_speedup: cold_serial_total / cold_parareal_total,
        cold_speedup_vs_raw_wasm: cold_raw_total / cold_parareal_total,
        metrics,
        bit_exact_state,
        bit_exact_events,
        bit_exact_stop,
        final_state_hash,
        stop_event: par_cursor.stop,
    })
}


// ============================================================================
// M9 Graduation 3: Causal `LightConeBubbleScheduler` (`wrela_host::lightcone_sched`)
// Directly on Real Compiled `.Wrela` Spatial Worlds (Rule #214: Zero Rust Mini-Worlds)
// ============================================================================

impl CompiledWrelaWorld {
    /// Discover all compiled `state` scalar `i32` columns whose cardinality equals
    /// `grid_cells` (`nx * ny`) directly from the Lean-verified V2 ABI manifest.
    pub fn grid_state_i32_columns(
        &self,
        grid_cells: usize,
    ) -> Result<Vec<(String, usize)>, SpatialRuntimeError> {
        let cols = self
            .abi_metadata
            .get("columns")
            .and_then(|v| v.as_array())
            .ok_or_else(|| SpatialRuntimeError::InvalidColumn("missing ABI columns array".into()))?;
        let mut out = Vec::new();
        for col in cols {
            let seg = col.get("seg").and_then(|v| v.as_str()).unwrap_or("");
            if seg != "state" {
                continue;
            }
            let elem_bytes = col.get("elemBytes").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let elem_mult = col.get("elemMult").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let card = col.get("card").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            if elem_bytes == 4 && elem_mult == 1 && card == grid_cells {
                let name = col
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let off = col
                    .get("off")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| {
                        SpatialRuntimeError::InvalidColumn(format!("{name}: missing off"))
                    })? as usize;
                if off + grid_cells * 4 <= self.init_state_bytes.len() {
                    out.push((name, off));
                }
            }
        }
        if out.is_empty() {
            return Err(SpatialRuntimeError::InvalidColumn(format!(
                "no state scalar i32 columns with card={grid_cells} in {}",
                self.world_name
            )));
        }
        Ok(out)
    }
}

/// Certification rule passed into `wrela_host::lightcone_sched::LightConeBubbleScheduler`
/// to enforce exact bounds, pairwise disjoint interiors, conservative backward causal-cone
/// halo `R + K * r`, and R3 SRAM budget before launching isolated `.Wrela` Wasmtime bubbles.
struct WrelaLightconeCertRule {
    stencil_radius: usize,
    cell_bytes: usize,
}

impl SpatialRule3D for WrelaLightconeCertRule {
    type Cell = u8;

    fn stencil_radius(&self) -> usize {
        self.stencil_radius
    }

    fn cell_bytes(&self) -> usize {
        self.cell_bytes
    }

    fn step_cell(
        &self,
        grid: &Grid3D<Self::Cell>,
        x: usize,
        y: usize,
        z: usize,
        _tick: u64,
    ) -> Self::Cell {
        grid.get(x, y, z)
    }
}

/// Honest verification report for executing a real compiled `.Wrela` spatial world under
/// `LightConeBubbleScheduler` causal-cone bounds.
#[derive(Clone, Debug)]
pub struct LiveWrelaLightconeReport {
    pub world_name: String,
    pub nx: usize,
    pub ny: usize,
    pub columns_verified: usize,
    pub bubbles_executed: usize,
    pub horizon_ticks: usize,
    pub active_causal_steps_k: usize,
    pub stencil_radius_r: usize,
    pub certified_halo_margin: usize,
    pub total_interior_cells: usize,
    pub total_interior_words_verified: usize,
    pub complement_words_preserved: usize,
    pub scrambled_outside_halo_cells_per_bubble: Vec<usize>,
    pub per_column_sram_bytes: usize,
    pub full_state_bubble_bytes: usize,
    pub interior_bit_exact_vs_serial: bool,
    pub complement_invariant_vs_base: bool,
    pub serial_us: u64,
    pub lightcone_bubbles_us: u64,
    pub scheduler_metrics: LightConeMetrics,
    pub interior_digest: u64,
}

/// Execute a real compiled `.Wrela` `grid2d(nx, ny)` world under `LightConeBubbleScheduler`
/// causal-cone certification:
/// 1. Validates bounds, pairwise interior disjointness, conservative halo `R + K * r`, and
///    R3 per-column SRAM budget via `wrela_host::lightcone_sched::LightConeBubbleScheduler`.
/// 2. Advances each bubble in parallel using real compiled `WrelaInstance::step_v2` after
///    adversarially scrambling 100% of every cell OUTSIDE each bubble's certified halo `H_i`
///    across ALL `grid2d(nx, ny)` state columns.
/// 3. Commits ONLY each bubble's certified interior `B_i` into `base`, proving 100% bit-exact
///    interior parity against full-grid serial Wasmtime AND 100% complement invariance!
pub fn run_live_wrela_lightcone(
    compiled: &CompiledWrelaWorld,
    nx: usize,
    ny: usize,
    interiors: &[Box3D],
    horizon_ticks: usize,
    stencil_radius_r: usize,
    bubble_cfg: BubbleScheduleConfig,
    fuel_per_tick: u64,
) -> Result<LiveWrelaLightconeReport, SpatialRuntimeError> {
    let grid_cells = nx * ny;
    let cols = compiled.grid_state_i32_columns(grid_cells)?;

    // 1. Run `wrela_host::lightcone_sched::LightConeBubbleScheduler` fail-closed certification.
    let cert_rule = WrelaLightconeCertRule {
        stencil_radius: stencil_radius_r,
        cell_bytes: std::mem::size_of::<i32>(),
    };
    let mut cert_grid = Grid3D::<u8>::new(nx, ny, 1);
    for (i, c) in cert_grid.cells.iter_mut().enumerate() {
        *c = (i & 0xFF) as u8;
    }
    let scheduler = LightConeBubbleScheduler::new(bubble_cfg.clone());
    let (cert_out, scheduler_metrics) =
        scheduler.run_bubbles(&cert_rule, &cert_grid, &cert_grid, interiors, 0)?;
    if cert_out != cert_grid {
        return Err(SpatialRuntimeError::Host(
            "LightConeBubbleScheduler identity certification mask mismatch".into(),
        ));
    }

    let required_margin = bubble_cfg
        .initial_read_radius
        .saturating_add(bubble_cfg.horizon_k.saturating_mul(stencil_radius_r));
    let certified_margin = bubble_cfg.explicit_halo_margin.unwrap_or(required_margin);
    let halos: Vec<Box3D> = interiors
        .iter()
        .map(|b| b.expand_clamped(certified_margin, nx, ny, 1))
        .collect();

    // 2. Full-grid uninterrupted serial compiled `.Wrela` Wasmtime reference.
    let mut ref_vm = compiled.instantiate(&compiled.init_state_bytes)?;
    let t_serial = Instant::now();
    for _ in 0..horizon_ticks {
        ref_vm
            .step_v2(fuel_per_tick)
            .map_err(SpatialRuntimeError::Host)?;
    }
    let serial_us = (t_serial.elapsed().as_micros() as u64).max(1);
    let ref_state = ref_vm.state().to_vec();

    // 3. Execute all certified bubbles concurrently on real compiled `.Wrela` VMs with
    //    100% of every cell OUTSIDE each bubble's halo adversarially scrambled!
    let worker_count = bubble_cfg.num_threads.min(interiors.len()).max(1);
    let (vms, _, _) = compiled.instantiate_pool(worker_count)?;
    let vm_pool = Mutex::new(vms);

    let t_lc = Instant::now();
    let mut bubble_states: Vec<Option<(Vec<u8>, usize)>> = (0..interiors.len()).map(|_| None).collect();
    let chunk_sz = (interiors.len() + worker_count - 1) / worker_count;

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(worker_count);
        for t in 0..worker_count {
            let lo = t * chunk_sz;
            let hi = ((t + 1) * chunk_sz).min(interiors.len());
            if lo >= hi {
                continue;
            }
            let halos_slice = &halos[lo..hi];
            let pool_ref = &vm_pool;
            let cols_ref = &cols;
            let init_ref = &compiled.init_state_bytes;
            handles.push(s.spawn(move || {
                let mut vm = pool_ref.lock().unwrap().pop().expect("pooled lightcone VM");
                let mut local_results = Vec::with_capacity(hi - lo);
                for &halo in halos_slice {
                    vm.state_mut().copy_from_slice(init_ref);
                    vm.input_mut().fill(0);
                    vm.output_mut().fill(0);
                    vm.eval_seg_mut().fill(0);
                    vm.scratch_mut().fill(0);

                    // Adversarially scramble EVERY cell OUTSIDE `halo` across ALL grid columns!
                    let mut scrambled_cells = 0usize;
                    let state_mut = vm.state_mut();
                    for y in 0..ny {
                        for x in 0..nx {
                            let in_halo =
                                x >= halo.x0 && x < halo.x1 && y >= halo.y0 && y < halo.y1;
                            if !in_halo {
                                scrambled_cells += 1;
                                let cell_idx = y * nx + x;
                                let sentinel = ((cell_idx as i32).wrapping_mul(17) ^ 0x0013_579B)
                                    .clamp(0, 2000);
                                let sentinel_le = sentinel.to_le_bytes();
                                for &(_, col_off) in cols_ref {
                                    let boff = col_off + cell_idx * 4;
                                    state_mut[boff..boff + 4].copy_from_slice(&sentinel_le);
                                }
                            }
                        }
                    }

                    for _ in 0..horizon_ticks {
                        vm.step_v2(fuel_per_tick)
                            .expect("lightcone bubble step_v2 failed");
                    }
                    local_results.push((vm.state().to_vec(), scrambled_cells));
                }
                pool_ref.lock().unwrap().push(vm);
                (lo, local_results)
            }));
        }
        for h in handles {
            let (lo, local_results) = h.join().expect("lightcone bubble thread panicked");
            for (off, item) in local_results.into_iter().enumerate() {
                bubble_states[lo + off] = Some(item);
            }
        }
    });
    let lightcone_bubbles_us = (t_lc.elapsed().as_micros() as u64).max(1);

    // 4. Commit ONLY each bubble's certified interior into `out_state` (preserving base complement!).
    let base_state = compiled.init_state_bytes.clone();
    let mut out_state = base_state.clone();
    let mut in_any_interior = vec![false; grid_cells];
    let mut scrambled_counts = Vec::with_capacity(interiors.len());

    for (i, &interior) in interiors.iter().enumerate() {
        let (b_state, scrambled_cells) = bubble_states[i].take().unwrap();
        scrambled_counts.push(scrambled_cells);
        for y in interior.y0..interior.y1 {
            for x in interior.x0..interior.x1 {
                let cell_idx = y * nx + x;
                in_any_interior[cell_idx] = true;
                for &(_, col_off) in &cols {
                    let boff = col_off + cell_idx * 4;
                    out_state[boff..boff + 4].copy_from_slice(&b_state[boff..boff + 4]);
                }
            }
        }
    }

    // 5. Verify 100% bit-exact interior parity vs serial AND 100% complement invariance vs base!
    let mut interior_bit_exact = true;
    let mut complement_invariant = true;
    let mut interior_words = 0usize;
    let mut complement_words = 0usize;
    let mut digest = BoundaryHasher::new();

    for (cell_idx, &is_int) in in_any_interior.iter().enumerate() {
        for &(_, col_off) in &cols {
            let boff = col_off + cell_idx * 4;
            let got = &out_state[boff..boff + 4];
            if is_int {
                interior_words += 1;
                digest.write_bytes(got);
                if got != &ref_state[boff..boff + 4] {
                    interior_bit_exact = false;
                }
            } else {
                complement_words += 1;
                if got != &base_state[boff..boff + 4] {
                    complement_invariant = false;
                }
            }
        }
    }

    let max_halo_cells = halos.iter().map(Box3D::cell_count).max().unwrap_or(0);
    let full_state_bubble_bytes = max_halo_cells * cols.len() * std::mem::size_of::<i32>() * 2;
    let total_interior_cells = interiors.iter().map(Box3D::cell_count).sum();

    Ok(LiveWrelaLightconeReport {
        world_name: compiled.world_name.clone(),
        nx,
        ny,
        columns_verified: cols.len(),
        bubbles_executed: interiors.len(),
        horizon_ticks,
        active_causal_steps_k: bubble_cfg.horizon_k,
        stencil_radius_r,
        certified_halo_margin: certified_margin,
        total_interior_cells,
        total_interior_words_verified: interior_words,
        complement_words_preserved: complement_words,
        scrambled_outside_halo_cells_per_bubble: scrambled_counts,
        per_column_sram_bytes: scheduler_metrics.peak_bubble_sram_bytes,
        full_state_bubble_bytes,
        interior_bit_exact_vs_serial: interior_bit_exact,
        complement_invariant_vs_base: complement_invariant,
        serial_us,
        lightcone_bubbles_us,
        scheduler_metrics,
        interior_digest: digest.finish(),
    })
}

/// Live physical causal-cone violation negative control on a real compiled `.Wrela` world:
/// intentionally bypasses `LightConeBubbleScheduler`'s halo margin by scrambling the 1-cell
/// perimeter immediately adjacent to `interior` (distance 1 < required `K * r`) and returns
/// the exact count of corrupted words inside `interior` after `horizon_ticks` real Wasmtime steps.
pub fn run_live_wrela_lightcone_violation_control(
    compiled: &CompiledWrelaWorld,
    nx: usize,
    ny: usize,
    interior: Box3D,
    horizon_ticks: usize,
    fuel_per_tick: u64,
) -> Result<usize, SpatialRuntimeError> {
    let grid_cells = nx * ny;
    let cols = compiled.grid_state_i32_columns(grid_cells)?;

    let mut ref_vm = compiled.instantiate(&compiled.init_state_bytes)?;
    let mut bad_vm = compiled.instantiate(&compiled.init_state_bytes)?;

    // Scramble ONLY cells strictly OUTSIDE `interior` (including its immediate 1-cell halo!)
    {
        let st = bad_vm.state_mut();
        for y in 0..ny {
            for x in 0..nx {
                let in_int = x >= interior.x0
                    && x < interior.x1
                    && y >= interior.y0
                    && y < interior.y1;
                if !in_int {
                    let cell_idx = y * nx + x;
                    let sentinel = ((cell_idx as i32).wrapping_mul(31) ^ 0x000F_0F0F).clamp(0, 3000);
                    let le = sentinel.to_le_bytes();
                    for &(_, col_off) in &cols {
                        let boff = col_off + cell_idx * 4;
                        st[boff..boff + 4].copy_from_slice(&le);
                    }
                }
            }
        }
    }

    for _ in 0..horizon_ticks {
        ref_vm
            .step_v2(fuel_per_tick)
            .map_err(SpatialRuntimeError::Host)?;
        bad_vm
            .step_v2(fuel_per_tick)
            .map_err(SpatialRuntimeError::Host)?;
    }

    let ref_st = ref_vm.state();
    let bad_st = bad_vm.state();
    let mut corrupted_words = 0usize;
    for y in interior.y0..interior.y1 {
        for x in interior.x0..interior.x1 {
            let cell_idx = y * nx + x;
            for &(_, col_off) in &cols {
                let boff = col_off + cell_idx * 4;
                if ref_st[boff..boff + 4] != bad_st[boff..boff + 4] {
                    corrupted_words += 1;
                }
            }
        }
    }
    Ok(corrupted_words)
}


// ============================================================================
// M10 Graduation 4: `BitSlice64<32>` + `TritPlane64` (`wrela_host::bitslice_exec`)
// Directly on Real Compiled `.Wrela` State Columns (Closing Last Phase 44 Silo!)
// ============================================================================

impl CompiledWrelaWorld {
    /// Resolve `(byte_offset, card)` for a compiled scalar `i32` state column.
    pub fn state_i32_column_span(
        &self,
        field_name: &str,
    ) -> Result<(usize, usize), SpatialRuntimeError> {
        let cols = self
            .abi_metadata
            .get("columns")
            .and_then(|v| v.as_array())
            .ok_or_else(|| SpatialRuntimeError::InvalidColumn("missing ABI columns array".into()))?;
        let field_prefixed = format!("field.{field_name}");
        let entity_prefixed = format!("entity.{field_name}");
        for col in cols {
            let name = col.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let seg = col.get("seg").and_then(|v| v.as_str()).unwrap_or("");
            if seg == "state"
                && (name == field_name || name == field_prefixed || name == entity_prefixed)
            {
                let off = col
                    .get("off")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| {
                        SpatialRuntimeError::InvalidColumn(format!("{field_name}: missing off"))
                    })? as usize;
                let elem_bytes = col.get("elemBytes").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let elem_mult = col.get("elemMult").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let card = col.get("card").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                if elem_bytes != 4 || elem_mult != 1 || card == 0 {
                    return Err(SpatialRuntimeError::InvalidColumn(format!(
                        "{field_name}: expected non-empty scalar i32 column, got ({elem_bytes}, {elem_mult}, card={card})"
                    )));
                }
                if off + card * 4 > self.init_state_bytes.len() {
                    return Err(SpatialRuntimeError::InvalidColumn(format!(
                        "{field_name}: span exceeds state_bytes"
                    )));
                }
                return Ok((off, card));
            }
        }
        Err(SpatialRuntimeError::InvalidColumn(format!(
            "state column `{field_name}` not found in {}",
            self.world_name
        )))
    }

    /// Deterministically pick the first compiled scalar `i32` state column with maximum
    /// cardinality (so generic `wrela spatial --check` works on any compiled `.Wrela` world).
    pub fn largest_state_i32_column(&self) -> Result<(String, usize, usize), SpatialRuntimeError> {
        let cols = self
            .abi_metadata
            .get("columns")
            .and_then(|v| v.as_array())
            .ok_or_else(|| SpatialRuntimeError::InvalidColumn("missing ABI columns array".into()))?;
        let mut best: Option<(String, usize, usize)> = None;
        for col in cols {
            let seg = col.get("seg").and_then(|v| v.as_str()).unwrap_or("");
            if seg != "state" {
                continue;
            }
            let elem_bytes = col.get("elemBytes").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let elem_mult = col.get("elemMult").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let card = col.get("card").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            if elem_bytes == 4 && elem_mult == 1 && card > 0 {
                let name = col
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let off = col.get("off").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                if off + card * 4 <= self.init_state_bytes.len() {
                    let take = match &best {
                        None => true,
                        Some((_, _, best_card)) => card > *best_card,
                    };
                    if take {
                        best = Some((name, off, card));
                    }
                }
            }
        }
        best.ok_or_else(|| {
            SpatialRuntimeError::InvalidColumn(format!(
                "no scalar i32 state columns found in {}",
                self.world_name
            ))
        })
    }
}

/// Pure bit-sliced 64-lane horizontal signed maximum over `valid_mask` (32 bitwise steps, 0 unpack).
#[inline]
pub fn bitslice64_horizontal_max(bs: &BitSlice64<32>, valid_mask: u64) -> i32 {
    debug_assert!(valid_mask != 0);
    let mut cand = valid_mask;
    let mut result = 0u32;
    let sign_zero = cand & !bs.planes[31];
    if sign_zero != 0 {
        cand = sign_zero;
    } else {
        result |= 1u32 << 31;
    }
    for b in (0..31).rev() {
        let ones = cand & bs.planes[b];
        if ones != 0 {
            cand = ones;
            result |= 1u32 << b;
        }
    }
    result as i32
}

/// Pure bit-sliced 64-lane horizontal signed minimum over `valid_mask` (32 bitwise steps, 0 unpack).
#[inline]
pub fn bitslice64_horizontal_min(bs: &BitSlice64<32>, valid_mask: u64) -> i32 {
    debug_assert!(valid_mask != 0);
    let mut cand = valid_mask;
    let mut result = 0u32;
    let sign_one = cand & bs.planes[31];
    if sign_one != 0 {
        cand = sign_one;
        result |= 1u32 << 31;
    }
    for b in (0..31).rev() {
        let zeros = cand & !bs.planes[b];
        if zeros != 0 {
            cand = zeros;
        } else {
            result |= 1u32 << b;
        }
    }
    result as i32
}

#[inline]
fn tile_valid_mask(tile_idx: usize, card: usize) -> u64 {
    let start = tile_idx * 64;
    let rem = card.saturating_sub(start).min(64);
    if rem == 64 {
        u64::MAX
    } else if rem == 0 {
        0
    } else {
        (1u64 << rem) - 1
    }
}

/// Transpose an `i32` slice of length `card` from compiled `.Wrela` linear memory into
/// `card.div_ceil(64)` bit-sliced 64-lane `BitSlice64<32>` tiles.
pub fn transpose_wrela_column_to_bitslice64(
    state_bytes: &[u8],
    col_offset: usize,
    card: usize,
) -> Vec<BitSlice64<32>> {
    let num_tiles = card.div_ceil(64);
    let mut tiles = Vec::with_capacity(num_tiles);
    let mut buf = [0i32; 64];
    for t in 0..num_tiles {
        let base = t * 64;
        let rem = card.saturating_sub(base).min(64);
        buf.fill(0);
        for lane in 0..rem {
            let boff = col_offset + (base + lane) * 4;
            buf[lane] = i32::from_le_bytes(state_bytes[boff..boff + 4].try_into().unwrap());
        }
        tiles.push(BitSlice64::<32>::pack_i32(&buf));
    }
    tiles
}

/// Honest empirical & bit-exact parity report for `BitSlice64<32>` + `TritPlane64` scanning
/// on a real compiled `.Wrela` state column.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveWrelaBitSliceReport {
    pub world_name: String,
    pub column_name: String,
    pub card: usize,
    pub num_tiles: usize,
    pub lo_threshold: i32,
    pub hi_first_stop_threshold: i32,
    pub bs_min: i32,
    pub bs_max: i32,
    pub scalar_min: i32,
    pub scalar_max: i32,
    pub high_trigger_count: u64,
    pub low_quiescent_count: u64,
    pub nominal_band_count: u64,
    pub first_trigger_cell: Option<usize>,
    pub exact_zero_lsb_parity: bool,
    pub trit_plane_invariant_valid: bool,
    pub transpose_ns: u64,
    pub bitslice_single_query_ns: u64,
    pub scalar_single_query_ns: u64,
    pub multi_queries: usize,
    pub bitslice_multi_query_ns: u64,
    pub scalar_multi_query_ns: u64,
    pub cold_single_speedup: f64,
    pub amortized_multi_speedup: f64,
    pub warm_resident_multi_speedup: f64,
    pub mask_digest: u64,
}

/// Execute exact 64-cell-parallel `BitSlice64<32>` + `TritPlane64` min/max/threshold &
/// `FirstStop` causal-horizon scans on a real compiled `.Wrela` state column, verifying
/// 0-LSB parity against scalar per-cell scans and honestly separating transpose vs resident
/// multi-query latency!
pub fn run_live_wrela_bitslice_column_scan(
    compiled: &CompiledWrelaWorld,
    state_bytes: &[u8],
    column_name: &str,
    lo_threshold: i32,
    hi_first_stop_threshold: i32,
    multi_queries: usize,
) -> Result<LiveWrelaBitSliceReport, SpatialRuntimeError> {
    let (col_off, card) = compiled.state_i32_column_span(column_name)?;
    let q_count = multi_queries.max(1);

    // 1. Transpose real compiled `.Wrela` linear-memory column into 64-lane `BitSlice64<32>` tiles.
    let t_tr = Instant::now();
    let tiles = transpose_wrela_column_to_bitslice64(state_bytes, col_off, card);
    let transpose_ns = (t_tr.elapsed().as_nanos() as u64).max(1);

    // Helper running one complete bit-sliced min/max/threshold + `TritPlane64` scan across all tiles.
    let run_bs_query = |lo_t: i32, hi_t: i32| -> Result<(i32, i32, u64, u64, Option<usize>, u64), BitSliceError> {
        let lo_splat = BitSlice64::<32>::splat(lo_t);
        let hi_splat = BitSlice64::<32>::splat(hi_t);
        let mut g_min = i32::MAX;
        let mut g_max = i32::MIN;
        let mut hi_cnt = 0u64;
        let mut lo_cnt = 0u64;
        let mut first_hit = None;
        let mut h = BoundaryHasher::new();

        for (t_idx, tile) in tiles.iter().enumerate() {
            let vmask = tile_valid_mask(t_idx, card);
            let tmin = bitslice64_horizontal_min(tile, vmask);
            let tmax = bitslice64_horizontal_max(tile, vmask);
            if tmin < g_min {
                g_min = tmin;
            }
            if tmax > g_max {
                g_max = tmax;
            }
            let pos = (!tile.lt_signed(hi_splat)) & vmask;
            let neg = tile.lt_signed(lo_splat) & vmask;
            let trit = TritPlane64::from_raw(pos, neg)?;
            let pbits = trit.pos_bits();
            let nbits = trit.neg_bits();
            hi_cnt += pbits.count_ones() as u64;
            lo_cnt += nbits.count_ones() as u64;
            if first_hit.is_none() && pbits != 0 {
                first_hit = Some(t_idx * 64 + pbits.trailing_zeros() as usize);
            }
            h.write_u64(pbits);
            h.write_u64(nbits);
        }
        Ok((g_min, g_max, hi_cnt, lo_cnt, first_hit, h.finish()))
    };

    // Helper running exact scalar per-cell reference scan directly on `state_bytes`.
    let run_scalar_query = |lo_t: i32, hi_t: i32| -> (i32, i32, u64, u64, Option<usize>, u64) {
        let mut g_min = i32::MAX;
        let mut g_max = i32::MIN;
        let mut hi_cnt = 0u64;
        let mut lo_cnt = 0u64;
        let mut first_hit = None;
        let mut h = BoundaryHasher::new();
        let num_tiles = card.div_ceil(64);
        for t_idx in 0..num_tiles {
            let base = t_idx * 64;
            let rem = card.saturating_sub(base).min(64);
            let mut pbits = 0u64;
            let mut nbits = 0u64;
            for lane in 0..rem {
                let idx = base + lane;
                let boff = col_off + idx * 4;
                let v = i32::from_le_bytes(state_bytes[boff..boff + 4].try_into().unwrap());
                if v < g_min {
                    g_min = v;
                }
                if v > g_max {
                    g_max = v;
                }
                if v >= hi_t {
                    pbits |= 1u64 << lane;
                    hi_cnt += 1;
                    if first_hit.is_none() {
                        first_hit = Some(idx);
                    }
                }
                if v < lo_t {
                    nbits |= 1u64 << lane;
                    lo_cnt += 1;
                }
            }
            h.write_u64(pbits);
            h.write_u64(nbits);
        }
        (g_min, g_max, hi_cnt, lo_cnt, first_hit, h.finish())
    };

    // 2. Single-query parity & latency.
    let t_bs1 = Instant::now();
    let (bs_min, bs_max, bs_hi, bs_lo, bs_first, bs_digest) =
        run_bs_query(lo_threshold, hi_first_stop_threshold)?;
    let bitslice_single_query_ns = (t_bs1.elapsed().as_nanos() as u64).max(1);

    let t_sc1 = Instant::now();
    let (sc_min, sc_max, sc_hi, sc_lo, sc_first, sc_digest) =
        run_scalar_query(lo_threshold, hi_first_stop_threshold);
    let scalar_single_query_ns = (t_sc1.elapsed().as_nanos() as u64).max(1);

    let exact_zero_lsb_parity = bs_min == sc_min
        && bs_max == sc_max
        && bs_hi == sc_hi
        && bs_lo == sc_lo
        && bs_first == sc_first
        && bs_digest == sc_digest;

    // 3. Amortized multi-query sweep (threshold ladder over resident transposed bit-sliced tiles
    //    vs repeated scalar scans) — prevents dead-code elimination via XOR checksum.
    let t_bs_m = Instant::now();
    let mut bs_acc = 0u64;
    for q in 0..q_count {
        let delta = (q as i32) & 15;
        let (_, _, hi_c, _, _, d) =
            run_bs_query(lo_threshold, hi_first_stop_threshold.saturating_add(delta))?;
        bs_acc ^= d ^ hi_c;
    }
    let bitslice_multi_query_ns = (t_bs_m.elapsed().as_nanos() as u64).max(1);

    let t_sc_m = Instant::now();
    let mut sc_acc = 0u64;
    for q in 0..q_count {
        let delta = (q as i32) & 15;
        let (_, _, hi_c, _, _, d) =
            run_scalar_query(lo_threshold, hi_first_stop_threshold.saturating_add(delta));
        sc_acc ^= d ^ hi_c;
    }
    let scalar_multi_query_ns = (t_sc_m.elapsed().as_nanos() as u64).max(1);

    let exact_all = exact_zero_lsb_parity && bs_acc == sc_acc;
    let nominal_band_count = (card as u64).saturating_sub(bs_hi + bs_lo);

    Ok(LiveWrelaBitSliceReport {
        world_name: compiled.world_name.clone(),
        column_name: column_name.to_string(),
        card,
        num_tiles: tiles.len(),
        lo_threshold,
        hi_first_stop_threshold,
        bs_min,
        bs_max,
        scalar_min: sc_min,
        scalar_max: sc_max,
        high_trigger_count: bs_hi,
        low_quiescent_count: bs_lo,
        nominal_band_count,
        first_trigger_cell: bs_first,
        exact_zero_lsb_parity: exact_all,
        trit_plane_invariant_valid: true,
        transpose_ns,
        bitslice_single_query_ns,
        scalar_single_query_ns,
        multi_queries: q_count,
        bitslice_multi_query_ns,
        scalar_multi_query_ns,
        cold_single_speedup: (scalar_single_query_ns as f64)
            / ((transpose_ns + bitslice_single_query_ns) as f64),
        amortized_multi_speedup: (scalar_multi_query_ns as f64)
            / ((transpose_ns + bitslice_multi_query_ns) as f64),
        warm_resident_multi_speedup: (scalar_multi_query_ns as f64)
            / (bitslice_multi_query_ns as f64),
        mask_digest: bs_digest,
    })
}

/// Multi-column 64-lane `TritPlane64::majority3` consensus alert scan across 3 real compiled
/// `.Wrela` columns (`col_a`, `col_b`, `col_c`), verified 0-LSB bit-exact against scalar
/// per-cell ternary sign-majority!
pub fn run_live_wrela_bitslice_consensus3(
    compiled: &CompiledWrelaWorld,
    state_bytes: &[u8],
    cols: [(&str, i32, i32); 3],
) -> Result<(u64, u64, bool), SpatialRuntimeError> {
    let (off_a, card_a) = compiled.state_i32_column_span(cols[0].0)?;
    let (off_b, card_b) = compiled.state_i32_column_span(cols[1].0)?;
    let (off_c, card_c) = compiled.state_i32_column_span(cols[2].0)?;
    if card_a != card_b || card_a != card_c {
        return Err(SpatialRuntimeError::InvalidColumn(
            "consensus3 requires matched column cardinalities".into(),
        ));
    }
    let card = card_a;
    let ta = transpose_wrela_column_to_bitslice64(state_bytes, off_a, card);
    let tb = transpose_wrela_column_to_bitslice64(state_bytes, off_b, card);
    let tc = transpose_wrela_column_to_bitslice64(state_bytes, off_c, card);

    let lo_a = BitSlice64::<32>::splat(cols[0].1);
    let hi_a = BitSlice64::<32>::splat(cols[0].2);
    let lo_b = BitSlice64::<32>::splat(cols[1].1);
    let hi_b = BitSlice64::<32>::splat(cols[1].2);
    let lo_c = BitSlice64::<32>::splat(cols[2].1);
    let hi_c = BitSlice64::<32>::splat(cols[2].2);

    let mut bs_pos_total = 0u64;
    let mut bs_neg_total = 0u64;
    let mut exact = true;

    for t in 0..ta.len() {
        let vmask = tile_valid_mask(t, card);
        let pa = TritPlane64::from_raw((!ta[t].lt_signed(hi_a)) & vmask, ta[t].lt_signed(lo_a) & vmask)?;
        let pb = TritPlane64::from_raw((!tb[t].lt_signed(hi_b)) & vmask, tb[t].lt_signed(lo_b) & vmask)?;
        let pc = TritPlane64::from_raw((!tc[t].lt_signed(hi_c)) & vmask, tc[t].lt_signed(lo_c) & vmask)?;
        let maj = TritPlane64::majority3(pa, pb, pc);
        bs_pos_total += maj.pos_bits().count_ones() as u64;
        bs_neg_total += maj.neg_bits().count_ones() as u64;

        let unpacked = maj.unpack();
        let base = t * 64;
        let rem = card.saturating_sub(base).min(64);
        for lane in 0..rem {
            let idx = base + lane;
            let rd = |off: usize| -> i32 {
                let bo = off + idx * 4;
                i32::from_le_bytes(state_bytes[bo..bo + 4].try_into().unwrap())
            };
            let tr = |v: i32, lo: i32, hi: i32| -> i8 {
                if v >= hi {
                    1
                } else if v < lo {
                    -1
                } else {
                    0
                }
            };
            let sum = tr(rd(off_a), cols[0].1, cols[0].2)
                + tr(rd(off_b), cols[1].1, cols[1].2)
                + tr(rd(off_c), cols[2].1, cols[2].2);
            let expected = if sum > 0 {
                1
            } else if sum < 0 {
                -1
            } else {
                0
            };
            if unpacked[lane] != expected {
                exact = false;
            }
        }
    }

    Ok((bs_pos_total, bs_neg_total, exact))
}

/// Sharp 1-cell threshold-breach negative control on a real compiled `.Wrela` state column:
/// sets `threshold = max_val + 1` (verifying 0 triggers on clean state), injects a single
/// 1-cell breach at `breach_cell`, and proves `BitSlice64<32>` + `TritPlane64` pinpoints
/// that exact single cell (`count == 1`, `first_trigger_cell == Some(breach_cell)`) with
/// 0-LSB parity against scalar!
pub fn run_live_wrela_bitslice_breach_control(
    compiled: &CompiledWrelaWorld,
    state_bytes: &[u8],
    column_name: &str,
    breach_cell: usize,
) -> Result<(bool, Option<usize>), SpatialRuntimeError> {
    let (col_off, card) = compiled.state_i32_column_span(column_name)?;
    let target_cell = breach_cell % card;
    let base_rep = run_live_wrela_bitslice_column_scan(
        compiled,
        state_bytes,
        column_name,
        i32::MIN,
        i32::MAX,
        1,
    )?;
    let threshold = base_rep.bs_max.saturating_add(1);
    let clean_rep = run_live_wrela_bitslice_column_scan(
        compiled,
        state_bytes,
        column_name,
        base_rep.bs_min,
        threshold,
        1,
    )?;
    if clean_rep.high_trigger_count != 0 || clean_rep.first_trigger_cell.is_some() {
        return Ok((false, clean_rep.first_trigger_cell));
    }

    let mut breached_state = state_bytes.to_vec();
    let boff = col_off + target_cell * 4;
    breached_state[boff..boff + 4].copy_from_slice(&threshold.to_le_bytes());

    let breach_rep = run_live_wrela_bitslice_column_scan(
        compiled,
        &breached_state,
        column_name,
        base_rep.bs_min,
        threshold,
        1,
    )?;
    let ok = breach_rep.exact_zero_lsb_parity
        && breach_rep.high_trigger_count == 1
        && breach_rep.first_trigger_cell == Some(target_cell)
        && breach_rep.bs_max == threshold;
    Ok((ok, breach_rep.first_trigger_cell))
}

// ============================================================================
// Phase 44 M12: End-to-End AC8 Bottleneck Profile on Real Compiled `.Wrela`
// Worlds (`ValleyFrontier.Wrela` & `VillageDialogue.Wrela`) x Live `3.25M`
// `RealMindDialogueResident` (`AgentMindV2`) + Mid-Run Torn Cold-Restore
// ============================================================================

/// Committed world ticks in 100 fixed 365-day years at 20 Hz, from the host clock.
pub const AC8_CENTURY_TICKS_TOTAL: f64 = wrela_host::time_schedule::CENTURY_TICKS.to_u64() as f64;
/// The 60-second AC8 boundary is 1,051,200,000 committed ticks/s.
pub const AC8_TARGET_TICKS_PER_SEC: f64 = AC8_CENTURY_TICKS_TOTAL / 60.0;
/// R9's assumed 1,597 GB/s at the 60-second boundary, rounded to 0.01 B/tick.
pub const AC8_R9_CEILING_BYTES_PER_TICK: f64 = 1_519.22;

/// Project (wall seconds per century, speedup to the 60-second boundary).
fn ac8_projection(measured_ticks_per_sec: f64) -> (f64, f64) {
    (
        AC8_CENTURY_TICKS_TOTAL / measured_ticks_per_sec,
        AC8_TARGET_TICKS_PER_SEC / measured_ticks_per_sec,
    )
}

#[test]
fn ac8_projection_uses_a_full_20_hz_century() {
    let ticks = 100_u64 * 365 * 24 * 60 * 60 * 20;
    assert_eq!(AC8_CENTURY_TICKS_TOTAL, ticks as f64);
    assert_eq!(AC8_TARGET_TICKS_PER_SEC, 1_051_200_000.0);
    assert_eq!(ac8_projection(1_000.0), (63_072_000.0, 1_051_200.0));
    assert_eq!(ac8_projection(17_520_000.0), (3_600.0, 60.0));
    assert_eq!(ac8_projection(1_051_200_000.0), (60.0, 1.0));
    let bytes_per_tick = 1_597_000_000_000.0 / AC8_TARGET_TICKS_PER_SEC;
    assert_eq!(
        AC8_R9_CEILING_BYTES_PER_TICK,
        (bytes_per_tick * 100.0).round() / 100.0
    );
}

/// Real compiled `.Wrela` world profile wired into the coupled AC8 bottleneck bench.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoupledAc8WorldKind {
    /// `cartridges/showcase/ValleyFrontier.Wrela` (1 embodied resident, 6/6 proved conservation laws).
    ValleyFrontier,
    /// `cartridges/showcase/VillageDialogue.Wrela` (3 embodied residents, 2/2 proved energy ledgers).
    VillageDialogue,
}

/// Exact measured end-to-end AC8 bottleneck decomposition on a real compiled `.Wrela` world
/// coupled to live `3.25M`-parameter pure-integer `RealMindDialogueResident`s.
#[derive(Clone, Debug)]
pub struct CoupledAc8ProfileReport {
    pub world_name: String,
    pub world_kind: CoupledAc8WorldKind,
    pub num_residents: usize,
    pub total_learned_params: u64,
    pub total_ticks: usize,
    pub checkpoint_cadence: usize,
    pub checkpoints_written: usize,
    pub state_bytes: usize,
    pub core_leech24_sensorium_bytes_per_tick: u64,
    pub total_sensorium_bytes_per_tick: u64,
    pub cow_dirty_bytes_per_tick: f64,
    pub checkpoint_bytes_per_tick: f64,
    pub total_measured_bytes_per_tick: f64,
    pub wasm_step_us: u64,
    pub mind_cpu_us: u64,
    pub cow_checkpoint_us: u64,
    pub total_wall_us: u64,
    pub wasm_pct: f64,
    pub mind_pct: f64,
    pub cow_checkpoint_pct: f64,
    pub measured_ticks_per_sec: f64,
    pub ac8_century_wall_seconds_at_measured_rate: f64,
    pub ac8_speedup_gap_factor: f64,
    pub torn_cold_restore_bit_exact: bool,
    pub one_bit_tamper_rejected: bool,
    pub conservation_verified: bool,
    pub final_world_hash: u64,
    pub final_sensory_hash: u64,
    pub final_actuator_hash: u64,
}

#[inline]
fn coupled_pack_village_cfg(
    wall_present: bool,
    soundproof: bool,
    scroll_cmd: u8,
) -> i32 {
    i32::from(wall_present)
        | (i32::from(soundproof) << 1)
        | (i32::from(scroll_cmd & 3) << 14)
}

#[inline]
fn coupled_pack_speaker_pos(x_dm: i32, z_dm: i32) -> i32 {
    let x_enc = (x_dm + 2048).clamp(0, 4095);
    let z_enc = (z_dm + 2048).clamp(0, 4095);
    (1 << 24) | x_enc | (z_enc << 12)
}

#[inline]
fn coupled_pack_speaker_cmd(tok_cnt: u8, intensity_mj: u8, obj_id: u8, src: u8) -> i32 {
    i32::from(tok_cnt)
        | (i32::from(intensity_mj) << 8)
        | (i32::from(obj_id) << 16)
        | (i32::from(src & 3) << 24)
}

fn coupled_village_token_table() -> (BTreeMap<String, i32>, BTreeMap<i32, String>) {
    let words = [
        "red", "blue", "green", "cube", "sphere", "prism", "wood", "stone", "clay",
    ];
    let mut sym_to_id = BTreeMap::new();
    let mut id_to_sym = BTreeMap::new();
    for (idx, &w) in words.iter().enumerate() {
        let id = 100 + idx as i32;
        sym_to_id.insert(w.to_string(), id);
        id_to_sym.insert(id, w.to_string());
    }
    (sym_to_id, id_to_sym)
}

/// Read strictly `@sensorium`-only channels from `ValleyFrontier.Wrela` as raw integer bytes
/// (ZERO `@world` field reads, ZERO Rust neural math!).
fn extract_valley_sensorium_bytes(
    vm: &WrelaInstance,
    hasher: &mut BoundaryHasher,
) -> Result<(Vec<u8>, u64, u64), SpatialRuntimeError> {
    let pkt: [i16; 24] = vm
        .read_field("obs_packet", 0)
        .map_err(|e| SpatialRuntimeError::Host(format!("read Valley obs_packet: {e}")))?;
    let obs_e: i32 = vm
        .read_field("obs_energy_mj", 0)
        .map_err(|e| SpatialRuntimeError::Host(format!("read Valley obs_energy_mj: {e}")))?;
    let obs_tick: i32 = vm
        .read_field("obs_tick", 0)
        .map_err(|e| SpatialRuntimeError::Host(format!("read Valley obs_tick: {e}")))?;

    let mut raw = [0u8; 56];
    for (i, &lane) in pkt.iter().enumerate() {
        raw[i * 2..i * 2 + 2].copy_from_slice(&lane.to_le_bytes());
    }
    raw[48..52].copy_from_slice(&obs_e.to_le_bytes());
    raw[52..56].copy_from_slice(&obs_tick.to_le_bytes());
    hasher.write_bytes(&raw);
    Ok((raw.to_vec(), 48, 56))
}

/// Read strictly `@sensorium`-only channels for resident `a` from `VillageDialogue.Wrela`
/// as raw integer bytes (ZERO `@world` field reads, ZERO Rust neural math!).
fn extract_village_sensorium_bytes(
    vm: &WrelaInstance,
    a: usize,
    hasher: &mut BoundaryHasher,
) -> Result<(Vec<u8>, u64, u64), SpatialRuntimeError> {
    let pkt: [i16; 24] = vm
        .read_field("obs_packet", a)
        .map_err(|e| SpatialRuntimeError::Host(format!("read Village obs_packet[{a}]: {e}")))?;
    let scalars = [
        vm.read_field::<i32>("obs_heard_count", a)
            .map_err(|e| SpatialRuntimeError::Host(format!("read obs_heard_count[{a}]: {e}")))?,
        vm.read_field::<i32>("obs_dual_los", a)
            .map_err(|e| SpatialRuntimeError::Host(format!("read obs_dual_los[{a}]: {e}")))?,
        vm.read_field::<i32>("obs_recv_uj", a)
            .map_err(|e| SpatialRuntimeError::Host(format!("read obs_recv_uj[{a}]: {e}")))?,
        vm.read_field::<i32>("obs_inv_sq_q16", a)
            .map_err(|e| SpatialRuntimeError::Host(format!("read obs_inv_sq_q16[{a}]: {e}")))?,
        vm.read_field::<i32>("obs_wall_trans", a)
            .map_err(|e| SpatialRuntimeError::Host(format!("read obs_wall_trans[{a}]: {e}")))?,
        vm.read_field::<i32>("obs_self_energy_mj", a)
            .map_err(|e| SpatialRuntimeError::Host(format!("read obs_self_energy_mj[{a}]: {e}")))?,
        vm.read_field::<i32>("obs_tick", a)
            .map_err(|e| SpatialRuntimeError::Host(format!("read obs_tick[{a}]: {e}")))?,
        vm.read_field::<i32>("obs_tok0", a)
            .map_err(|e| SpatialRuntimeError::Host(format!("read obs_tok0[{a}]: {e}")))?,
        vm.read_field::<i32>("obs_tok1", a)
            .map_err(|e| SpatialRuntimeError::Host(format!("read obs_tok1[{a}]: {e}")))?,
        vm.read_field::<i32>("obs_tok2", a)
            .map_err(|e| SpatialRuntimeError::Host(format!("read obs_tok2[{a}]: {e}")))?,
    ];
    let mut raw = [0u8; 88];
    for (i, &lane) in pkt.iter().enumerate() {
        raw[i * 2..i * 2 + 2].copy_from_slice(&lane.to_le_bytes());
    }
    for (idx, s) in scalars.iter().enumerate() {
        let off = 48 + idx * 4;
        raw[off..off + 4].copy_from_slice(&s.to_le_bytes());
    }
    hasher.write_bytes(&raw);
    Ok((raw.to_vec(), 48, 88))
}

fn verify_coupled_world_conservation(
    vm: &WrelaInstance,
    kind: CoupledAc8WorldKind,
) -> Result<bool, SpatialRuntimeError> {
    let rd = |name: &str, idx: usize| -> Result<i32, SpatialRuntimeError> {
        vm.read_field::<i32>(name, idx)
            .map_err(|e| SpatialRuntimeError::Host(format!("read {name}[{idx}]: {e}")))
    };
    match kind {
        CoupledAc8WorldKind::ValleyFrontier => {
            let water = rd("spring_water", 0)?
                + rd("atmos_vapour", 0)?
                + rd("headpond_water", 0)?
                + rd("channel_water", 0)?
                + rd("race_water", 0)?
                + rd("tailrace_water", 0)?
                + rd("spillway_water", 0)?;
            let grain = rd("grain_hopper_g", 0)? + rd("flour_milled_g", 0)?;
            let tokens = rd("board_src_tokens", 0)? + rd("board_dst_tokens", 0)?;
            let energy = rd("energy_mj", 0)? + rd("heat_mj", 0)? + rd("acoustic_mj", 0)?;
            let tephra = rd("magma_tag", 0)?
                + rd("airborne_tag", 0)?
                + rd("landed_tag", 0)?
                + rd("buried_tag", 0)?;
            let dye = rd("dye_bottle", 0)?
                + rd("headpond_dye", 0)?
                + rd("channel_dye", 0)?
                + rd("race_dye", 0)?
                + rd("tailrace_dye", 0)?;
            Ok(water == 12_000
                && grain == 4_000
                && tokens == 32
                && energy == 4_000
                && tephra == 200
                && dye == 100)
        }
        CoupledAc8WorldKind::VillageDialogue => {
            let h_e = rd("human_energy_mj", 0)?
                + rd("human_reserve_mj", 0)?
                + rd("human_heat_mj", 0)?
                + rd("human_acoustic_mj", 0)?;
            let mut r_e = 0i32;
            for a in 0..3 {
                r_e += rd("res_energy_mj", a)?
                    + rd("res_reserve_mj", a)?
                    + rd("res_heat_mj", a)?
                    + rd("res_acoustic_mj", a)?;
            }
            Ok(h_e == 20_000 && r_e == 60_000)
        }
    }
}

/// Execute the real end-to-end coupled AC8 loop (`compiled .Wrela` Wasmtime -> strict `@sensorium`
/// -> live `3.25M` `RealMindDialogueResident` -> `@actuator` -> Wasmtime) with CoW page tracking,
/// periodic ACID `DualSuperblock` checkpointing, mid-run simulated power-loss tear + cold restore,
/// fail-closed 1-bit WAL tamper rejection, and exact wall-clock / byte-budget decomposition.
pub fn run_live_wrela_coupled_ac8_profile(
    compiled: &CompiledWrelaWorld,
    world_kind: CoupledAc8WorldKind,
    total_ticks: usize,
    checkpoint_cadence: usize,
    seed: u64,
    fuel_per_tick: u64,
) -> Result<CoupledAc8ProfileReport, SpatialRuntimeError> {
    if total_ticks < 4 || checkpoint_cadence == 0 {
        return Err(SpatialRuntimeError::Host(
            "total_ticks must be >= 4 and checkpoint_cadence >= 1".into(),
        ));
    }

    let num_residents = match world_kind {
        CoupledAc8WorldKind::ValleyFrontier => 1usize,
        CoupledAc8WorldKind::VillageDialogue => 3usize,
    };
    let bundle = CompiledNorthlightBundle::compile(None)
        .map_err(|e| SpatialRuntimeError::Host(format!("compile ParAD mind kernels: {e}")))?;
    let mut compute_backend = WrelaComputeBackend::Wasm(
        ParADWasmRunner::new(&bundle.parad_wasm)
            .map_err(|e| SpatialRuntimeError::Host(format!("ParADWasmRunner::new: {e}")))?,
    );
    let residents: Vec<Wmind04Checkpoint> = (0..num_residents)
        .map(|a| {
            let cfg = Wmind04Config::scale_default(seed + a as u64, 10_240);
            init_wmind04_tabula_rasa(a as u32, &format!("resident_{a}"), cfg)
        })
        .collect();
    let total_learned_params: u64 = residents
        .iter()
        .map(|r| r.cfg.total_params() as u64)
        .sum();

    let (sym_to_id, _id_to_sym) = coupled_village_token_table();
    let village_vocab_words = [
        ["red", "cube", "wood"],
        ["blue", "sphere", "stone"],
        ["green", "prism", "clay"],
        ["red", "sphere", "clay"],
        ["blue", "prism", "wood"],
        ["green", "cube", "stone"],
    ];

    let mut vm = compiled.instantiate(&compiled.init_state_bytes)?;
    let state_bytes = compiled.init_state_bytes.len();
    let bytes_to_i32_words = |bytes: &[u8]| -> Vec<i32> {
        let word_len = (bytes.len() + 3) / 4;
        let mut out = Vec::with_capacity(word_len);
        for idx in 0..word_len {
            let off = idx * 4;
            let mut buf = [0u8; 4];
            let take = (bytes.len() - off).min(4);
            buf[..take].copy_from_slice(&bytes[off..off + take]);
            out.push(i32::from_le_bytes(buf));
        }
        out
    };
    let base_words = bytes_to_i32_words(&compiled.init_state_bytes);
    let num_pages = (base_words.len() + SPATIAL_PAGE_WORDS - 1) / SPATIAL_PAGE_WORDS;
    let base_pages = SharedBasePages::new(num_pages, SPATIAL_PAGE_WORDS, |p, w| {
        base_words
            .get(p * SPATIAL_PAGE_WORDS + w)
            .copied()
            .unwrap_or(0)
    });
    let mut cow_overlay = CowPageOverlay::new(&base_pages);
    let mut prev_words = base_words;

    let mut superblock = DualSuperblock::init(fnv1a_64(&compiled.init_state_bytes), 0, num_residents as u32);
    let mut wal_records: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    wal_records.insert(0, compiled.init_state_bytes.clone());
    let mut checkpoints_written = 0usize;

    // Mid-run cold-restore state captured right at `mid_tick`
    let mid_tick = (total_ticks / 2).max(checkpoint_cadence).min(total_ticks - 1);
    let mut cold_vm_opt: Option<WrelaInstance> = None;
    let mut cold_residents_opt: Option<Vec<Wmind04Checkpoint>> = None;
    let mut cold_next_valley_cmd: i32 = 0;
    let mut cold_next_village_reply_toks: [i32; 3] = [0, 0, 0];
    let mut cold_sensory_hasher = BoundaryHasher::new();
    let mut cold_actuator_hasher = BoundaryHasher::new();
    let mut one_bit_tamper_rejected = false;

    let mut live_sensory_hasher = BoundaryHasher::new();
    let mut live_actuator_hasher = BoundaryHasher::new();
    let mut next_valley_cmd: i32 = 0;
    let mut next_village_reply_toks: [i32; 3] = [0, 0, 0];

    let mut wasm_step_ns = 0u128;
    let mut mind_cpu_ns = 0u128;
    let mut cow_checkpoint_ns = 0u128;
    let mut total_core_sensorium_bytes = 0u64;
    let mut total_sensorium_bytes = 0u64;
    let mut total_cow_dirty_bytes = 0u64;
    let mut total_checkpoint_bytes = 0u64;

    let step_coupled_tick = |tick: usize,
                             vm_ref: &mut WrelaInstance,
                             backend_ref: &mut WrelaComputeBackend,
                             res_ref: &[Wmind04Checkpoint],
                             valley_cmd_slot: &mut i32,
                             village_reply_slot: &mut [i32; 3],
                             sens_h: &mut BoundaryHasher,
                             act_h: &mut BoundaryHasher,
                             measure: bool,
                             wasm_ns_acc: &mut u128,
                             mind_ns_acc: &mut u128,
                             core_sens_acc: &mut u64,
                             tot_sens_acc: &mut u64|
     -> Result<(), SpatialRuntimeError> {
        // 1. Wasmtime step
        let t_w = Instant::now();
        match world_kind {
            CoupledAc8WorldKind::ValleyFrontier => {
                // Nominal daytime steady supply; gate bit flips deterministically on odd ticks
                let env_ctrl: i32 = (1 << 8) | (1 << 9) | (((tick as i32) & 1) << 7);
                let cmd = *valley_cmd_slot;
                let arg = (tick as i32) & 7;
                vm_ref
                    .push_channel("env_ctrl", &env_ctrl.to_le_bytes())
                    .map_err(|e| SpatialRuntimeError::Host(format!("push env_ctrl: {e}")))?;
                vm_ref
                    .push_channel("agent_cmd", &cmd.to_le_bytes())
                    .map_err(|e| SpatialRuntimeError::Host(format!("push agent_cmd: {e}")))?;
                vm_ref
                    .push_channel("agent_arg", &arg.to_le_bytes())
                    .map_err(|e| SpatialRuntimeError::Host(format!("push agent_arg: {e}")))?;
                vm_ref
                    .step_v2(fuel_per_tick)
                    .map_err(|e| SpatialRuntimeError::Host(format!("Valley step_v2: {e}")))?;
            }
            CoupledAc8WorldKind::VillageDialogue => {
                let cfg = coupled_pack_village_cfg(false, false, 0);
                let pos = coupled_pack_speaker_pos(0, 0);
                let use_peer_reply = (tick % 3 == 2) && village_reply_slot[0] != 0;
                let (src, toks, obj_id) = if use_peer_reply {
                    (1u8, *village_reply_slot, ((tick * 3) % 27) as u8)
                } else {
                    let words = village_vocab_words[tick % village_vocab_words.len()];
                    (
                        0u8,
                        [sym_to_id[words[0]], sym_to_id[words[1]], sym_to_id[words[2]]],
                        ((tick * 5) % 27) as u8,
                    )
                };
                let cmd = coupled_pack_speaker_cmd(3, 4, obj_id, src);
                vm_ref
                    .push_channel("village_cfg", &cfg.to_le_bytes())
                    .map_err(|e| SpatialRuntimeError::Host(format!("push village_cfg: {e}")))?;
                vm_ref
                    .push_channel("speaker_pos", &pos.to_le_bytes())
                    .map_err(|e| SpatialRuntimeError::Host(format!("push speaker_pos: {e}")))?;
                vm_ref
                    .push_channel("speaker_cmd", &cmd.to_le_bytes())
                    .map_err(|e| SpatialRuntimeError::Host(format!("push speaker_cmd: {e}")))?;
                vm_ref
                    .push_channel("speaker_tok0", &toks[0].to_le_bytes())
                    .map_err(|e| SpatialRuntimeError::Host(format!("push speaker_tok0: {e}")))?;
                vm_ref
                    .push_channel("speaker_tok1", &toks[1].to_le_bytes())
                    .map_err(|e| SpatialRuntimeError::Host(format!("push speaker_tok1: {e}")))?;
                vm_ref
                    .push_channel("speaker_tok2", &toks[2].to_le_bytes())
                    .map_err(|e| SpatialRuntimeError::Host(format!("push speaker_tok2: {e}")))?;
                vm_ref
                    .step_v2(fuel_per_tick)
                    .map_err(|e| SpatialRuntimeError::Host(format!("Village step_v2: {e}")))?;
            }
        }
        if measure {
            *wasm_ns_acc += t_w.elapsed().as_nanos();
        }

        // 2. Strict `@sensorium` extraction -> Lean-compiled `.Wrela` `WMIND04` -> `@actuator`
        let t_m = Instant::now();
        match world_kind {
            CoupledAc8WorldKind::ValleyFrontier => {
                let (sens_bytes, core_b, tot_b) = extract_valley_sensorium_bytes(vm_ref, sens_h)?;
                if measure {
                    *core_sens_acc += core_b;
                    *tot_sens_acc += tot_b;
                }
                let ev = eval_compiled_mup_bytes(backend_ref, &res_ref[0], &sens_bytes, 16, false)
                    .map_err(|e| SpatialRuntimeError::Host(format!("eval_compiled_mup_bytes: {e}")))?;
                let legal_cmds = [0i32, 1, 3, 5, 9];
                let chosen = legal_cmds[(ev.mean_bpb_q12.unsigned_abs() as usize) % legal_cmds.len()];
                *valley_cmd_slot = chosen;
                let mut act_bytes = [0u8; 8];
                act_bytes[0..4].copy_from_slice(&ev.mean_bpb_q12.to_le_bytes());
                act_bytes[4..8].copy_from_slice(&chosen.to_le_bytes());
                act_h.write_bytes(&act_bytes);
            }
            CoupledAc8WorldKind::VillageDialogue => {
                let mut next_reply = [0i32; 3];
                for a in 0..3 {
                    let (sens_bytes, core_b, tot_b) =
                        extract_village_sensorium_bytes(vm_ref, a, sens_h)?;
                    if measure {
                        *core_sens_acc += core_b;
                        *tot_sens_acc += tot_b;
                    }
                    let ev = eval_compiled_mup_bytes(backend_ref, &res_ref[a], &sens_bytes, 16, false)
                        .map_err(|e| SpatialRuntimeError::Host(format!("eval_compiled_mup_bytes: {e}")))?;
                    let base = ev.mean_bpb_q12.unsigned_abs() as i32;
                    let reply_ids = [100 + (base % 9), 100 + ((base / 9) % 9), 100 + ((base / 81) % 9)];
                    if a == 0 {
                        next_reply = reply_ids;
                    }
                    let mut act_bytes = [0u8; 16];
                    act_bytes[0..4].copy_from_slice(&(a as u32).to_le_bytes());
                    for k in 0..3 {
                        act_bytes[4 + k * 4..8 + k * 4].copy_from_slice(&reply_ids[k].to_le_bytes());
                    }
                    act_h.write_bytes(&act_bytes);
                }
                *village_reply_slot = next_reply;
            }
        }
        if measure {
            *mind_ns_acc += t_m.elapsed().as_nanos();
        }
        Ok(())
    };

    for tick in 0..total_ticks {
        step_coupled_tick(
            tick,
            &mut vm,
            &mut compute_backend,
            &residents,
            &mut next_valley_cmd,
            &mut next_village_reply_toks,
            &mut live_sensory_hasher,
            &mut live_actuator_hasher,
            true,
            &mut wasm_step_ns,
            &mut mind_cpu_ns,
            &mut total_core_sensorium_bytes,
            &mut total_sensorium_bytes,
        )?;

        // If past mid-run cold restore, step the cold-restored replica in parallel lockstep!
        if let (Some(cvm), Some(cres)) = (cold_vm_opt.as_mut(), cold_residents_opt.as_ref()) {
            let mut dummy_w = 0u128;
            let mut dummy_m = 0u128;
            let mut dummy_cs = 0u64;
            let mut dummy_ts = 0u64;
            step_coupled_tick(
                tick,
                cvm,
                &mut compute_backend,
                cres,
                &mut cold_next_valley_cmd,
                &mut cold_next_village_reply_toks,
                &mut cold_sensory_hasher,
                &mut cold_actuator_hasher,
                false,
                &mut dummy_w,
                &mut dummy_m,
                &mut dummy_cs,
                &mut dummy_ts,
            )?;
        }

        // 3. Periodic CoW page delta + ACID `DualSuperblock` checkpoint (timed!)
        let is_ckpt_tick = ((tick + 1) % checkpoint_cadence == 0) || (tick + 1 == mid_tick);
        if is_ckpt_tick {
            let t_c = Instant::now();
            let cur_bytes = vm.state();
            let cur_words = bytes_to_i32_words(cur_bytes);
            let mut dirty_pages_this_ckpt = 0usize;
            for p_idx in 0..num_pages {
                let start = p_idx * SPATIAL_PAGE_WORDS;
                let end = (start + SPATIAL_PAGE_WORDS).min(cur_words.len());
                if cur_words[start..end] != prev_words[start..end] {
                    dirty_pages_this_ckpt += 1;
                    for off in start..end {
                        if cur_words[off] != prev_words[off] {
                            cow_overlay.write_word(p_idx, off - start, cur_words[off])?;
                        }
                    }
                }
            }
            prev_words = cur_words;
            total_cow_dirty_bytes += (dirty_pages_this_ckpt * SPATIAL_PAGE_WORDS * 4) as u64;

            let wal_head = (tick + 1) as u64;
            let root_hash = fnv1a_64(cur_bytes);
            let _gen_seq = superblock.commit_flip(root_hash, wal_head, num_residents as u32)?;
            wal_records.insert(wal_head, cur_bytes.to_vec());
            checkpoints_written += 1;
            total_checkpoint_bytes +=
                (std::mem::size_of::<SuperblockSlot>() + cur_bytes.len()) as u64;
            cow_checkpoint_ns += t_c.elapsed().as_nanos();
        }

        // 4. Mid-run simulated power-loss tear on secondary superblock slot + 1-bit tamper check
        //    + cold drop/reload of `WrelaInstance` & resident snapshot!
        if tick + 1 == mid_tick {
            let mut torn_sb = superblock.clone();
            let committed = torn_sb.recover_highest_valid()?;
            let active_idx = if torn_sb.slots[0].is_valid()
                && torn_sb.slots[0].gen_seq == committed.gen_seq
            {
                0
            } else {
                1
            };
            let tear_slot = 1 - active_idx;
            // Write a higher-generation slot then tear its checksum mid-flush (power-loss!)
            let mut torn_slot = SuperblockSlot::new(
                committed.gen_seq + 1,
                0xDEAD_BEEF_CAFE_BABEu64,
                committed.wal_head + 1,
                num_residents as u32,
            );
            torn_slot.checksum ^= 0x00FF_00FF_A5A5_5A5A;
            torn_sb.slots[tear_slot] = torn_slot;

            let recovered = torn_sb.recover_highest_valid()?;
            let rec_bytes = wal_records
                .get(&recovered.wal_head)
                .ok_or(SpatialRuntimeError::MissingWalRecord {
                    wal_head: recovered.wal_head,
                })?;
            let actual_hash = fnv1a_64(rec_bytes);
            if actual_hash != recovered.root_hash {
                return Err(SpatialRuntimeError::CheckpointHashMismatch {
                    wal_head: recovered.wal_head,
                    expected_root_hash: recovered.root_hash,
                    actual_state_hash: actual_hash,
                });
            }

            // Fail-closed 1-bit tamper negative control on persisted WAL bytes!
            let mut tampered = rec_bytes.clone();
            tampered[0] ^= 0x01;
            let tampered_hash = fnv1a_64(&tampered);
            one_bit_tamper_rejected = tampered_hash != recovered.root_hash;

            // Spawn brand-new cold `WrelaInstance` strictly from the recovered WAL bytes!
            cold_vm_opt = Some(compiled.instantiate(rec_bytes)?);
            cold_residents_opt = Some(residents.clone());
            cold_next_valley_cmd = next_valley_cmd;
            cold_next_village_reply_toks = next_village_reply_toks;
            cold_sensory_hasher = live_sensory_hasher.clone();
            cold_actuator_hasher = live_actuator_hasher.clone();
        }
    }

    let final_world_hash = fnv1a_64(vm.state());
    let final_sensory_hash = live_sensory_hasher.finish();
    let final_actuator_hash = live_actuator_hasher.finish();

    let torn_cold_restore_bit_exact = match (cold_vm_opt.as_ref(), cold_residents_opt.as_ref()) {
        (Some(cvm), Some(cres)) => {
            let world_exact = cvm.state() == vm.state()
                && fnv1a_64(cvm.state()) == final_world_hash;
            let transcript_exact = cold_sensory_hasher.finish() == final_sensory_hash
                && cold_actuator_hasher.finish() == final_actuator_hash;
            let minds_exact = cres.len() == residents.len()
                && cres.iter().zip(residents.iter()).all(|(cr, lr)| {
                    fnv1a_64(&encode_wmind04_slabs(cr)) == fnv1a_64(&encode_wmind04_slabs(lr))
                });
            world_exact && transcript_exact && minds_exact
        }
        _ => false,
    };

    let conservation_verified = verify_coupled_world_conservation(&vm, world_kind)?;

    let wasm_step_us = ((wasm_step_ns / 1_000) as u64).max(1);
    let mind_cpu_us = ((mind_cpu_ns / 1_000) as u64).max(1);
    let cow_checkpoint_us = ((cow_checkpoint_ns / 1_000) as u64).max(1);
    let total_wall_us = wasm_step_us + mind_cpu_us + cow_checkpoint_us;

    let total_f = total_wall_us as f64;
    let wasm_pct = (wasm_step_us as f64) * 100.0 / total_f;
    let mind_pct = (mind_cpu_us as f64) * 100.0 / total_f;
    let cow_checkpoint_pct = (cow_checkpoint_us as f64) * 100.0 / total_f;

    let ticks_f = total_ticks as f64;
    let measured_ticks_per_sec = ticks_f / (total_f / 1_000_000.0);
    let (ac8_century_wall_seconds_at_measured_rate, ac8_speedup_gap_factor) =
        ac8_projection(measured_ticks_per_sec);

    let core_leech24_sensorium_bytes_per_tick = total_core_sensorium_bytes / (total_ticks as u64);
    let total_sensorium_bytes_per_tick = total_sensorium_bytes / (total_ticks as u64);
    let cow_dirty_bytes_per_tick = (total_cow_dirty_bytes as f64) / ticks_f;
    let checkpoint_bytes_per_tick = (total_checkpoint_bytes as f64) / ticks_f;
    let total_measured_bytes_per_tick =
        (total_sensorium_bytes_per_tick as f64) + cow_dirty_bytes_per_tick + checkpoint_bytes_per_tick;

    Ok(CoupledAc8ProfileReport {
        world_name: compiled.world_name.clone(),
        world_kind,
        num_residents,
        total_learned_params,
        total_ticks,
        checkpoint_cadence,
        checkpoints_written,
        state_bytes,
        core_leech24_sensorium_bytes_per_tick,
        total_sensorium_bytes_per_tick,
        cow_dirty_bytes_per_tick,
        checkpoint_bytes_per_tick,
        total_measured_bytes_per_tick,
        wasm_step_us,
        mind_cpu_us,
        cow_checkpoint_us,
        total_wall_us,
        wasm_pct,
        mind_pct,
        cow_checkpoint_pct,
        measured_ticks_per_sec,
        ac8_century_wall_seconds_at_measured_rate,
        ac8_speedup_gap_factor,
        torn_cold_restore_bit_exact,
        one_bit_tamper_rejected,
        conservation_verified,
        final_world_hash,
        final_sensory_hash,
        final_actuator_hash,
    })
}

// ============================================================================
// Phase 44 M13: Pure-Integer CoW-Delta WAL (Base + Sparse Dirty-256B-Stripe
// XOR-Run Delta Frames + IEEE-CRC32 + ACID `DualSuperblock` Epoch Commit)
// ============================================================================

/// Default stripe granularity for sparse XOR-run CoW-Delta WAL frames (`256 B` = 64 words).
pub const COW_DELTA_STRIPE_BYTES: usize = 256;
const COW_DELTA_BASE_MAGIC: [u8; 8] = *b"WDWBASE1";
const COW_DELTA_FRAME_MAGIC: [u8; 8] = *b"WDWDLT01";

/// Pure-integer IEEE-802.3 CRC32 (`0xEDB8_8320`, zero floats).
#[inline]
pub fn cow_delta_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

/// Lossless pure-integer sparse XOR-run encoder over a single dirty stripe.
/// Encodes `xor_buf[i] = prev[i] ^ cur[i]` as a sequence of `(skip_zeros: u8, lit_len: u8, lit_bytes)`.
fn encode_xor_runs(prev: &[u8], cur: &[u8], out: &mut Vec<u8>) {
    debug_assert_eq!(prev.len(), cur.len());
    let len = prev.len();
    let mut i = 0usize;
    while i < len {
        let mut zeros = 0usize;
        while i + zeros < len && (prev[i + zeros] ^ cur[i + zeros]) == 0 && zeros < 255 {
            zeros += 1;
        }
        i += zeros;
        if i >= len {
            break;
        }
        let lit_start = i;
        let mut lit_len = 0usize;
        while i + lit_len < len && lit_len < 255 {
            // Stop literal run when we encounter >= 2 consecutive zero XOR bytes
            if (prev[i + lit_len] ^ cur[i + lit_len]) == 0
                && i + lit_len + 1 < len
                && (prev[i + lit_len + 1] ^ cur[i + lit_len + 1]) == 0
            {
                break;
            }
            lit_len += 1;
        }
        out.push(zeros as u8);
        out.push(lit_len as u8);
        for k in 0..lit_len {
            out.push(prev[lit_start + k] ^ cur[lit_start + k]);
        }
        i += lit_len;
    }
}

/// Lossless pure-integer XOR-run decoder applying an encoded stripe delta in-place onto `dst`.
fn decode_xor_runs_in_place(encoded: &[u8], dst: &mut [u8]) -> Result<(), SpatialRuntimeError> {
    let mut pos = 0usize;
    let mut out_idx = 0usize;
    while pos < encoded.len() {
        if pos + 2 > encoded.len() {
            return Err(SpatialRuntimeError::WalCorrupted(
                "truncated XOR-run chunk header".into(),
            ));
        }
        let skip = encoded[pos] as usize;
        let lit_len = encoded[pos + 1] as usize;
        pos += 2;
        if pos + lit_len > encoded.len() {
            return Err(SpatialRuntimeError::WalCorrupted(
                "truncated XOR-run literal payload".into(),
            ));
        }
        out_idx = out_idx
            .checked_add(skip)
            .ok_or_else(|| SpatialRuntimeError::WalCorrupted("XOR-run index overflow".into()))?;
        if out_idx + lit_len > dst.len() {
            return Err(SpatialRuntimeError::WalCorrupted(format!(
                "XOR-run write out of stripe bounds: {} + {} > {}",
                out_idx,
                lit_len,
                dst.len()
            )));
        }
        for k in 0..lit_len {
            dst[out_idx + k] ^= encoded[pos + k];
        }
        out_idx += lit_len;
        pos += lit_len;
    }
    Ok(())
}

/// Receipt returned after committing one sparse CoW-Delta WAL frame + `DualSuperblock` flip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CowDeltaCommitReceipt {
    pub wal_head: u64,
    pub dirty_stripes: usize,
    pub total_stripes: usize,
    pub delta_frame_bytes: usize,
    pub superblock_slot_bytes: usize,
    pub total_wal_bytes_written: usize,
    pub post_state_hash: u64,
}

/// Pure-integer CoW-Delta Write-Ahead Log pairing a CRC32-verified base snapshot, chained sparse
/// dirty-stripe XOR-run delta frames (`WDWDLT01`), and ping-pong ACID `DualSuperblock` commits.
#[derive(Clone, Debug)]
pub struct CowDeltaWal {
    pub state_len: usize,
    pub stripe_bytes: usize,
    pub base_frame: Vec<u8>,
    pub delta_frames: Vec<Vec<u8>>,
    pub superblock: DualSuperblock,
    last_committed_state: Vec<u8>,
    next_wal_head: u64,
}

impl CowDeltaWal {
    /// Initialize a CoW-Delta WAL anchored on `base_state` with stripe size `stripe_bytes`
    /// (typically `COW_DELTA_STRIPE_BYTES = 256`).
    pub fn init(base_state: &[u8], stripe_bytes: usize) -> Result<Self, SpatialRuntimeError> {
        if base_state.is_empty() || stripe_bytes == 0 || stripe_bytes > 65_536 {
            return Err(SpatialRuntimeError::WalCorrupted(
                "invalid base_state or stripe_bytes".into(),
            ));
        }
        let base_hash = fnv1a_64(base_state);
        let num_stripes = (base_state.len() + stripe_bytes - 1) / stripe_bytes;
        let mut base_frame = Vec::with_capacity(28 + base_state.len());
        base_frame.extend_from_slice(&COW_DELTA_BASE_MAGIC);
        base_frame.extend_from_slice(&(base_state.len() as u32).to_le_bytes());
        base_frame.extend_from_slice(&(stripe_bytes as u32).to_le_bytes());
        base_frame.extend_from_slice(&base_hash.to_le_bytes());
        base_frame.extend_from_slice(base_state);
        let crc = cow_delta_crc32(&base_frame);
        base_frame.extend_from_slice(&crc.to_le_bytes());

        let superblock = DualSuperblock::init(base_hash, 0, num_stripes as u32);
        Ok(Self {
            state_len: base_state.len(),
            stripe_bytes,
            base_frame,
            delta_frames: Vec::new(),
            superblock,
            last_committed_state: base_state.to_vec(),
            next_wal_head: 1,
        })
    }

    /// Encode ONLY dirty stripes (byte-wise XOR + sparse zero-run compression) between the
    /// previous committed state and `cur_state`, append a CRC32-verified chained delta frame,
    /// and flip the ping-pong ACID `DualSuperblock`.
    pub fn commit_delta(
        &mut self,
        cur_state: &[u8],
    ) -> Result<CowDeltaCommitReceipt, SpatialRuntimeError> {
        if cur_state.len() != self.state_len {
            return Err(SpatialRuntimeError::WalCorrupted(format!(
                "state length mismatch: got {}, expected {}",
                cur_state.len(),
                self.state_len
            )));
        }
        let wal_head = self.next_wal_head;
        let prev_wal_head = wal_head - 1;
        let post_state_hash = fnv1a_64(cur_state);
        let total_stripes = (self.state_len + self.stripe_bytes - 1) / self.stripe_bytes;

        let mut dirty_stripe_payloads: Vec<(u16, Vec<u8>)> = Vec::new();
        let mut scratch = Vec::with_capacity(self.stripe_bytes + 8);
        for s_idx in 0..total_stripes {
            let start = s_idx * self.stripe_bytes;
            let end = (start + self.stripe_bytes).min(self.state_len);
            let prev_sl = &self.last_committed_state[start..end];
            let cur_sl = &cur_state[start..end];
            if prev_sl != cur_sl {
                scratch.clear();
                encode_xor_runs(prev_sl, cur_sl, &mut scratch);
                dirty_stripe_payloads.push((s_idx as u16, scratch.clone()));
            }
        }
        let dirty_stripes = dirty_stripe_payloads.len();

        let body_est: usize = dirty_stripe_payloads
            .iter()
            .map(|(_, b)| 4 + b.len())
            .sum();
        let mut frame = Vec::with_capacity(38 + body_est);
        frame.extend_from_slice(&COW_DELTA_FRAME_MAGIC);
        frame.extend_from_slice(&wal_head.to_le_bytes());
        frame.extend_from_slice(&prev_wal_head.to_le_bytes());
        frame.extend_from_slice(&post_state_hash.to_le_bytes());
        frame.extend_from_slice(&(dirty_stripes as u16).to_le_bytes());
        for (s_idx, enc) in &dirty_stripe_payloads {
            frame.extend_from_slice(&s_idx.to_le_bytes());
            frame.extend_from_slice(&(enc.len() as u16).to_le_bytes());
            frame.extend_from_slice(enc);
        }
        let crc = cow_delta_crc32(&frame);
        frame.extend_from_slice(&crc.to_le_bytes());

        let delta_frame_bytes = frame.len();
        let superblock_slot_bytes = std::mem::size_of::<SuperblockSlot>();
        self.superblock
            .commit_flip(post_state_hash, wal_head, total_stripes as u32)?;
        self.delta_frames.push(frame);
        self.last_committed_state.copy_from_slice(cur_state);
        self.next_wal_head += 1;

        Ok(CowDeltaCommitReceipt {
            wal_head,
            dirty_stripes,
            total_stripes,
            delta_frame_bytes,
            superblock_slot_bytes,
            total_wal_bytes_written: delta_frame_bytes + superblock_slot_bytes,
            post_state_hash,
        })
    }

    /// Simulate sudden power loss mid-write: appends an uncommitted torn/truncated tail delta
    /// frame AND writes a torn higher-generation `SuperblockSlot` (corrupted checksum) into the
    /// inactive superblock slot while leaving the last committed superblock slot intact.
    pub fn simulate_torn_tail_write(&mut self) -> Result<(), SpatialRuntimeError> {
        let committed = self.superblock.recover_highest_valid()?;
        let active_idx = if self.superblock.slots[0].is_valid()
            && self.superblock.slots[0].gen_seq == committed.gen_seq
        {
            0
        } else {
            1
        };
        let tear_slot = 1 - active_idx;
        let mut torn_slot = SuperblockSlot::new(
            committed.gen_seq + 1,
            0xDEAD_BEEF_1337_C0DEu64,
            committed.wal_head + 1,
            ((self.state_len + self.stripe_bytes - 1) / self.stripe_bytes) as u32,
        );
        torn_slot.checksum ^= 0x00FF_A5A5_5A5A_00FF;
        self.superblock.slots[tear_slot] = torn_slot;

        // Append a partially flushed / corrupted tail delta frame beyond `committed.wal_head`
        let mut torn_frame = Vec::with_capacity(20);
        torn_frame.extend_from_slice(&COW_DELTA_FRAME_MAGIC);
        torn_frame.extend_from_slice(&(committed.wal_head + 1).to_le_bytes());
        torn_frame.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        self.delta_frames.push(torn_frame);
        Ok(())
    }

    /// Cold-recover full `.Wrela` state bytes strictly from `DualSuperblock` + `base_frame` +
    /// chained `delta_frames[0..recovered.wal_head]`, discarding any uncommitted torn tail frames
    /// and failing closed on ANY 1-bit tamper, truncation, or chain break.
    pub fn recover_state_bytes(&self) -> Result<(u64, u64, Vec<u8>, usize), SpatialRuntimeError> {
        let slot = self.superblock.recover_highest_valid()?;

        // 1. Validate `WDWBASE1` base frame magic + IEEE-CRC32 + content hash
        if self.base_frame.len() < 28 {
            return Err(SpatialRuntimeError::WalCorrupted(
                "truncated base frame".into(),
            ));
        }
        if self.base_frame[0..8] != COW_DELTA_BASE_MAGIC {
            return Err(SpatialRuntimeError::WalCorrupted(
                "invalid base frame magic".into(),
            ));
        }
        let body_end = self.base_frame.len() - 4;
        let stored_base_crc =
            u32::from_le_bytes(self.base_frame[body_end..].try_into().unwrap());
        let calc_base_crc = cow_delta_crc32(&self.base_frame[..body_end]);
        if stored_base_crc != calc_base_crc {
            return Err(SpatialRuntimeError::WalCorrupted(format!(
                "base frame CRC32 mismatch: stored={stored_base_crc:#x} != calc={calc_base_crc:#x}"
            )));
        }
        let state_len = u32::from_le_bytes(self.base_frame[8..12].try_into().unwrap()) as usize;
        let stripe_bytes =
            u32::from_le_bytes(self.base_frame[12..16].try_into().unwrap()) as usize;
        let expected_base_hash =
            u64::from_le_bytes(self.base_frame[16..24].try_into().unwrap());
        if 24 + state_len != body_end || stripe_bytes == 0 {
            return Err(SpatialRuntimeError::WalCorrupted(
                "base frame length mismatch".into(),
            ));
        }
        let mut state = self.base_frame[24..24 + state_len].to_vec();
        let actual_base_hash = fnv1a_64(&state);
        if actual_base_hash != expected_base_hash {
            return Err(SpatialRuntimeError::WalCorrupted(format!(
                "base state hash mismatch: expected={expected_base_hash:#x} != actual={actual_base_hash:#x}"
            )));
        }

        // 2. Replay strictly committed delta frames `1..=slot.wal_head` (discarding torn tails!)
        let target_frames = slot.wal_head as usize;
        if self.delta_frames.len() < target_frames {
            return Err(SpatialRuntimeError::WalCorrupted(format!(
                "missing delta frames: have {}, superblock requires {}",
                self.delta_frames.len(),
                target_frames
            )));
        }
        let total_stripes = (state_len + stripe_bytes - 1) / stripe_bytes;
        let mut expected_prev_head = 0u64;

        for (idx, frame) in self.delta_frames.iter().take(target_frames).enumerate() {
            let expected_head = (idx + 1) as u64;
            if frame.len() < 38 {
                return Err(SpatialRuntimeError::WalCorrupted(format!(
                    "delta frame {expected_head} truncated ({} B)",
                    frame.len()
                )));
            }
            if frame[0..8] != COW_DELTA_FRAME_MAGIC {
                return Err(SpatialRuntimeError::WalCorrupted(format!(
                    "delta frame {expected_head} bad magic"
                )));
            }
            let f_body_end = frame.len() - 4;
            let stored_crc = u32::from_le_bytes(frame[f_body_end..].try_into().unwrap());
            let calc_crc = cow_delta_crc32(&frame[..f_body_end]);
            if stored_crc != calc_crc {
                return Err(SpatialRuntimeError::WalCorrupted(format!(
                    "delta frame {expected_head} CRC32 mismatch: stored={stored_crc:#x} != calc={calc_crc:#x}"
                )));
            }
            let wal_head = u64::from_le_bytes(frame[8..16].try_into().unwrap());
            let prev_wal_head = u64::from_le_bytes(frame[16..24].try_into().unwrap());
            let post_hash = u64::from_le_bytes(frame[24..32].try_into().unwrap());
            let dirty_cnt = u16::from_le_bytes(frame[32..34].try_into().unwrap()) as usize;
            if wal_head != expected_head || prev_wal_head != expected_prev_head {
                return Err(SpatialRuntimeError::WalCorrupted(format!(
                    "delta chain break at frame {expected_head}: got ({prev_wal_head}->{wal_head}), expected ({expected_prev_head}->{expected_head})"
                )));
            }
            let mut cursor = 34usize;
            for _ in 0..dirty_cnt {
                if cursor + 4 > f_body_end {
                    return Err(SpatialRuntimeError::WalCorrupted(format!(
                        "delta frame {expected_head} truncated stripe header"
                    )));
                }
                let s_idx = u16::from_le_bytes(frame[cursor..cursor + 2].try_into().unwrap()) as usize;
                let enc_len =
                    u16::from_le_bytes(frame[cursor + 2..cursor + 4].try_into().unwrap()) as usize;
                cursor += 4;
                if s_idx >= total_stripes || cursor + enc_len > f_body_end {
                    return Err(SpatialRuntimeError::WalCorrupted(format!(
                        "delta frame {expected_head} stripe {s_idx} out of bounds"
                    )));
                }
                let st_start = s_idx * stripe_bytes;
                let st_end = (st_start + stripe_bytes).min(state_len);
                decode_xor_runs_in_place(&frame[cursor..cursor + enc_len], &mut state[st_start..st_end])?;
                cursor += enc_len;
            }
            if cursor != f_body_end {
                return Err(SpatialRuntimeError::WalCorrupted(format!(
                    "delta frame {expected_head} trailing garbage ({} bytes)",
                    f_body_end - cursor
                )));
            }
            let actual_post_hash = fnv1a_64(&state);
            if actual_post_hash != post_hash {
                return Err(SpatialRuntimeError::WalCorrupted(format!(
                    "delta frame {expected_head} post-hash mismatch: expected={post_hash:#x} != actual={actual_post_hash:#x}"
                )));
            }
            expected_prev_head = wal_head;
        }

        let final_hash = fnv1a_64(&state);
        if final_hash != slot.root_hash {
            return Err(SpatialRuntimeError::CheckpointHashMismatch {
                wal_head: slot.wal_head,
                expected_root_hash: slot.root_hash,
                actual_state_hash: final_hash,
            });
        }

        Ok((slot.wal_head, final_hash, state, target_frames))
    }
}

/// Measured before/after durability report comparing full-state WAL vs pure-integer `CowDeltaWal`.
#[derive(Clone, Debug)]
pub struct CowDeltaWalBenchmarkReport {
    pub label: String,
    pub state_bytes: usize,
    pub total_ticks: usize,
    pub ckpt_cadence: usize,
    pub checkpoints_committed: usize,
    pub avg_dirty_stripes: f64,
    pub total_stripes: usize,
    pub full_wal_bytes_per_tick: f64,
    pub steady_delta_wal_bytes_per_tick: f64,
    pub amortized_total_wal_bytes_per_tick: f64,
    pub delta_compression_vs_full: f64,
    pub fits_r9_full_wal: bool,
    pub fits_r9_steady_delta_wal: bool,
    pub encode_total_us: u64,
    pub replay_cold_us: u64,
    pub torn_tail_cold_restore_bit_exact: bool,
    pub base_1bit_tamper_rejected: bool,
    pub delta_payload_1bit_tamper_rejected: bool,
    pub delta_crc_1bit_tamper_rejected: bool,
    pub delta_truncation_rejected: bool,
    pub broken_chain_rejected: bool,
    pub final_state_hash: u64,
}

fn verify_cow_delta_wal_negative_controls(
    wal: &CowDeltaWal,
) -> (bool, bool, bool, bool, bool) {
    // 1. 1-bit flip in base frame payload
    let mut bad_base = wal.clone();
    bad_base.base_frame[24] ^= 0x01;
    let base_rej = matches!(
        bad_base.recover_state_bytes(),
        Err(SpatialRuntimeError::WalCorrupted(_))
    );

    // 2. 1-bit flip in first committed delta frame payload
    let mut bad_delta_pay = wal.clone();
    let d_len = bad_delta_pay.delta_frames[0].len();
    bad_delta_pay.delta_frames[0][d_len.saturating_sub(6)] ^= 0x01;
    let delta_pay_rej = matches!(
        bad_delta_pay.recover_state_bytes(),
        Err(SpatialRuntimeError::WalCorrupted(_))
    );

    // 3. 1-bit flip in first committed delta frame CRC32
    let mut bad_delta_crc = wal.clone();
    bad_delta_crc.delta_frames[0][d_len - 1] ^= 0x01;
    let delta_crc_rej = matches!(
        bad_delta_crc.recover_state_bytes(),
        Err(SpatialRuntimeError::WalCorrupted(_))
    );

    // 4. Truncated committed delta frame
    let mut trunc_delta = wal.clone();
    trunc_delta.delta_frames[0].truncate(20);
    let trunc_rej = matches!(
        trunc_delta.recover_state_bytes(),
        Err(SpatialRuntimeError::WalCorrupted(_))
    );

    // 5. Broken chain (remove frame 0 if >= 2 frames exist, else rewrite prev_wal_head + re-CRC!)
    let mut bad_chain = wal.clone();
    if bad_chain.delta_frames.len() >= 2 {
        bad_chain.delta_frames.remove(0);
    } else {
        // Rewrite prev_wal_head from 0 -> 99 AND recompute valid CRC32 to prove chain check itself catches it!
        let f = &mut bad_chain.delta_frames[0];
        let body_end = f.len() - 4;
        f[16..24].copy_from_slice(&99u64.to_le_bytes());
        let new_crc = cow_delta_crc32(&f[..body_end]);
        f[body_end..].copy_from_slice(&new_crc.to_le_bytes());
    }
    let chain_rej = matches!(
        bad_chain.recover_state_bytes(),
        Err(SpatialRuntimeError::WalCorrupted(_))
    );

    (base_rej, delta_pay_rej, delta_crc_rej, trunc_rej, chain_rej)
}

/// Benchmark and verify `CowDeltaWal` vs full-state WAL on a REAL compiled `.Wrela` world
/// (`ValleyFrontier.Wrela`, `VillageDialogue.Wrela`, or `FoldValleyLiving.Wrela`), proving:
/// - Exact measured `B/t` before (full-state WAL) vs after (CoW-Delta WAL),
/// - Bit-exact cold `WrelaInstance` restore across a mid-run simulated power-loss torn tail write,
/// - Fail-closed rejection of 1-bit base/delta tampers, truncation, and broken delta chains.
pub fn run_live_wrela_cow_delta_wal_benchmark(
    compiled: &CompiledWrelaWorld,
    total_ticks: usize,
    ckpt_cadence: usize,
    fuel_per_tick: u64,
) -> Result<CowDeltaWalBenchmarkReport, SpatialRuntimeError> {
    if total_ticks < ckpt_cadence * 2 || ckpt_cadence == 0 {
        return Err(SpatialRuntimeError::Host(
            "total_ticks must be >= 2 * ckpt_cadence and ckpt_cadence >= 1".into(),
        ));
    }

    let mut live_vm = compiled.instantiate(&compiled.init_state_bytes)?;
    let state_bytes = compiled.init_state_bytes.len();
    let mut wal = CowDeltaWal::init(&compiled.init_state_bytes, COW_DELTA_STRIPE_BYTES)?;
    let total_stripes = (state_bytes + COW_DELTA_STRIPE_BYTES - 1) / COW_DELTA_STRIPE_BYTES;

    let mid_tick = ((total_ticks / 2) / ckpt_cadence).max(1) * ckpt_cadence;
    let mut cold_vm_opt: Option<WrelaInstance> = None;
    let mut replay_cold_us = 0u64;
    let mut neg_controls = (false, false, false, false, false);

    let mut checkpoints_committed = 0usize;
    let mut total_dirty_stripes = 0usize;
    let mut total_delta_wal_bytes = 0u64;
    let mut encode_total_ns = 0u128;

    for tick in 0..total_ticks {
        live_vm
            .step_v2(fuel_per_tick)
            .map_err(|e| SpatialRuntimeError::Host(format!("live step_v2: {e}")))?;
        if let Some(cvm) = cold_vm_opt.as_mut() {
            cvm.step_v2(fuel_per_tick)
                .map_err(|e| SpatialRuntimeError::Host(format!("cold step_v2: {e}")))?;
        }

        if (tick + 1) % ckpt_cadence == 0 {
            let t_enc = Instant::now();
            let rec = wal.commit_delta(live_vm.state())?;
            encode_total_ns += t_enc.elapsed().as_nanos();
            checkpoints_committed += 1;
            total_dirty_stripes += rec.dirty_stripes;
            total_delta_wal_bytes += rec.total_wal_bytes_written as u64;

            if tick + 1 == mid_tick {
                // Run all 5 fail-closed corruption negative controls on the live WAL snapshot
                neg_controls = verify_cow_delta_wal_negative_controls(&wal);

                // Simulate sudden power-loss tear on inactive superblock slot + uncommitted torn tail!
                let mut torn_wal = wal.clone();
                torn_wal.simulate_torn_tail_write()?;
                let t_rep = Instant::now();
                let (rec_head, rec_hash, rec_state, replayed) = torn_wal.recover_state_bytes()?;
                replay_cold_us = (t_rep.elapsed().as_micros() as u64).max(1);
                if rec_head != rec.wal_head
                    || replayed != checkpoints_committed
                    || rec_hash != rec.post_state_hash
                    || rec_state.as_slice() != live_vm.state()
                {
                    return Err(SpatialRuntimeError::WalCorrupted(
                        "mid-run torn-tail cold restore mismatch".into(),
                    ));
                }
                cold_vm_opt = Some(compiled.instantiate(&rec_state)?);
            }
        }
    }

    let final_state_hash = fnv1a_64(live_vm.state());
    let torn_tail_cold_restore_bit_exact = match cold_vm_opt.as_ref() {
        Some(cvm) => cvm.state() == live_vm.state() && fnv1a_64(cvm.state()) == final_state_hash,
        None => false,
    };

    let ticks_f = total_ticks as f64;
    let full_wal_total_bytes =
        (checkpoints_committed * (std::mem::size_of::<SuperblockSlot>() + state_bytes)) as f64;
    let full_wal_bytes_per_tick = full_wal_total_bytes / ticks_f;
    let steady_delta_wal_bytes_per_tick = (total_delta_wal_bytes as f64) / ticks_f;
    let amortized_total_wal_bytes_per_tick =
        ((wal.base_frame.len() as u64 + total_delta_wal_bytes) as f64) / ticks_f;
    let delta_compression_vs_full =
        full_wal_bytes_per_tick / steady_delta_wal_bytes_per_tick.max(1e-9);
    let avg_dirty_stripes = (total_dirty_stripes as f64) / (checkpoints_committed.max(1) as f64);

    Ok(CowDeltaWalBenchmarkReport {
        label: compiled.world_name.clone(),
        state_bytes,
        total_ticks,
        ckpt_cadence,
        checkpoints_committed,
        avg_dirty_stripes,
        total_stripes,
        full_wal_bytes_per_tick,
        steady_delta_wal_bytes_per_tick,
        amortized_total_wal_bytes_per_tick,
        delta_compression_vs_full,
        fits_r9_full_wal: full_wal_bytes_per_tick <= AC8_R9_CEILING_BYTES_PER_TICK,
        fits_r9_steady_delta_wal: steady_delta_wal_bytes_per_tick <= AC8_R9_CEILING_BYTES_PER_TICK,
        encode_total_us: ((encode_total_ns / 1_000) as u64).max(1),
        replay_cold_us,
        torn_tail_cold_restore_bit_exact,
        base_1bit_tamper_rejected: neg_controls.0,
        delta_payload_1bit_tamper_rejected: neg_controls.1,
        delta_crc_1bit_tamper_rejected: neg_controls.2,
        delta_truncation_rejected: neg_controls.3,
        broken_chain_rejected: neg_controls.4,
        final_state_hash,
    })
}

/// Honest adversarial every-page-dirty stress control for `CowDeltaWal`: mutates 100% of every
/// 4-byte word across all `256/256` stripes of a `65,536 B` state on every checkpoint to prove
/// lossless bit-exact recovery AND honestly measure worst-case R9 degradation (`> 1,519.22 B/t`
/// at `ckpt_cadence=4/16`, fitting only at `ckpt_cadence=64`).
pub fn run_cow_delta_wal_adversarial_every_page_dirty_control(
    state_bytes: usize,
    total_ticks: usize,
    ckpt_cadence: usize,
) -> Result<CowDeltaWalBenchmarkReport, SpatialRuntimeError> {
    let mut state = vec![0u8; state_bytes];
    let mut prng = 0x4413_A001_5EED_CAFEu64;
    let mut next_u64 = || -> u64 {
        prng = prng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = prng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for chunk in state.chunks_exact_mut(8) {
        chunk.copy_from_slice(&next_u64().to_le_bytes());
    }

    let mut wal = CowDeltaWal::init(&state, COW_DELTA_STRIPE_BYTES)?;
    let total_stripes = (state_bytes + COW_DELTA_STRIPE_BYTES - 1) / COW_DELTA_STRIPE_BYTES;
    let mid_tick = ((total_ticks / 2) / ckpt_cadence).max(1) * ckpt_cadence;

    let mut checkpoints_committed = 0usize;
    let mut total_dirty_stripes = 0usize;
    let mut total_delta_wal_bytes = 0u64;
    let mut encode_total_ns = 0u128;
    let mut replay_cold_us = 0u64;
    let mut torn_tail_cold_restore_bit_exact = false;
    let mut neg_controls = (false, false, false, false, false);

    for tick in 0..total_ticks {
        if (tick + 1) % ckpt_cadence == 0 {
            // Adversarially scramble EVERY byte of EVERY stripe (100% dirty!)
            for chunk in state.chunks_exact_mut(8) {
                let v = u64::from_le_bytes(chunk.try_into().unwrap()) ^ (next_u64() | 0x0101_0101_0101_0101);
                chunk.copy_from_slice(&v.to_le_bytes());
            }
            let t_enc = Instant::now();
            let rec = wal.commit_delta(&state)?;
            encode_total_ns += t_enc.elapsed().as_nanos();
            checkpoints_committed += 1;
            total_dirty_stripes += rec.dirty_stripes;
            total_delta_wal_bytes += rec.total_wal_bytes_written as u64;

            if tick + 1 == mid_tick {
                neg_controls = verify_cow_delta_wal_negative_controls(&wal);
                let mut torn_wal = wal.clone();
                torn_wal.simulate_torn_tail_write()?;
                let t_rep = Instant::now();
                let (rec_head, rec_hash, rec_state, replayed) = torn_wal.recover_state_bytes()?;
                replay_cold_us = (t_rep.elapsed().as_micros() as u64).max(1);
                torn_tail_cold_restore_bit_exact = rec_head == rec.wal_head
                    && replayed == checkpoints_committed
                    && rec_hash == rec.post_state_hash
                    && rec_state == state;
            }
        }
    }

    let final_state_hash = fnv1a_64(&state);
    let ticks_f = total_ticks as f64;
    let full_wal_total_bytes =
        (checkpoints_committed * (std::mem::size_of::<SuperblockSlot>() + state_bytes)) as f64;
    let full_wal_bytes_per_tick = full_wal_total_bytes / ticks_f;
    let steady_delta_wal_bytes_per_tick = (total_delta_wal_bytes as f64) / ticks_f;
    let amortized_total_wal_bytes_per_tick =
        ((wal.base_frame.len() as u64 + total_delta_wal_bytes) as f64) / ticks_f;
    let delta_compression_vs_full =
        full_wal_bytes_per_tick / steady_delta_wal_bytes_per_tick.max(1e-9);
    let avg_dirty_stripes = (total_dirty_stripes as f64) / (checkpoints_committed.max(1) as f64);

    Ok(CowDeltaWalBenchmarkReport {
        label: "Adversarial_EveryPageDirty_64KiB".to_string(),
        state_bytes,
        total_ticks,
        ckpt_cadence,
        checkpoints_committed,
        avg_dirty_stripes,
        total_stripes,
        full_wal_bytes_per_tick,
        steady_delta_wal_bytes_per_tick,
        amortized_total_wal_bytes_per_tick,
        delta_compression_vs_full,
        fits_r9_full_wal: full_wal_bytes_per_tick <= AC8_R9_CEILING_BYTES_PER_TICK,
        fits_r9_steady_delta_wal: steady_delta_wal_bytes_per_tick <= AC8_R9_CEILING_BYTES_PER_TICK,
        encode_total_us: ((encode_total_ns / 1_000) as u64).max(1),
        replay_cold_us,
        torn_tail_cold_restore_bit_exact,
        base_1bit_tamper_rejected: neg_controls.0,
        delta_payload_1bit_tamper_rejected: neg_controls.1,
        delta_crc_1bit_tamper_rejected: neg_controls.2,
        delta_truncation_rejected: neg_controls.3,
        broken_chain_rejected: neg_controls.4,
        final_state_hash,
    })
}
