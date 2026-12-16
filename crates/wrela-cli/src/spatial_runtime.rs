//! Phase 44 Production Graduation Bridge (`wrela-cli::spatial_runtime`):
//! Graduates `wrela_host::spatial_os` (`HomeWorldSession`, `DualSuperblock`,
//! `Pi5ResourceEnvelope`), `wrela_host::time_schedule` (`Tick64`, `RolloverQueue`),
//! and `wrela_host::hashlife_dag` (`HashlifeDagCache`) directly onto **real compiled
//! `.Wrela` worlds** (`FrontierWorld.Wrela`, `phase40_watershed.Wrela`, or any checked
//! `.Wrela` cartridge) executing through the verified `ParIR -> Wasmtime` runtime.
//!
//! Zero standalone Rust mini-worlds: every tick executes the real compiled Wasmtime
//! cartridge (`WrelaInstance::step_v2`), every `DualSuperblock` root hash commits real
//! `.Wrela` linear-memory bytes, every cold restore spawns a fresh `WrelaInstance`,
//! and every `HashlifeDag` deduplication measurement runs on real committed `.Wrela`
//! state pages (explicitly distinguishing exact structural hits from cross-page halo
//! invalidations).

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Instant;
use wrela_host::archipelago::SharedBasePages;
use wrela_host::hashlife_dag::{HashlifeDagCache, HashlifeTileKey, HashlifeTileResult};
use wrela_host::spatial_os::{
    DualSuperblock, HomeRestoreReceipt, HomeWorldSession, PhysicalIntent, Pi5ResourceEnvelope,
    SpatialOsError, SuperblockSlot,
};
use wrela_host::time_schedule::{QueuedWork, RolloverQueue, ScheduleError, Tick64};
use wrela_host::{fnv1a_64, CartridgeManifest, MemoryLayout, WrelaHost, WrelaInstance};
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
}

/// Durable checkpoint entry keyed by `DualSuperblock.wal_head`.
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

/// Slice raw `.Wrela` state bytes into `SharedBasePages` (`SPATIAL_PAGE_WORDS` i32 words/page).
fn state_bytes_to_shared_pages(state_bytes: &[u8]) -> SharedBasePages {
    let words = bytes_to_i32_words(state_bytes);
    let page_words = SPATIAL_PAGE_WORDS;
    let num_pages = words.len().div_ceil(page_words).max(1);
    SharedBasePages::new(num_pages, page_words, |p, w| {
        words.get(p * page_words + w).copied().unwrap_or(0)
    })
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
    /// `.Wrela` committed tick (`root_hash == fnv1a_64(active_vm.state())`, `wal_head`).
    pub durable_superblock: DualSuperblock,
    pub tick64: Tick64,
    pub rollover_queue: RolloverQueue<u64>,
    pub wal: BTreeMap<u64, LiveCheckpointRecord>,
    next_wal_head: u64,
    pub fuel_per_tick: u64,
    /// Per-branch live `.Wrela` VM snapshots `(tick64, state_bytes, output_bytes)`.
    branch_vms: BTreeMap<String, (Tick64, Vec<u8>, Vec<u8>)>,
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

        let state_bytes = active_vm.state().to_vec();
        let output_bytes = active_vm.output().to_vec();
        let state_hash = fnv1a_64(&state_bytes);
        let output_hash = fnv1a_64(&output_bytes);
        let durable_superblock = DualSuperblock::init(state_hash, 1, 1);

        let mut wal = BTreeMap::new();
        wal.insert(
            1,
            LiveCheckpointRecord {
                wal_head: 1,
                superblock_gen: 1,
                tick64,
                branch_name: "home".to_string(),
                state_bytes: state_bytes.clone(),
                output_bytes: output_bytes.clone(),
                state_hash,
                output_hash,
            },
        );
        let mut branch_vms = BTreeMap::new();
        branch_vms.insert("home".to_string(), (tick64, state_bytes, output_bytes));

        let env = compiled.pi5_envelope(1024 * 1024);
        env.validate()?;

        Ok(Self {
            compiled,
            active_vm,
            session,
            durable_superblock,
            tick64,
            rollover_queue: RolloverQueue::new(),
            wal,
            next_wal_head: 2,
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

    /// Position the live `.Wrela` clock word (`state[0..4]`) and host `Tick64` at an exact
    /// 64-bit coordinate (e.g., `Tick64::new(0, u32::MAX - 1)` to test live `2^32 - 2 -> 2^32 + 2`
    /// rollover) and commit a clean ping-pong `DualSuperblock` checkpoint.
    pub fn set_rollover_clock_position(
        &mut self,
        tick64: Tick64,
    ) -> Result<u64, SpatialRuntimeError> {
        self.active_vm.state_mut()[..4].copy_from_slice(&tick64.lo.to_le_bytes());
        self.tick64 = tick64;
        self.commit_durable_checkpoint()
    }

    /// Schedule delayed work in the 64-bit `RolloverQueue` at `self.tick64 + delay_ticks`.
    pub fn schedule_delayed_work(
        &mut self,
        delay_ticks: u64,
        payload: u64,
    ) -> Result<Tick64, SpatialRuntimeError> {
        Ok(self
            .rollover_queue
            .schedule_after(self.tick64, delay_ticks, payload)?)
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

            let prev_state_words = bytes_to_i32_words(self.active_vm.state());
            self.active_vm
                .step_v2(self.fuel_per_tick)
                .map_err(SpatialRuntimeError::Host)?;

            // Advance 64-bit split-word clock and verify exact low-word parity with Wasm linear memory.
            self.tick64 = self.tick64.next()?;
            let wasm_lo = u32::from_le_bytes(self.active_vm.state()[..4].try_into().unwrap());
            if wasm_lo != self.tick64.lo {
                return Err(SpatialRuntimeError::ClockDesync {
                    host_lo: self.tick64.lo,
                    wasm_lo,
                });
            }

            // Record first changed state word into HomeWorldSession's CoW history DAG so
            // `HomeWorldSession` tracks real physical deltas (not synthetic constants).
            let new_state_words = bytes_to_i32_words(self.active_vm.state());
            let mut intent = None;
            for (idx, (&old_w, &new_w)) in prev_state_words
                .iter()
                .zip(new_state_words.iter())
                .enumerate()
            {
                if old_w != new_w {
                    intent = Some(PhysicalIntent {
                        page: idx / SPATIAL_PAGE_WORDS,
                        offset: idx % SPATIAL_PAGE_WORDS,
                        delta_value: new_w.wrapping_sub(old_w),
                        resident_stimulus: 0,
                    });
                    break;
                }
            }
            let active_br = self.session.active_branch.clone();
            self.session.step_branch(&active_br, intent, None)?;

            // Commit ping-pong ACID DualSuperblock pointing at real `.Wrela` state_hash + WAL!
            self.commit_durable_checkpoint()?;

            // Drain any delayed work due at `self.tick64` (survives 2^32 - 1 -> 2^32 rollover!).
            fired_work.extend(self.rollover_queue.drain_due(self.tick64));
        }
        Ok(fired_work)
    }

    fn commit_durable_checkpoint(&mut self) -> Result<u64, SpatialRuntimeError> {
        let state_bytes = self.active_vm.state().to_vec();
        let output_bytes = self.active_vm.output().to_vec();
        let state_hash = fnv1a_64(&state_bytes);
        let output_hash = fnv1a_64(&output_bytes);
        let wal_head = self.next_wal_head;
        self.next_wal_head += 1;

        let branch_count = self.session.branches.len() as u32;
        let gen_seq = self
            .durable_superblock
            .commit_flip(state_hash, wal_head, branch_count)?;
        let active_br = self.session.active_branch.clone();
        self.wal.insert(
            wal_head,
            LiveCheckpointRecord {
                wal_head,
                superblock_gen: gen_seq,
                tick64: self.tick64,
                branch_name: active_br.clone(),
                state_bytes: state_bytes.clone(),
                output_bytes: output_bytes.clone(),
                state_hash,
                output_hash,
            },
        );
        self.branch_vms
            .insert(active_br, (self.tick64, state_bytes, output_bytes));
        Ok(gen_seq)
    }

    /// Fork the live compiled `.Wrela` world into an isolated CoW child branch at the
    /// current committed tick while keeping Home intact.
    pub fn branch_live(&mut self, child_name: &str) -> Result<(), SpatialRuntimeError> {
        let parent_branch = self.session.active_branch.clone();
        let parent_tick = self
            .session
            .branches
            .get(&parent_branch)
            .map(|b| b.tick)
            .unwrap_or(0);
        self.session
            .branch_here(&parent_branch, parent_tick, child_name)?;
        self.session.active_branch = child_name.to_string();
        self.branch_vms.insert(
            child_name.to_string(),
            (
                self.tick64,
                self.active_vm.state().to_vec(),
                self.active_vm.output().to_vec(),
            ),
        );
        Ok(())
    }

    /// Return to Home: pauses the active child branch with `PAUSED (Δτ = 0)` and restores
    /// Home's exact bit-for-bit `.Wrela` `WrelaInstance` linear memory with zero back-leak.
    pub fn return_home_live(&mut self) -> Result<HomeRestoreReceipt, SpatialRuntimeError> {
        let active_br = self.session.active_branch.clone();
        self.branch_vms.insert(
            active_br,
            (
                self.tick64,
                self.active_vm.state().to_vec(),
                self.active_vm.output().to_vec(),
            ),
        );
        let receipt = self.session.return_home()?;
        if let Some((home_tick64, home_state, home_output)) = self.branch_vms.get("home").cloned() {
            self.active_vm.state_mut().copy_from_slice(&home_state);
            self.active_vm.output_mut().copy_from_slice(&home_output);
            self.tick64 = home_tick64;
        }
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
            last_committed_state_hash: committed.root_hash,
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
        let rec = wal
            .get(&slot.wal_head)
            .ok_or(SpatialRuntimeError::MissingWalRecord {
                wal_head: slot.wal_head,
            })?
            .clone();
        let actual_state_hash = fnv1a_64(&rec.state_bytes);
        if actual_state_hash != slot.root_hash || actual_state_hash != rec.state_hash {
            return Err(SpatialRuntimeError::CheckpointHashMismatch {
                wal_head: slot.wal_head,
                expected_root_hash: slot.root_hash,
                actual_state_hash,
            });
        }

        let mut active_vm = compiled.instantiate(&rec.state_bytes)?;
        active_vm.output_mut().copy_from_slice(&rec.output_bytes);
        let wasm_lo = u32::from_le_bytes(active_vm.state()[..4].try_into().unwrap());
        if wasm_lo != rec.tick64.lo {
            return Err(SpatialRuntimeError::ClockDesync {
                host_lo: rec.tick64.lo,
                wasm_lo,
            });
        }

        let base_pages = state_bytes_to_shared_pages(&rec.state_bytes);
        let session = HomeWorldSession::new(base_pages, BTreeMap::new());
        let durable_superblock = superblock.clone();
        let next_wal_head = wal.keys().copied().max().unwrap_or(0) + 1;

        let mut branch_vms = BTreeMap::new();
        branch_vms.insert(
            "home".to_string(),
            (rec.tick64, rec.state_bytes.clone(), rec.output_bytes.clone()),
        );

        let report = ColdRestoreReport {
            recovered_slot: slot,
            restored_tick64: rec.tick64,
            restored_state_hash: actual_state_hash,
            restored_output_hash: fnv1a_64(&rec.output_bytes),
            restored_branch: rec.branch_name.clone(),
        };

        Ok((
            Self {
                compiled,
                active_vm,
                session,
                durable_superblock,
                tick64: rec.tick64,
                rollover_queue: RolloverQueue::new(),
                wal: wal.clone(),
                next_wal_head,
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
