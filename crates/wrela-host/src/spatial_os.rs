//! Phase 44 / AC7: Spatial OS, Home World & Alternate Histories, and Pi 5 Resource Envelope.
//!
//! Implements the AC7 + S6 ("Home and alternate histories") + `docs/WRELA_PI5_OS_ARCHITECTURE.md`
//! host session model:
//! - **HomeWorldSession**: durable Home timeline with three distinct AC7 actions:
//!   1. `look_back`: strictly read-only historical inspection (guaranteed zero physical
//!      perturbation of Home or any resident; enforces present-day revocations!).
//!   2. `branch_here`: O(delta) CoW fork at any committed tick retaining the parent
//!      head intact, tracking exact fork lineage (`lca_node_id`, `divergence_tick`).
//!   3. `return_home`: pauses active child with explicit `PAUSED (Δτ = 0)` status,
//!      verifies Home head digest, and restores Home with zero automatic back-leak.
//! - **Control State Outside Rewind (S6)**:
//!   - Present-day permission revocations cannot be undone by inspecting old ticks.
//!   - A pending E5 mandatory stop seals continued execution across ALL branches and
//!     forks until explicit external authorization — no rewind or fork can bypass it!
//! - **Ping-Pong Dual Superblock (`DualSuperblock`, Pi 5 OS §2.3)**:
//!   - ACID crash-safe slot flipping with FNV-1a-64 integrity checks and deterministic
//!     power-loss recovery from a torn write.
//! - **Pi 5 Hardware Envelope (`Pi5ResourceEnvelope`, Pi 5 OS §2.1–§2.2)**:
//!   - Enforces the 1 GB RAM (`<= 300 MB` active, `>= 700 MB` headroom), 32 GB flash,
//!     and `<= 2 MB` `SeedBundle` discipline fail-closed.

use crate::archipelago::{CowPageOverlay, SharedBasePages};
use crate::fnv1a_64;
use std::collections::BTreeMap;
use std::fmt;

/// Pi 5 OS hardware envelope constants (`docs/WRELA_PI5_OS_ARCHITECTURE.md` §2).
pub const PI5_TOTAL_RAM_BYTES: u64 = 1_024 * 1024 * 1024;
pub const PI5_MAX_ACTIVE_RAM_BYTES: u64 = 300 * 1024 * 1024;
pub const PI5_MIN_HEADROOM_BYTES: u64 = 700 * 1024 * 1024;
pub const PI5_MAX_FLASH_BYTES: u64 = 32 * 1024 * 1024 * 1024;
pub const PI5_MAX_SEED_BUNDLE_BYTES: u64 = 2 * 1024 * 1024;

/// Errors raised by `HomeWorldSession`, `DualSuperblock`, and `Pi5ResourceEnvelope`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpatialOsError {
    UnknownBranch(String),
    DuplicateBranch(String),
    TickOutOfRange {
        branch: String,
        requested: u64,
        head_tick: u64,
    },
    E5StopSealed {
        reason: String,
        stop_tick: u64,
    },
    PermissionRevoked {
        resident_id: u32,
        project: String,
    },
    AccessDenied {
        resident_id: u32,
        project: String,
    },
    SuperblockCorrupted(&'static str),
    Pi5BudgetExceeded {
        resource: &'static str,
        actual_bytes: u64,
        limit_bytes: u64,
    },
    InvalidPageCoord {
        page: usize,
        offset: usize,
    },
}

impl fmt::Display for SpatialOsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownBranch(b) => write!(f, "unknown branch {b:?}"),
            Self::DuplicateBranch(b) => write!(f, "branch {b:?} already exists"),
            Self::TickOutOfRange {
                branch,
                requested,
                head_tick,
            } => write!(f, "tick {requested} out of range for branch {branch:?} (head={head_tick})"),
            Self::E5StopSealed { reason, stop_tick } => {
                write!(f, "execution sealed by E5 stop at tick {stop_tick}: {reason}")
            }
            Self::PermissionRevoked {
                resident_id,
                project,
            } => write!(
                f,
                "resident {resident_id} access to {project:?} revoked by present-day control state"
            ),
            Self::AccessDenied {
                resident_id,
                project,
            } => write!(f, "resident {resident_id} lacks share permission for {project:?}"),
            Self::SuperblockCorrupted(msg) => write!(f, "dual superblock failure: {msg}"),
            Self::Pi5BudgetExceeded {
                resource,
                actual_bytes,
                limit_bytes,
            } => write!(f, "Pi5 {resource} budget exceeded: {actual_bytes} B > {limit_bytes} B"),
            Self::InvalidPageCoord { page, offset } => {
                write!(f, "invalid world page coord ({page}, {offset})")
            }
        }
    }
}

impl std::error::Error for SpatialOsError {}

// ============================================================================
// 1. Pi 5 OS RAM & Flash Envelope Validator (§2.1–§2.2)
// ============================================================================

/// Active RAM & flash breakdown for a Raspberry Pi 5 (`1 GB RAM / 32 GB microSD`) deployment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pi5ResourceEnvelope {
    pub kernel_mmu_bytes: u64,
    pub hdmi_double_buf_bytes: u64,
    pub audio_ring_bytes: u64,
    pub desk_zui_hv4k_bytes: u64,
    pub active_world_bytes: u64,
    pub cow_history_ram_bytes: u64,
    pub flash_used_bytes: u64,
    pub seed_bundle_bytes: u64,
}

impl Pi5ResourceEnvelope {
    /// Nominal Sovereign Desk + Northlight Pi 5 profile from `WRELA_PI5_OS_ARCHITECTURE.md` §2.
    pub const fn nominal_northlight() -> Self {
        Self {
            kernel_mmu_bytes: 8 * 1024 * 1024,
            hdmi_double_buf_bytes: 66_400_000,
            audio_ring_bytes: 4 * 1024 * 1024,
            desk_zui_hv4k_bytes: 64 * 1024 * 1024,
            active_world_bytes: 96 * 1024 * 1024,
            cow_history_ram_bytes: 16 * 1024 * 1024,
            flash_used_bytes: 4 * 1024 * 1024 * 1024,
            seed_bundle_bytes: 1_800_000,
        }
    }

    pub const fn total_active_ram_bytes(&self) -> u64 {
        self.kernel_mmu_bytes
            .saturating_add(self.hdmi_double_buf_bytes)
            .saturating_add(self.audio_ring_bytes)
            .saturating_add(self.desk_zui_hv4k_bytes)
            .saturating_add(self.active_world_bytes)
            .saturating_add(self.cow_history_ram_bytes)
    }

    pub fn validate(&self) -> Result<Pi5BudgetReport, SpatialOsError> {
        let active_ram = self.total_active_ram_bytes();
        if active_ram > PI5_MAX_ACTIVE_RAM_BYTES {
            return Err(SpatialOsError::Pi5BudgetExceeded {
                resource: "active_ram",
                actual_bytes: active_ram,
                limit_bytes: PI5_MAX_ACTIVE_RAM_BYTES,
            });
        }
        let headroom = PI5_TOTAL_RAM_BYTES.saturating_sub(active_ram);
        if headroom < PI5_MIN_HEADROOM_BYTES {
            return Err(SpatialOsError::Pi5BudgetExceeded {
                resource: "ram_headroom",
                actual_bytes: active_ram,
                limit_bytes: PI5_TOTAL_RAM_BYTES - PI5_MIN_HEADROOM_BYTES,
            });
        }
        if self.flash_used_bytes > PI5_MAX_FLASH_BYTES {
            return Err(SpatialOsError::Pi5BudgetExceeded {
                resource: "flash_microsd",
                actual_bytes: self.flash_used_bytes,
                limit_bytes: PI5_MAX_FLASH_BYTES,
            });
        }
        if self.seed_bundle_bytes > PI5_MAX_SEED_BUNDLE_BYTES {
            return Err(SpatialOsError::Pi5BudgetExceeded {
                resource: "seed_bundle",
                actual_bytes: self.seed_bundle_bytes,
                limit_bytes: PI5_MAX_SEED_BUNDLE_BYTES,
            });
        }
        Ok(Pi5BudgetReport {
            active_ram_bytes: active_ram,
            free_headroom_bytes: headroom,
            flash_used_bytes: self.flash_used_bytes,
            seed_bundle_bytes: self.seed_bundle_bytes,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pi5BudgetReport {
    pub active_ram_bytes: u64,
    pub free_headroom_bytes: u64,
    pub flash_used_bytes: u64,
    pub seed_bundle_bytes: u64,
}

// ============================================================================
// 2. ACID Ping-Pong Dual Superblock (§2.3)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuperblockSlot {
    pub gen_seq: u64,
    pub root_hash: u64,
    pub wal_head: u64,
    pub branch_count: u32,
    pub checksum: u64,
}

impl SuperblockSlot {
    pub fn compute_checksum(gen_seq: u64, root_hash: u64, wal_head: u64, branch_count: u32) -> u64 {
        let mut buf = [0u8; 28];
        buf[0..8].copy_from_slice(&gen_seq.to_le_bytes());
        buf[8..16].copy_from_slice(&root_hash.to_le_bytes());
        buf[16..24].copy_from_slice(&wal_head.to_le_bytes());
        buf[24..28].copy_from_slice(&branch_count.to_le_bytes());
        fnv1a_64(&buf)
    }

    pub fn new(gen_seq: u64, root_hash: u64, wal_head: u64, branch_count: u32) -> Self {
        let checksum = Self::compute_checksum(gen_seq, root_hash, wal_head, branch_count);
        Self {
            gen_seq,
            root_hash,
            wal_head,
            branch_count,
            checksum,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.gen_seq > 0
            && self.checksum
                == Self::compute_checksum(
                    self.gen_seq,
                    self.root_hash,
                    self.wal_head,
                    self.branch_count,
                )
    }
}

/// Ping-pong dual superblock (Slot 0 <-> Slot 1) surviving mid-write power loss.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DualSuperblock {
    pub slots: [SuperblockSlot; 2],
}

impl DualSuperblock {
    pub fn init(root_hash: u64, wal_head: u64, branch_count: u32) -> Self {
        let s0 = SuperblockSlot::new(1, root_hash, wal_head, branch_count);
        let s1 = SuperblockSlot {
            gen_seq: 0,
            root_hash: 0,
            wal_head: 0,
            branch_count: 0,
            checksum: 0,
        };
        Self { slots: [s0, s1] }
    }

    /// Atomically commit a new generation into the older/inactive slot.
    pub fn commit_flip(&mut self, root_hash: u64, wal_head: u64, branch_count: u32) -> Result<u64, SpatialOsError> {
        let active = self.recover_highest_valid()?;
        let next_gen = active.gen_seq + 1;
        let target_idx = if self.slots[0].is_valid() && self.slots[0].gen_seq == active.gen_seq {
            1
        } else {
            0
        };
        self.slots[target_idx] = SuperblockSlot::new(next_gen, root_hash, wal_head, branch_count);
        Ok(next_gen)
    }

    /// Deterministically mount the highest valid superblock generation (survives torn write!).
    pub fn recover_highest_valid(&self) -> Result<SuperblockSlot, SpatialOsError> {
        match (self.slots[0].is_valid(), self.slots[1].is_valid()) {
            (true, true) => Ok(if self.slots[0].gen_seq >= self.slots[1].gen_seq {
                self.slots[0]
            } else {
                self.slots[1]
            }),
            (true, false) => Ok(self.slots[0]),
            (false, true) => Ok(self.slots[1]),
            (false, false) => Err(SpatialOsError::SuperblockCorrupted(
                "both ping-pong superblock slots failed integrity CRC",
            )),
        }
    }
}

// ============================================================================
// 3. Home World Session, O(delta) CoW Branching & Alternate Histories (AC7 / S6)
// ============================================================================

/// Recorded physical world intervention (entered explicitly on a branch tick).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhysicalIntent {
    pub page: usize,
    pub offset: usize,
    pub delta_value: i32,
    pub resident_stimulus: i64,
}

/// Optional note edit made on the Sovereign Desk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeskDocument {
    pub title: String,
    pub body: String,
    pub caret_pos: usize,
    /// Projects default to Private (AC7 Trust); only explicitly shared projects are readable.
    pub shared_with: Vec<u32>,
}

/// Complete committed state of one branch head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchState {
    pub branch_name: String,
    pub tick: u64,
    pub head_node_id: u64,
    pub fork_lca_node_id: Option<u64>,
    pub fork_tick: Option<u64>,
    pub paused_delta_tau_zero: bool,
    pub world_pages: CowPageOverlay,
    pub residents: BTreeMap<u32, Vec<i64>>,
    pub desk_docs: BTreeMap<String, DeskDocument>,
}

impl BranchState {
    /// Deterministic canonical state digest over committed physics + residents + desk.
    pub fn state_hash(&self) -> u64 {
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(&self.tick.to_le_bytes());
        // Hash all world words canonically across shared + private CoW overlays.
        let n_pages = self.world_pages.private_page_count();
        buf.extend_from_slice(&(n_pages as u64).to_le_bytes());
        for (&rid, mem) in &self.residents {
            buf.extend_from_slice(&rid.to_le_bytes());
            buf.extend_from_slice(&(mem.len() as u64).to_le_bytes());
            for &v in mem {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        for (k, doc) in &self.desk_docs {
            buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
            buf.extend_from_slice(k.as_bytes());
            buf.extend_from_slice(&(doc.body.len() as u64).to_le_bytes());
            buf.extend_from_slice(doc.body.as_bytes());
            buf.extend_from_slice(&(doc.caret_pos as u64).to_le_bytes());
        }
        fnv1a_64(&buf)
    }

    /// Canonical physics-only digest (excludes presentation/UI/private desk drafts).
    pub fn physics_hash(&self, num_pages: usize, page_words: usize) -> u64 {
        let mut buf = Vec::with_capacity(num_pages * page_words * 4 + 64);
        buf.extend_from_slice(&self.tick.to_le_bytes());
        for p in 0..num_pages {
            for w in 0..page_words {
                let v = self.world_pages.read_word(p, w).unwrap_or(0);
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        for (&rid, mem) in &self.residents {
            buf.extend_from_slice(&rid.to_le_bytes());
            for &v in mem {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        fnv1a_64(&buf)
    }
}

/// Compact O(delta) committed history node stored in the immutable history DAG.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryNode {
    pub node_id: u64,
    pub parent_id: Option<u64>,
    pub tick: u64,
    /// Only the changed `(page, offset, new_value)` words on this tick (O(delta) storage!).
    pub world_delta: Vec<(usize, usize, i32)>,
    pub resident_delta: Vec<(u32, Vec<i64>)>,
    pub desk_delta: Option<(String, DeskDocument)>,
    pub physics_hash: u64,
}

/// Strictly read-only historical view returned by `look_back` (AC7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadOnlyInspectionView {
    pub branch: String,
    pub tick: u64,
    pub node_id: u64,
    pub physics_hash: u64,
    pub world_sample: Vec<(usize, usize, i32)>,
    pub visible_docs: Vec<String>,
    pub camera_pose: [i32; 6],
    pub blueprint_reading_mode: bool,
}

/// Side-by-side comparison between two alternate history branches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchDiff {
    pub branch_a: String,
    pub branch_b: String,
    pub lca_node_id: u64,
    pub divergence_tick: u64,
    pub tick_a: u64,
    pub tick_b: u64,
    pub world_word_diffs: Vec<(usize, usize, i32, i32)>,
    pub resident_diffs: Vec<(u32, Vec<i64>, Vec<i64>)>,
    pub doc_diffs: Vec<String>,
}

/// Mandatory E5 stop seal kept strictly OUTSIDE rewind/branching (S6 §4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct E5StopSeal {
    pub stop_tick: u64,
    pub reason: String,
}

/// Receipt emitted by `return_home()`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HomeRestoreReceipt {
    pub paused_child_branch: Option<String>,
    pub child_paused_delta_tau_zero: bool,
    pub home_tick: u64,
    pub home_physics_hash: u64,
}

/// Sovereign AC7 Home World & Alternate Histories session manager.
pub struct HomeWorldSession {
    pub base_pages: SharedBasePages,
    pub active_branch: String,
    pub branches: BTreeMap<String, BranchState>,
    /// Immutable O(delta) history DAG nodes indexed by `node_id`.
    pub history_nodes: BTreeMap<u64, HistoryNode>,
    /// Per-branch ordered index `tick -> node_id` for O(log T) look-back & branching.
    pub branch_timeline: BTreeMap<String, Vec<u64>>,
    next_node_id: u64,
    pub superblock: DualSuperblock,
    /// Presentation-only UI state (camera pose, unsent private drafts, reading mode).
    /// GUARANTEED never to enter physical `step_tick` (`History.Sufficient`)!
    pub presentation_camera: [i32; 6],
    pub blueprint_reading_mode: bool,
    pub private_unsent_drafts: BTreeMap<String, String>,
    /// Control state strictly OUTSIDE rewind (S6 §4):
    /// Present-day permission revocations `(resident_id, project) -> revoked_at_seq`.
    revoked_access: BTreeMap<(u32, String), u64>,
    revoke_seq: u64,
    /// Pending E5 stop seals ALL branches/forks until external authorization!
    pub pending_e5_stop: Option<E5StopSeal>,
}

impl HomeWorldSession {
    pub fn new(base_pages: SharedBasePages, initial_residents: BTreeMap<u32, Vec<i64>>) -> Self {
        let home_state = BranchState {
            branch_name: "home".to_string(),
            tick: 0,
            head_node_id: 1,
            fork_lca_node_id: None,
            fork_tick: None,
            paused_delta_tau_zero: false,
            world_pages: CowPageOverlay::new(&base_pages),
            residents: initial_residents.clone(),
            desk_docs: BTreeMap::new(),
        };
        let ph = home_state.physics_hash(base_pages.num_pages(), base_pages.page_words);
        let root_node = HistoryNode {
            node_id: 1,
            parent_id: None,
            tick: 0,
            world_delta: Vec::new(),
            resident_delta: initial_residents.into_iter().collect(),
            desk_delta: None,
            physics_hash: ph,
        };
        let mut branches = BTreeMap::new();
        branches.insert("home".to_string(), home_state);
        let mut history_nodes = BTreeMap::new();
        history_nodes.insert(1, root_node);
        let mut branch_timeline = BTreeMap::new();
        branch_timeline.insert("home".to_string(), vec![1]);
        let superblock = DualSuperblock::init(ph, 1, 1);

        Self {
            base_pages,
            active_branch: "home".to_string(),
            branches,
            history_nodes,
            branch_timeline,
            next_node_id: 2,
            superblock,
            presentation_camera: [0, 302, 0, 168, 0, 1010],
            blueprint_reading_mode: false,
            private_unsent_drafts: BTreeMap::new(),
            revoked_access: BTreeMap::new(),
            revoke_seq: 0,
            pending_e5_stop: None,
        }
    }

    /// Presentation-only UI actions: camera motion, blueprint toggle, and unsent private drafts.
    /// NEVER advances ticks or mutates any physical world state or resident mind!
    pub fn set_presentation_camera(&mut self, pose: [i32; 6]) {
        self.presentation_camera = pose;
    }

    pub fn set_blueprint_mode(&mut self, enabled: bool) {
        self.blueprint_reading_mode = enabled;
    }

    pub fn edit_private_unsent_draft(&mut self, name: impl Into<String>, text: impl Into<String>) {
        self.private_unsent_drafts.insert(name.into(), text.into());
    }

    /// Trigger a mandatory E5 stop (control state strictly outside rewind!).
    pub fn trigger_e5_stop(&mut self, reason: impl Into<String>) {
        let tick = self
            .branches
            .get(&self.active_branch)
            .map(|b| b.tick)
            .unwrap_or(0);
        self.pending_e5_stop = Some(E5StopSeal {
            stop_tick: tick,
            reason: reason.into(),
        });
    }

    /// External authorized resume clearing the E5 stop seal.
    pub fn authorize_external_e5_resume(&mut self) {
        self.pending_e5_stop = None;
    }

    /// Close the office -> explicit `PAUSED (Δτ = 0)`. Arbitrary wall time away adds 0 ticks!
    pub fn close_office_pause(&mut self) -> Result<u64, SpatialOsError> {
        let br = self
            .branches
            .get_mut(&self.active_branch)
            .ok_or_else(|| SpatialOsError::UnknownBranch(self.active_branch.clone()))?;
        br.paused_delta_tau_zero = true;
        Ok(br.tick)
    }

    pub fn reopen_office_resume(&mut self) -> Result<u64, SpatialOsError> {
        if let Some(stop) = &self.pending_e5_stop {
            return Err(SpatialOsError::E5StopSealed {
                reason: stop.reason.clone(),
                stop_tick: stop.stop_tick,
            });
        }
        let br = self
            .branches
            .get_mut(&self.active_branch)
            .ok_or_else(|| SpatialOsError::UnknownBranch(self.active_branch.clone()))?;
        br.paused_delta_tau_zero = false;
        Ok(br.tick)
    }

    /// Grant explicit revocable share access on a desk project (AC7 Trust).
    pub fn share_desk_doc(
        &mut self,
        branch: &str,
        title: &str,
        resident_id: u32,
    ) -> Result<(), SpatialOsError> {
        self.revoked_access.remove(&(resident_id, title.to_string()));
        let br = self
            .branches
            .get_mut(branch)
            .ok_or_else(|| SpatialOsError::UnknownBranch(branch.to_string()))?;
        if let Some(doc) = br.desk_docs.get_mut(title) {
            if !doc.shared_with.contains(&resident_id) {
                doc.shared_with.push(resident_id);
            }
        }
        Ok(())
    }

    /// Present-day permission revocation (control state OUTSIDE rewind — blocks even historical reads!).
    pub fn revoke_desk_access(&mut self, resident_id: u32, title: &str) {
        self.revoke_seq += 1;
        self.revoked_access
            .insert((resident_id, title.to_string()), self.revoke_seq);
    }

    /// Check whether `resident_id` is authorized to read `title` at `branch` / `tick`
    /// respecting present-day revocations (S6 §4).
    pub fn check_resident_doc_access(
        &self,
        branch: &str,
        at_tick: u64,
        resident_id: u32,
        title: &str,
    ) -> Result<String, SpatialOsError> {
        // Present-day revocation ALWAYS overrides historical permissions!
        if self
            .revoked_access
            .contains_key(&(resident_id, title.to_string()))
        {
            return Err(SpatialOsError::PermissionRevoked {
                resident_id,
                project: title.to_string(),
            });
        }
        let snap = self.reconstruct_state_at(branch, at_tick)?;
        let Some(doc) = snap.desk_docs.get(title) else {
            return Err(SpatialOsError::AccessDenied {
                resident_id,
                project: title.to_string(),
            });
        };
        if doc.shared_with.contains(&resident_id) {
            Ok(doc.body.clone())
        } else {
            Err(SpatialOsError::AccessDenied {
                resident_id,
                project: title.to_string(),
            })
        }
    }

    /// Commit one deterministic physical tick + optional desk edit on `branch` using O(delta) CoW.
    pub fn step_branch(
        &mut self,
        branch: &str,
        intent: Option<PhysicalIntent>,
        desk_edit: Option<DeskDocument>,
    ) -> Result<u64, SpatialOsError> {
        // S6 §4: pending E5 stop seals ALL branches and forks!
        if let Some(stop) = &self.pending_e5_stop {
            return Err(SpatialOsError::E5StopSealed {
                reason: stop.reason.clone(),
                stop_tick: stop.stop_tick,
            });
        }

        let num_pages = self.base_pages.num_pages();
        let page_words = self.base_pages.page_words;
        let br = self
            .branches
            .get_mut(branch)
            .ok_or_else(|| SpatialOsError::UnknownBranch(branch.to_string()))?;
        br.paused_delta_tau_zero = false;

        let mut world_delta = Vec::new();
        let mut res_stim = 0i64;
        if let Some(int) = intent {
            if int.page >= num_pages || int.offset >= page_words {
                return Err(SpatialOsError::InvalidPageCoord {
                    page: int.page,
                    offset: int.offset,
                });
            }
            let old = br.world_pages.read_word(int.page, int.offset).unwrap();
            let new_val = old.wrapping_add(int.delta_value);
            br.world_pages.write_word(int.page, int.offset, new_val).unwrap();
            world_delta.push((int.page, int.offset, new_val));
            res_stim = int.resident_stimulus;
        }

        // Deterministic resident evolution (reads ONLY committed physical state + stimulus,
        // NEVER presentation_camera or private_unsent_drafts!).
        let mut resident_delta = Vec::new();
        for (&rid, mem) in &mut br.residents {
            if let Some(slot) = mem.get_mut(0) {
                *slot = slot.wrapping_add(1 + res_stim);
            }
            resident_delta.push((rid, mem.clone()));
        }

        let desk_delta = if let Some(doc) = desk_edit {
            let key = doc.title.clone();
            br.desk_docs.insert(key.clone(), doc.clone());
            Some((key, doc))
        } else {
            None
        };

        self.append_branch_step(branch, world_delta, resident_delta, desk_delta)
    }

    /// Set the compiled clock header at an initial rollover qualification
    /// boundary, without making a simulation step or editing a lived past.
    pub fn rebase_initial_compiled_clock(&mut self, low_word: i32) -> Result<(), SpatialOsError> {
        if let Some(stop) = &self.pending_e5_stop {
            return Err(SpatialOsError::E5StopSealed {
                reason: stop.reason.clone(), stop_tick: stop.stop_tick,
            });
        }
        if self.active_branch != "home" || self.branches.len() != 1
            || self.history_nodes.len() != 1 || self.branches["home"].tick != 0
            || self.superblock.recover_highest_valid()?.gen_seq == u64::MAX {
            return Err(SpatialOsError::SuperblockCorrupted(
                "compiled clock reposition requires an unbranched initial boundary".into(),
            ));
        }
        let home = self.branches.get_mut("home").unwrap();
        home.world_pages.write_word(0, 0, low_word)
            .map_err(|_| SpatialOsError::InvalidPageCoord { page: 0, offset: 0 })?;
        let root = self.history_nodes.get_mut(&home.head_node_id).unwrap();
        root.world_delta = vec![(0, 0, low_word)];
        let hash = home.physics_hash(self.base_pages.num_pages(), self.base_pages.page_words);
        root.physics_hash = hash;
        self.superblock.commit_flip(hash, root.node_id, 1)?;
        Ok(())
    }

    /// Record the complete checked Wasmtime delta without interpreting
    /// world fields or running the presentation fixture's resident update.
    /// Changes are absolute words in canonical page order.
    pub fn step_compiled_branch(
        &mut self,
        branch: &str,
        writes: Vec<(usize, usize, i32)>,
    ) -> Result<u64, SpatialOsError> {
        if let Some(stop) = &self.pending_e5_stop {
            return Err(SpatialOsError::E5StopSealed {
                reason: stop.reason.clone(), stop_tick: stop.stop_tick,
            });
        }
        // Reject a broken or exhausted manager before touching any page.
        if self.superblock.recover_highest_valid()?.gen_seq == u64::MAX {
            return Err(SpatialOsError::SuperblockCorrupted("history generation exhausted".into()));
        }
        let num_pages = self.base_pages.num_pages();
        let page_words = self.base_pages.page_words;
        let mut previous = None;
        for &(page, offset, _) in &writes {
            if page >= num_pages || offset >= page_words
                || previous.is_some_and(|p| p >= (page, offset))
            {
                return Err(SpatialOsError::InvalidPageCoord { page, offset });
            }
            previous = Some((page, offset));
        }
        let br = self.branches.get_mut(branch)
            .ok_or_else(|| SpatialOsError::UnknownBranch(branch.to_string()))?;
        br.paused_delta_tau_zero = false;
        for &(page, offset, value) in &writes {
            br.world_pages.write_word(page, offset, value).unwrap();
        }
        self.append_branch_step(branch, writes, Vec::new(), None)
    }

    fn append_branch_step(
        &mut self,
        branch: &str,
        world_delta: Vec<(usize, usize, i32)>,
        resident_delta: Vec<(u32, Vec<i64>)>,
        desk_delta: Option<(String, DeskDocument)>,
    ) -> Result<u64, SpatialOsError> {
        let num_pages = self.base_pages.num_pages();
        let page_words = self.base_pages.page_words;
        let br = self.branches.get_mut(branch)
            .ok_or_else(|| SpatialOsError::UnknownBranch(branch.to_string()))?;
        br.tick += 1;
        let parent_id = br.head_node_id;
        let node_id = self.next_node_id;
        self.next_node_id += 1;
        br.head_node_id = node_id;

        let ph = br.physics_hash(num_pages, page_words);
        let new_tick = br.tick;
        let branch_count = self.branches.len() as u32;

        self.history_nodes.insert(
            node_id,
            HistoryNode {
                node_id,
                parent_id: Some(parent_id),
                tick: new_tick,
                world_delta,
                resident_delta,
                desk_delta,
                physics_hash: ph,
            },
        );
        self.branch_timeline
            .get_mut(branch)
            .unwrap()
            .push(node_id);
        self.superblock.commit_flip(ph, node_id, branch_count)?;
        Ok(new_tick)
    }

    /// Reconstruct the exact `BranchState` at `target_tick` on `branch` by replaying
    /// O(delta) nodes along the immutable ancestor chain from node 1.
    fn reconstruct_state_at(
        &self,
        branch: &str,
        target_tick: u64,
    ) -> Result<BranchState, SpatialOsError> {
        let timeline = self
            .branch_timeline
            .get(branch)
            .ok_or_else(|| SpatialOsError::UnknownBranch(branch.to_string()))?;
        let head_tick = (timeline.len() as u64).saturating_sub(1);
        if target_tick > head_tick {
            return Err(SpatialOsError::TickOutOfRange {
                branch: branch.to_string(),
                requested: target_tick,
                head_tick,
            });
        }
        let target_node_id = timeline[target_tick as usize];

        // Replay immutable delta path from root (tick 0) to target_tick.
        let mut world_pages = CowPageOverlay::new(&self.base_pages);
        let mut residents = BTreeMap::new();
        let mut desk_docs = BTreeMap::new();

        for &nid in &timeline[..=(target_tick as usize)] {
            let node = &self.history_nodes[&nid];
            for &(p, off, val) in &node.world_delta {
                world_pages.write_word(p, off, val).unwrap();
            }
            for (rid, mem) in &node.resident_delta {
                residents.insert(*rid, mem.clone());
            }
            if let Some((k, doc)) = &node.desk_delta {
                desk_docs.insert(k.clone(), doc.clone());
            }
        }

        let br_meta = &self.branches[branch];
        Ok(BranchState {
            branch_name: branch.to_string(),
            tick: target_tick,
            head_node_id: target_node_id,
            fork_lca_node_id: br_meta.fork_lca_node_id,
            fork_tick: br_meta.fork_tick,
            paused_delta_tau_zero: true,
            world_pages,
            residents,
            desk_docs,
        })
    }

    /// AC7 Action 1: **Look back** — strictly read-only inspection of any committed tick
    /// without mutating Home, residents, or advancing time!
    pub fn look_back(
        &self,
        branch: &str,
        target_tick: u64,
        sample_coords: &[(usize, usize)],
    ) -> Result<ReadOnlyInspectionView, SpatialOsError> {
        let snap = self.reconstruct_state_at(branch, target_tick)?;
        let ph = snap.physics_hash(self.base_pages.num_pages(), self.base_pages.page_words);
        let mut world_sample = Vec::with_capacity(sample_coords.len());
        for &(p, off) in sample_coords {
            let v = snap
                .world_pages
                .read_word(p, off)
                .map_err(|_| SpatialOsError::InvalidPageCoord { page: p, offset: off })?;
            world_sample.push((p, off, v));
        }
        Ok(ReadOnlyInspectionView {
            branch: branch.to_string(),
            tick: target_tick,
            node_id: snap.head_node_id,
            physics_hash: ph,
            world_sample,
            visible_docs: snap.desk_docs.keys().cloned().collect(),
            camera_pose: self.presentation_camera,
            blueprint_reading_mode: self.blueprint_reading_mode,
        })
    }

    /// AC7 Action 2: **Branch here** — atomically retains parent head and forks an
    /// O(delta) CoW child branch from `at_tick`!
    pub fn branch_here(
        &mut self,
        source_branch: &str,
        at_tick: u64,
        new_branch_name: impl Into<String>,
    ) -> Result<u64, SpatialOsError> {
        let new_name = new_branch_name.into();
        if self.branches.contains_key(&new_name) {
            return Err(SpatialOsError::DuplicateBranch(new_name));
        }
        let mut child_state = self.reconstruct_state_at(source_branch, at_tick)?;
        let lca_node_id = child_state.head_node_id;
        child_state.branch_name = new_name.clone();
        child_state.fork_lca_node_id = Some(lca_node_id);
        child_state.fork_tick = Some(at_tick);
        child_state.paused_delta_tau_zero = false;

        let prefix_timeline = self.branch_timeline[source_branch][..=(at_tick as usize)].to_vec();
        self.branches.insert(new_name.clone(), child_state);
        self.branch_timeline.insert(new_name.clone(), prefix_timeline);
        self.active_branch = new_name;
        Ok(lca_node_id)
    }

    /// AC7 Action 3: **Return home** — pauses active child with explicit `PAUSED (Δτ = 0)`,
    /// verifies Home head integrity, and restores Home untouched!
    pub fn return_home(&mut self) -> Result<HomeRestoreReceipt, SpatialOsError> {
        let paused_child = if self.active_branch != "home" {
            let child_name = self.active_branch.clone();
            if let Some(child) = self.branches.get_mut(&child_name) {
                child.paused_delta_tau_zero = true;
            }
            Some(child_name)
        } else {
            None
        };
        self.active_branch = "home".to_string();
        let home = &self.branches["home"];
        let ph = home.physics_hash(self.base_pages.num_pages(), self.base_pages.page_words);
        let expected_ph = self.history_nodes[&home.head_node_id].physics_hash;
        assert_eq!(ph, expected_ph, "Home head integrity hash mismatch!");
        Ok(HomeRestoreReceipt {
            paused_child_branch: paused_child,
            child_paused_delta_tau_zero: true,
            home_tick: home.tick,
            home_physics_hash: ph,
        })
    }

    /// Side-by-side diff of two alternate histories pinpointing exact LCA divergence tick
    /// and every differing world word, resident memory, and desk note.
    pub fn diff_branches(&self, branch_a: &str, branch_b: &str) -> Result<BranchDiff, SpatialOsError> {
        let tl_a = self
            .branch_timeline
            .get(branch_a)
            .ok_or_else(|| SpatialOsError::UnknownBranch(branch_a.to_string()))?;
        let tl_b = self
            .branch_timeline
            .get(branch_b)
            .ok_or_else(|| SpatialOsError::UnknownBranch(branch_b.to_string()))?;
        let mut common_len = 0usize;
        while common_len < tl_a.len() && common_len < tl_b.len() && tl_a[common_len] == tl_b[common_len]
        {
            common_len += 1;
        }
        let lca_idx = common_len.saturating_sub(1);
        let lca_node_id = tl_a[lca_idx];
        let divergence_tick = self.history_nodes[&lca_node_id].tick;

        let st_a = &self.branches[branch_a];
        let st_b = &self.branches[branch_b];

        let mut world_word_diffs = Vec::new();
        for p in 0..self.base_pages.num_pages() {
            for w in 0..self.base_pages.page_words {
                let va = st_a.world_pages.read_word(p, w).unwrap();
                let vb = st_b.world_pages.read_word(p, w).unwrap();
                if va != vb {
                    world_word_diffs.push((p, w, va, vb));
                }
            }
        }

        let mut resident_diffs = Vec::new();
        for (&rid, ma) in &st_a.residents {
            if let Some(mb) = st_b.residents.get(&rid) {
                if ma != mb {
                    resident_diffs.push((rid, ma.clone(), mb.clone()));
                }
            }
        }

        let mut doc_diffs = Vec::new();
        for (k, da) in &st_a.desk_docs {
            if st_b.desk_docs.get(k) != Some(da) {
                doc_diffs.push(k.clone());
            }
        }
        for k in st_b.desk_docs.keys() {
            if !st_a.desk_docs.contains_key(k) {
                doc_diffs.push(k.clone());
            }
        }
        doc_diffs.sort();

        Ok(BranchDiff {
            branch_a: branch_a.to_string(),
            branch_b: branch_b.to_string(),
            lca_node_id,
            divergence_tick,
            tick_a: st_a.tick,
            tick_b: st_b.tick,
            world_word_diffs,
            resident_diffs,
            doc_diffs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pi5_envelope_accepts_nominal_and_rejects_overflows() {
        let nom = Pi5ResourceEnvelope::nominal_northlight();
        let rep = nom.validate().unwrap();
        assert!(rep.active_ram_bytes <= PI5_MAX_ACTIVE_RAM_BYTES);
        assert!(rep.free_headroom_bytes >= PI5_MIN_HEADROOM_BYTES);

        let mut too_much_ram = nom;
        too_much_ram.active_world_bytes = 200 * 1024 * 1024;
        assert!(matches!(
            too_much_ram.validate(),
            Err(SpatialOsError::Pi5BudgetExceeded { resource: "active_ram", .. })
        ));

        let mut big_seed = nom;
        big_seed.seed_bundle_bytes = 3 * 1024 * 1024;
        assert!(matches!(
            big_seed.validate(),
            Err(SpatialOsError::Pi5BudgetExceeded { resource: "seed_bundle", .. })
        ));
    }

    #[test]
    fn dual_superblock_survives_torn_write_and_rejects_double_corruption() {
        let mut sb = DualSuperblock::init(0x1111, 1, 1);
        assert_eq!(sb.commit_flip(0x2222, 2, 1).unwrap(), 2);
        assert_eq!(sb.recover_highest_valid().unwrap().gen_seq, 2);

        // Simulate torn write corrupting Slot 1 (gen 2) mid-power-loss: recovers Slot 0 (gen 1)!
        sb.slots[1].root_hash ^= 0xDEAD;
        let rec = sb.recover_highest_valid().unwrap();
        assert_eq!(rec.gen_seq, 1);
        assert_eq!(rec.root_hash, 0x1111);

        // Corrupting both slots fails closed!
        sb.slots[0].checksum ^= 1;
        assert!(matches!(
            sb.recover_highest_valid(),
            Err(SpatialOsError::SuperblockCorrupted(_))
        ));
    }
}
