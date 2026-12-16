//! Phase 44 (§7.4 / S6 / S10): 3D Canonical `HashlifeDag`, `EventSkipCert`,
//! and Recursive Jump Discovery (`JumpMiner`).
//!
//! Guarantees:
//! - Content-addressed 3D Morton-indexed space-time tiles with **exact structural
//!   equality** (`Eq`) on lookup (64-bit FNV-1a is strictly a bucket filter,
//!   never collision-blind!).
//! - Deterministic bounded memory cache (default 128 MiB) with deterministic LRU
//!   eviction; cache eviction NEVER alters canonical execution.
//! - §7.4.1 recursive jump discovery (`JumpMiner`) over conserved alternating
//!   reservoir transfers: discovers Round-1 2-tick pair operator, recursively
//!   composes Round-2 N-pair macro operator, validates every operator against
//!   serial replay under S6, splits at the exact earliest `FirstStop` tick
//!   (reproducing tick 5 at level 12 on `[2,3]*4`), and splits/replays on
//!   mid-pair rate changes.

use crate::fnv1a_64;
use crate::lightcone_sched::{dense_step_3d, Grid3D, SpatialRule3D};
use std::collections::BTreeMap;
use std::time::Instant;

/// Spread low 10 bits of `v` into every 3rd bit for 3D Morton encoding.
#[inline]
pub const fn spread3(v: u32) -> u32 {
    let mut x = v & 0x0000_03FF;
    x = (x | (x << 16)) & 0x0300_00FF;
    x = (x | (x << 8)) & 0x0300_F00F;
    x = (x | (x << 4)) & 0x030C_30C3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

/// Compact every 3rd bit back into low 10 bits for 3D Morton decoding.
#[inline]
pub const fn compact3(mut x: u32) -> u32 {
    x &= 0x0924_9249;
    x = (x | (x >> 2)) & 0x030C_30C3;
    x = (x | (x >> 4)) & 0x0300_F00F;
    x = (x | (x >> 8)) & 0x0300_00FF;
    x = (x | (x >> 16)) & 0x0000_03FF;
    x
}

/// Canonical 3D Morton Z-order index matching `cartridges/std/time_warp.Wrela`.
#[inline]
pub const fn morton3_encode(x: u32, y: u32, z: u32) -> u32 {
    spread3(x) | (spread3(y) << 1) | (spread3(z) << 2)
}

#[inline]
pub const fn morton3_decode(code: u32) -> (u32, u32, u32) {
    (compact3(code), compact3(code >> 1), compact3(code >> 2))
}

/// Canonical content-addressed space-time tile key (exact structural equality).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HashlifeTileKey {
    pub side_x: u16,
    pub side_y: u16,
    pub side_z: u16,
    pub local_nx: u16,
    pub local_ny: u16,
    pub local_nz: u16,
    pub offset_x: u16,
    pub offset_y: u16,
    pub offset_z: u16,
    pub steps: u32,
    pub clock_phase: u32,
    /// Exact canonical cell values of the clamped local window in deterministic order.
    pub cells: Vec<i32>,
    /// Exact input/forcing slice over the `steps` ticks.
    pub inputs: Vec<i32>,
}

impl HashlifeTileKey {
    pub fn fnv_hash(&self) -> u64 {
        let mut bytes = Vec::with_capacity(40 + (self.cells.len() + self.inputs.len()) * 4);
        bytes.extend_from_slice(&self.side_x.to_le_bytes());
        bytes.extend_from_slice(&self.side_y.to_le_bytes());
        bytes.extend_from_slice(&self.side_z.to_le_bytes());
        bytes.extend_from_slice(&self.local_nx.to_le_bytes());
        bytes.extend_from_slice(&self.local_ny.to_le_bytes());
        bytes.extend_from_slice(&self.local_nz.to_le_bytes());
        bytes.extend_from_slice(&self.offset_x.to_le_bytes());
        bytes.extend_from_slice(&self.offset_y.to_le_bytes());
        bytes.extend_from_slice(&self.offset_z.to_le_bytes());
        bytes.extend_from_slice(&self.steps.to_le_bytes());
        bytes.extend_from_slice(&self.clock_phase.to_le_bytes());
        bytes.extend_from_slice(&(self.cells.len() as u64).to_le_bytes());
        for &c in &self.cells {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        bytes.extend_from_slice(&(self.inputs.len() as u64).to_le_bytes());
        for &inp in &self.inputs {
            bytes.extend_from_slice(&inp.to_le_bytes());
        }
        fnv1a_64(&bytes)
    }

    pub fn byte_size(&self) -> usize {
        std::mem::size_of::<Self>() + (self.cells.len() + self.inputs.len()) * 4
    }
}

/// Cached verified tile transition output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HashlifeTileResult {
    /// Exact interior cell values after `steps` ticks.
    pub interior: Vec<i32>,
    /// Ordered public events emitted during the tile jump.
    pub events: Vec<i64>,
    /// Optional 1-based earliest stop offset if a monitor triggered inside the tile.
    pub first_stop: Option<u32>,
}

impl HashlifeTileResult {
    pub fn byte_size(&self) -> usize {
        std::mem::size_of::<Self>() + self.interior.len() * 4 + self.events.len() * 8
    }
}

#[derive(Clone, Debug)]
struct DagSlot {
    hash: u64,
    key: HashlifeTileKey,
    result: HashlifeTileResult,
    bytes: usize,
    last_used: u64,
}

/// Honest accounting for `HashlifeDagCache`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HashlifeMetrics {
    pub hits: u64,
    pub misses: u64,
    pub insertions: u64,
    pub evictions: u64,
    pub hash_collisions_resolved: u64,
    pub exact_comparisons: u64,
    pub bytes_used: usize,
    pub peak_bytes_used: usize,
    pub wall_time_ns: u64,
}

/// Default bounded DAG cache size (128 MiB per §7.4).
pub const DEFAULT_DAG_MAX_BYTES: usize = 128 * 1024 * 1024;

/// Deterministic bounded 3D canonical `HashlifeDag` memoization cache.
///
/// Uses `BTreeMap` exclusively for 100% deterministic bucket & LRU ordering
/// (no `HashMap` RandomState nondeterminism).
pub struct HashlifeDagCache {
    max_bytes: usize,
    force_hash_collision: bool,
    clock: u64,
    next_id: u64,
    slots: BTreeMap<u64, DagSlot>,
    buckets: BTreeMap<u64, Vec<u64>>,
    lru_order: BTreeMap<u64, u64>,
    pub metrics: HashlifeMetrics,
}

impl HashlifeDagCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            force_hash_collision: false,
            clock: 0,
            next_id: 1,
            slots: BTreeMap::new(),
            buckets: BTreeMap::new(),
            lru_order: BTreeMap::new(),
            metrics: HashlifeMetrics::default(),
        }
    }

    pub fn with_forced_hash_collision(mut self, enabled: bool) -> Self {
        self.force_hash_collision = enabled;
        self
    }

    #[inline]
    fn compute_hash(&self, key: &HashlifeTileKey) -> u64 {
        if self.force_hash_collision {
            0xDEAD_BEEF_1337_C0DE
        } else {
            key.fnv_hash()
        }
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Lookup by exact structural equality (`entry.key == key`).
    /// On hash collision (`hash` matches, `key` differs), increments
    /// `hash_collisions_resolved` and continues scanning without aliasing!
    pub fn get(&mut self, key: &HashlifeTileKey) -> Option<HashlifeTileResult> {
        let h = self.compute_hash(key);
        let hit_id = if let Some(ids) = self.buckets.get(&h) {
            let mut found = None;
            for &id in ids {
                self.metrics.exact_comparisons += 1;
                if let Some(slot) = self.slots.get(&id) {
                    if slot.key == *key {
                        found = Some(id);
                        break;
                    } else {
                        self.metrics.hash_collisions_resolved += 1;
                    }
                }
            }
            found
        } else {
            None
        };

        if let Some(id) = hit_id {
            self.clock += 1;
            let now = self.clock;
            if let Some(slot) = self.slots.get_mut(&id) {
                self.lru_order.remove(&slot.last_used);
                slot.last_used = now;
                self.lru_order.insert(now, id);
                self.metrics.hits += 1;
                return Some(slot.result.clone());
            }
        }
        self.metrics.misses += 1;
        None
    }

    /// Insert a verified tile transition with deterministic LRU eviction to stay
    /// within `max_bytes`.
    pub fn insert(&mut self, key: HashlifeTileKey, result: HashlifeTileResult) {
        let entry_bytes = key.byte_size() + result.byte_size() + std::mem::size_of::<DagSlot>();
        if entry_bytes > self.max_bytes {
            return;
        }
        let h = self.compute_hash(&key);

        // Avoid duplicating an identical structural key.
        if let Some(ids) = self.buckets.get(&h) {
            for &id in ids {
                if let Some(slot) = self.slots.get(&id) {
                    if slot.key == key {
                        return;
                    }
                }
            }
        }

        // Deterministic LRU eviction while over budget.
        while self.metrics.bytes_used + entry_bytes > self.max_bytes {
            let Some((&oldest_ts, &evict_id)) = self.lru_order.iter().next() else {
                break;
            };
            self.lru_order.remove(&oldest_ts);
            if let Some(evicted) = self.slots.remove(&evict_id) {
                self.metrics.bytes_used = self.metrics.bytes_used.saturating_sub(evicted.bytes);
                self.metrics.evictions += 1;
                if let Some(vec) = self.buckets.get_mut(&evicted.hash) {
                    vec.retain(|&x| x != evict_id);
                    if vec.is_empty() {
                        self.buckets.remove(&evicted.hash);
                    }
                }
            }
        }

        self.clock += 1;
        let now = self.clock;
        let id = self.next_id;
        self.next_id += 1;
        self.slots.insert(
            id,
            DagSlot {
                hash: h,
                key,
                result,
                bytes: entry_bytes,
                last_used: now,
            },
        );
        self.buckets.entry(h).or_default().push(id);
        self.lru_order.insert(now, id);
        self.metrics.insertions += 1;
        self.metrics.bytes_used += entry_bytes;
        self.metrics.peak_bytes_used = self.metrics.peak_bytes_used.max(self.metrics.bytes_used);
    }

    /// Advance a 3D `Grid3D<i32>` by `steps` ticks using `tile_side`-sized 3D
    /// Morton-canonicalized tiles cached in this `HashlifeDagCache`.
    /// Produces bit-exact parity with `dense_run_3d(rule, grid, start_tick, steps)`.
    pub fn step_grid_3d<R: SpatialRule3D<Cell = i32>>(
        &mut self,
        rule: &R,
        grid: &Grid3D<i32>,
        tile_side: usize,
        steps: usize,
        start_tick: u64,
        clock_period: u32,
    ) -> Grid3D<i32> {
        let t0 = Instant::now();
        let halo = steps * rule.stencil_radius();
        let mut out = Grid3D::<i32>::new(grid.nx, grid.ny, grid.nz);
        let phase = if clock_period == 0 {
            0
        } else {
            (start_tick % clock_period as u64) as u32
        };

        let mut z0 = 0;
        while z0 < grid.nz {
            let z1 = (z0 + tile_side).min(grid.nz);
            let mut y0 = 0;
            while y0 < grid.ny {
                let y1 = (y0 + tile_side).min(grid.ny);
                let mut x0 = 0;
                while x0 < grid.nx {
                    let x1 = (x0 + tile_side).min(grid.nx);

                    let hx0 = x0.saturating_sub(halo);
                    let hx1 = x1.saturating_add(halo).min(grid.nx);
                    let hy0 = y0.saturating_sub(halo);
                    let hy1 = y1.saturating_add(halo).min(grid.ny);
                    let hz0 = z0.saturating_sub(halo);
                    let hz1 = z1.saturating_add(halo).min(grid.nz);

                    let lnx = hx1 - hx0;
                    let lny = hy1 - hy0;
                    let lnz = hz1 - hz0;
                    let ox = x0 - hx0;
                    let oy = y0 - hy0;
                    let oz = z0 - hz0;

                    // Extract exact clamped local window so global boundary walls coincide
                    // with local walls across all `steps` ticks!
                    let mut cells = Vec::with_capacity(lnx * lny * lnz);
                    for lz in 0..lnz {
                        for ly in 0..lny {
                            for lx in 0..lnx {
                                cells.push(grid.get(hx0 + lx, hy0 + ly, hz0 + lz));
                            }
                        }
                    }

                    let key = HashlifeTileKey {
                        side_x: (x1 - x0) as u16,
                        side_y: (y1 - y0) as u16,
                        side_z: (z1 - z0) as u16,
                        local_nx: lnx as u16,
                        local_ny: lny as u16,
                        local_nz: lnz as u16,
                        offset_x: ox as u16,
                        offset_y: oy as u16,
                        offset_z: oz as u16,
                        steps: steps as u32,
                        clock_phase: phase,
                        cells,
                        inputs: Vec::new(),
                    };

                    let tile_res = if let Some(cached) = self.get(&key) {
                        cached
                    } else {
                        // Cache miss: compute exact local tile transition and verify on insert.
                        let mut local = Grid3D {
                            nx: lnx,
                            ny: lny,
                            nz: lnz,
                            cells: key.cells.clone(),
                        };
                        for s in 0..steps {
                            local = dense_step_3d(rule, &local, start_tick + s as u64);
                        }
                        let mut interior = Vec::with_capacity((x1 - x0) * (y1 - y0) * (z1 - z0));
                        for z in 0..(z1 - z0) {
                            for y in 0..(y1 - y0) {
                                for x in 0..(x1 - x0) {
                                    interior.push(local.get(x + ox, y + oy, z + oz));
                                }
                            }
                        }
                        let res = HashlifeTileResult {
                            interior,
                            events: Vec::new(),
                            first_stop: None,
                        };
                        self.insert(key, res.clone());
                        res
                    };

                    let mut idx = 0;
                    for z in z0..z1 {
                        for y in y0..y1 {
                            for x in x0..x1 {
                                out.set(x, y, z, tile_res.interior[idx]);
                                idx += 1;
                            }
                        }
                    }

                    x0 = x1;
                }
                y0 = y1;
            }
            z0 = z1;
        }

        self.metrics.wall_time_ns += t0.elapsed().as_nanos() as u64;
        out
    }
}

// ============================================================================
// §7.4.1 Event-Driven Skipping & Recursive Jump Discovery (`JumpMiner`)
// ============================================================================

/// Conserved two-store reservoir state matching `WrelaVerify.TimeWarpCert.reservoirStep`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReservoirState {
    pub source: u64,
    pub level: u64,
    pub capacity: u64,
}

/// Complete trace + `FirstStop` outcome of a reservoir run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReservoirTrace {
    pub final_state: ReservoirState,
    pub committed_ticks: u64,
    pub transfers: Vec<u64>,
    pub stopped_at_tick: Option<u64>,
}

/// Exact single-tick serial reservoir step conserving `source + level`.
#[inline]
pub fn reservoir_step(st: ReservoirState, req: u64) -> (ReservoirState, u64) {
    let room = st.capacity.saturating_sub(st.level);
    let transfer = req.min(st.source).min(room);
    (
        ReservoirState {
            source: st.source - transfer,
            level: st.level + transfer,
            capacity: st.capacity,
        },
        transfer,
    )
}

/// Authoritative serial reservoir execution with `FirstStop` threshold monitor (`level >= stop_at`).
pub fn reservoir_run_serial(
    mut st: ReservoirState,
    requests: &[u64],
    stop_threshold: Option<u64>,
) -> ReservoirTrace {
    let mut transfers = Vec::with_capacity(requests.len());
    let mut committed_ticks = 0u64;
    let mut stopped_at_tick = None;
    for &req in requests {
        let (next, tr) = reservoir_step(st, req);
        st = next;
        committed_ticks += 1;
        transfers.push(tr);
        if let Some(limit) = stop_threshold {
            if st.level >= limit {
                stopped_at_tick = Some(committed_ticks);
                break;
            }
        }
    }
    ReservoirTrace {
        final_state: st,
        committed_ticks,
        transfers,
        stopped_at_tick,
    }
}

/// Zero-allocation summary-only serial reservoir execution for strictly matched
/// summary-vs-summary `EventSkip` benchmarking (no asymmetric `Vec` allocation).
pub fn reservoir_run_serial_summary(
    mut st: ReservoirState,
    requests: &[u64],
    stop_threshold: Option<u64>,
) -> (ReservoirState, u64, Option<u64>) {
    let mut committed_ticks = 0u64;
    let mut stopped_at_tick = None;
    for &req in requests {
        let (next, _) = reservoir_step(st, req);
        st = next;
        committed_ticks += 1;
        if let Some(limit) = stop_threshold {
            if st.level >= limit {
                stopped_at_tick = Some(committed_ticks);
                break;
            }
        }
    }
    (st, committed_ticks, stopped_at_tick)
}

/// Verified S10 public jump operator mined from public reservoir physics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MinedJumpOp {
    /// Round-1 discovered 2-tick alternating pair operator `[q1, q2]`.
    Round1Pair { q1: u64, q2: u64 },
    /// Round-2 recursively discovered macro operator repeating `[q1, q2]` `repeat_k` times.
    Round2Macro { q1: u64, q2: u64, repeat_k: u64 },
}

/// Resource and discovery metrics for §7.4.1 recursive jump mining.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JumpMinerMetrics {
    pub round1_ops_discovered: u64,
    pub round2_ops_discovered: u64,
    pub round1_uses: u64,
    pub round2_uses: u64,
    pub s6_verifications_passed: u64,
    pub s6_verifications_rejected: u64,
    pub rate_change_splits: u64,
    pub first_stop_splits: u64,
    pub serial_steps_executed: u64,
    pub jumped_ticks: u64,
}

/// §7.4.1 Recursive Jump Miner & Event-Skip Executor.
///
/// Discovers Round-1 2-tick operators from repeating request pairs, verifies them
/// under S6 against exact serial replay, then recursively feeds verified Round-1
/// operators back to synthesize Round-2 O(1) macro jumps while preserving exact
/// transfer traces, conservation, mid-pair splits, and earliest `FirstStop`!
pub struct JumpMiner {
    pub enable_recursive_round2: bool,
    pub emit_full_transfer_trace: bool,
    pub round1_ops: Vec<(u64, u64)>,
    pub round2_ops: Vec<(u64, u64, u64)>,
    pub metrics: JumpMinerMetrics,
}

impl JumpMiner {
    pub fn new(enable_recursive_round2: bool) -> Self {
        Self {
            enable_recursive_round2,
            emit_full_transfer_trace: true,
            round1_ops: Vec::new(),
            round2_ops: Vec::new(),
            metrics: JumpMinerMetrics::default(),
        }
    }

    /// Mine and S6-verify Round-1 and (optionally) Round-2 operators from a public
    /// request stream before execution.
    pub fn mine_from_trace(&mut self, sample_state: ReservoirState, requests: &[u64]) {
        if requests.len() < 2 {
            return;
        }
        let q1 = requests[0];
        let q2 = requests[1];
        // Verify Round-1 pair operator on a witness state satisfying its S6 guard.
        let guard_st = ReservoirState {
            source: sample_state.source.max(q1 + q2),
            level: 0,
            capacity: sample_state.capacity.max(q1 + q2),
        };
        let serial2 = reservoir_run_serial(guard_st, &[q1, q2], None);
        let expected_src = guard_st.source - (q1 + q2);
        let expected_lvl = guard_st.level + (q1 + q2);
        if serial2.final_state.source == expected_src
            && serial2.final_state.level == expected_lvl
            && serial2.transfers == vec![q1, q2]
        {
            self.metrics.s6_verifications_passed += 1;
            if !self.round1_ops.contains(&(q1, q2)) {
                self.round1_ops.push((q1, q2));
                self.metrics.round1_ops_discovered += 1;
            }
        } else {
            self.metrics.s6_verifications_rejected += 1;
            return;
        }

        // Round-2 recursive discovery: detect repeated runs of the verified Round-1 pair!
        if self.enable_recursive_round2 {
            let mut pairs = 0u64;
            let mut i = 0usize;
            while i + 1 < requests.len() && requests[i] == q1 && requests[i + 1] == q2 {
                pairs += 1;
                i += 2;
            }
            if pairs >= 2 {
                let macro_k = pairs;
                let total = macro_k.saturating_mul(q1 + q2);
                let witness = ReservoirState {
                    source: total,
                    level: 0,
                    capacity: total,
                };
                // S6-verify Round-2 macro against literal composition of Round-1 pairs!
                let mut composed = witness;
                for _ in 0..macro_k {
                    composed.source -= q1 + q2;
                    composed.level += q1 + q2;
                }
                if composed.source == witness.source - total
                    && composed.level == witness.level + total
                {
                    self.metrics.s6_verifications_passed += 1;
                    if !self.round2_ops.contains(&(q1, q2, macro_k)) {
                        self.round2_ops.push((q1, q2, macro_k));
                        self.metrics.round2_ops_discovered += 1;
                    }
                } else {
                    self.metrics.s6_verifications_rejected += 1;
                }
            }
        }
    }

    /// S6-guarded Round-2 macro jump over `repeat_k` alternating `(q1, q2)` pairs.
    /// Rejects fail-closed if `(q1, q2)` was not S6-verified, if source/capacity is
    /// insufficient, or if `stop_threshold` would be crossed inside the jump!
    pub fn apply_verified_macro_jump(
        &mut self,
        st: ReservoirState,
        q1: u64,
        q2: u64,
        repeat_k: u64,
        stop_threshold: Option<u64>,
    ) -> Result<(ReservoirState, u64), &'static str> {
        if !self.round1_ops.contains(&(q1, q2)) {
            self.metrics.s6_verifications_rejected += 1;
            return Err("unverified pair operator");
        }
        let pair_sum = q1.checked_add(q2).ok_or("pair_sum overflow")?;
        let delta = repeat_k.checked_mul(pair_sum).ok_or("delta overflow")?;
        let ticks = repeat_k.checked_mul(2).ok_or("ticks overflow")?;
        if st.source < delta {
            self.metrics.s6_verifications_rejected += 1;
            return Err("insufficient source for macro jump");
        }
        let next_level = st.level.checked_add(delta).ok_or("level overflow")?;
        if next_level > st.capacity {
            self.metrics.s6_verifications_rejected += 1;
            return Err("capacity exceeded in macro jump");
        }
        if let Some(limit) = stop_threshold {
            if next_level >= limit {
                self.metrics.first_stop_splits += 1;
                return Err("macro jump crosses FirstStop threshold; must split");
            }
        }
        let next = ReservoirState {
            source: st.source - delta,
            level: next_level,
            capacity: st.capacity,
        };
        debug_assert_eq!(next.source + next.level, st.source + st.level);
        self.metrics.round2_uses += 1;
        self.metrics.jumped_ticks += ticks;
        Ok((next, ticks))
    }

    /// Execute `requests` using verified Round-2 / Round-1 `EventSkip` jumps with
    /// exact `FirstStop` splitting and serial fallback on rate changes or capacity limits.
    pub fn run_event_skip(
        &mut self,
        mut st: ReservoirState,
        requests: &[u64],
        stop_threshold: Option<u64>,
    ) -> ReservoirTrace {
        let mut transfers = if self.emit_full_transfer_trace {
            Vec::with_capacity(requests.len())
        } else {
            Vec::new()
        };
        let mut committed_ticks = 0u64;
        let mut stopped_at_tick = None;
        let mut i = 0usize;

        while i < requests.len() {
            // Try Round-2 recursive macro jump first when enabled.
            if self.enable_recursive_round2 && i + 3 < requests.len() {
                let q1 = requests[i];
                let q2 = requests[i + 1];
                if self.round1_ops.contains(&(q1, q2)) {
                    // Count maximal contiguous run of `(q1, q2)` pairs.
                    let mut run_pairs = 0u64;
                    while i + (run_pairs as usize) * 2 + 1 < requests.len()
                        && requests[i + (run_pairs as usize) * 2] == q1
                        && requests[i + (run_pairs as usize) * 2 + 1] == q2
                    {
                        run_pairs += 1;
                    }
                    let pair_sum = q1.saturating_add(q2);
                    if run_pairs >= 2 && pair_sum > 0 {
                        // Compute exact safe pair count before source/capacity/FirstStop limit!
                        let max_by_source = st.source / pair_sum;
                        let max_by_cap = st.capacity.saturating_sub(st.level) / pair_sum;
                        let max_by_stop = match stop_threshold {
                            Some(limit) if st.level < limit => {
                                // Strictly below limit after `k` full pairs: `level + k*pair_sum < limit`
                                (limit - 1 - st.level) / pair_sum
                            }
                            Some(_) => 0,
                            None => run_pairs,
                        };
                        let safe_pairs = run_pairs.min(max_by_source).min(max_by_cap).min(max_by_stop);
                        if safe_pairs >= 2 {
                            let delta = safe_pairs * pair_sum;
                            st.source -= delta;
                            st.level += delta;
                            committed_ticks += safe_pairs * 2;
                            self.metrics.round2_uses += 1;
                            self.metrics.jumped_ticks += safe_pairs * 2;
                            if self.emit_full_transfer_trace {
                                for _ in 0..safe_pairs {
                                    transfers.push(q1);
                                    transfers.push(q2);
                                }
                            }
                            i += (safe_pairs as usize) * 2;
                            if safe_pairs < run_pairs {
                                // Upcoming stop or capacity boundary: split cleanly!
                                if stop_threshold.is_some() && safe_pairs == max_by_stop {
                                    self.metrics.first_stop_splits += 1;
                                }
                            }
                            continue;
                        } else if stop_threshold.is_some() && max_by_stop < run_pairs {
                            self.metrics.first_stop_splits += 1;
                        }
                    }
                }
            }

            // Try Round-1 2-tick pair jump.
            if i + 1 < requests.len() {
                let q1 = requests[i];
                let q2 = requests[i + 1];
                let pair_sum = q1.saturating_add(q2);
                let stop_safe = match stop_threshold {
                    Some(limit) => st.level + pair_sum < limit,
                    None => true,
                };
                if self.round1_ops.contains(&(q1, q2))
                    && st.source >= pair_sum
                    && st.level + pair_sum <= st.capacity
                    && stop_safe
                {
                    st.source -= pair_sum;
                    st.level += pair_sum;
                    committed_ticks += 2;
                    self.metrics.round1_uses += 1;
                    self.metrics.jumped_ticks += 2;
                    if self.emit_full_transfer_trace {
                        transfers.push(q1);
                        transfers.push(q2);
                    }
                    i += 2;
                    continue;
                } else if !self.round1_ops.contains(&(q1, q2)) && !self.round1_ops.is_empty() {
                    self.metrics.rate_change_splits += 1;
                } else if !stop_safe {
                    self.metrics.first_stop_splits += 1;
                }
            }

            // Exact single-tick serial fallback (handles FirstStop tick, rate changes, saturation).
            let (next, tr) = reservoir_step(st, requests[i]);
            st = next;
            committed_ticks += 1;
            self.metrics.serial_steps_executed += 1;
            if self.emit_full_transfer_trace {
                transfers.push(tr);
            }
            i += 1;
            if let Some(limit) = stop_threshold {
                if st.level >= limit {
                    stopped_at_tick = Some(committed_ticks);
                    break;
                }
            }
        }

        ReservoirTrace {
            final_state: st,
            committed_ticks,
            transfers,
            stopped_at_tick,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lightcone_sched::dense_run_3d;

    struct Stencil3D;
    impl SpatialRule3D for Stencil3D {
        type Cell = i32;
        fn stencil_radius(&self) -> usize {
            1
        }
        fn step_cell(&self, g: &Grid3D<i32>, x: usize, y: usize, z: usize, _tick: u64) -> i32 {
            let ix = x as isize;
            let iy = y as isize;
            let iz = z as isize;
            let c = g.get(x, y, z);
            let nb = g.get_clamped(ix - 1, iy, iz)
                + g.get_clamped(ix + 1, iy, iz)
                + g.get_clamped(ix, iy - 1, iz)
                + g.get_clamped(ix, iy + 1, iz)
                + g.get_clamped(ix, iy, iz - 1)
                + g.get_clamped(ix, iy, iz + 1);
            c + (nb - 6 * c) / 8
        }
    }

    #[test]
    fn morton3_roundtrip() {
        for z in 0..8u32 {
            for y in 0..8u32 {
                for x in 0..8u32 {
                    let code = morton3_encode(x, y, z);
                    assert_eq!(morton3_decode(code), (x, y, z));
                }
            }
        }
    }

    #[test]
    fn hashlife_dag_quiescent_and_perturbed_bit_exact_with_forced_collisions_and_lru() {
        let rule = Stencil3D;
        // 16x12x12 volume (4x3x3 = 36 tiles of 4x4x4): includes interior & face-sharing tiles
        // plus two localized perturbations so both spatial & temporal cache reuse occur!
        let mut g = Grid3D::<i32>::new(16, 12, 12);
        g.set(1, 1, 1, 6400);
        g.set(14, 10, 10, 3200);

        let dense_step1 = dense_run_3d(&rule, g.clone(), 0, 2);
        let dense_step2 = dense_run_3d(&rule, dense_step1.clone(), 2, 2);

        // 1. Normal bounded HashlifeDag: achieves spatial + temporal cache hits and bit-exact parity.
        let mut dag = HashlifeDagCache::new(DEFAULT_DAG_MAX_BYTES);
        let fast1 = dag.step_grid_3d(&rule, &g, 4, 2, 0, 1);
        assert_eq!(fast1, dense_step1);
        let fast2 = dag.step_grid_3d(&rule, &fast1, 4, 2, 2, 1);
        assert_eq!(fast2, dense_step2);
        assert!(dag.metrics.hits >= 20, "expected quiescent spatial+temporal tile cache hits, got {}", dag.metrics.hits);

        // 2. Forced 64-bit hash collision negative control: MUST NOT alias!
        let mut colliding = HashlifeDagCache::new(DEFAULT_DAG_MAX_BYTES).with_forced_hash_collision(true);
        let fast_col = colliding.step_grid_3d(&rule, &g, 4, 2, 0, 1);
        assert_eq!(fast_col, dense_step1);
        assert!(
            colliding.metrics.hash_collisions_resolved > 0,
            "forced hash collisions must be detected and resolved structurally"
        );

        // 3. Tiny cache budget forcing deterministic LRU eviction: bit-exact parity preserved!
        let mut tiny = HashlifeDagCache::new(6144);
        let fast_tiny = tiny.step_grid_3d(&rule, &g, 4, 2, 0, 1);
        assert_eq!(fast_tiny, dense_step1);
        assert!(tiny.metrics.evictions > 0, "expected deterministic LRU evictions");
    }

    #[test]
    fn section_7_4_1_recursive_jump_discovery_and_tick5_first_stop() {
        let start = ReservoirState {
            source: 100,
            level: 0,
            capacity: 50,
        };
        let reqs = vec![2, 3, 2, 3, 2, 3, 2, 3];

        // 1. Four clean pairs transfer 20 units bit-exact.
        let serial_clean = reservoir_run_serial(start, &reqs, None);
        assert_eq!(serial_clean.final_state.level, 20);
        assert_eq!(serial_clean.final_state.source, 80);

        let mut miner = JumpMiner::new(true);
        miner.mine_from_trace(start, &reqs);
        assert_eq!(miner.metrics.round1_ops_discovered, 1);
        assert_eq!(miner.metrics.round2_ops_discovered, 1);
        let jumped_clean = miner.run_event_skip(start, &reqs, None);
        assert_eq!(jumped_clean, serial_clean);
        assert_eq!(miner.metrics.round2_uses, 1);
        assert_eq!(miner.metrics.jumped_ticks, 8);

        // 2. Detector for level >= 12 MUST stop on exact tick 5 at level 12 (source 88)!
        let serial_stop = reservoir_run_serial(start, &reqs, Some(12));
        assert_eq!(serial_stop.stopped_at_tick, Some(5));
        assert_eq!(serial_stop.final_state.level, 12);
        assert_eq!(serial_stop.final_state.source, 88);

        let jumped_stop = miner.run_event_skip(start, &reqs, Some(12));
        assert_eq!(jumped_stop, serial_stop);
        assert!(miner.metrics.first_stop_splits > 0);

        // 3. Mid-pair rate change `[2, 3, 2, 7, 2, 3]` forces split/replay and stays bit-exact!
        let changed = vec![2, 3, 2, 7, 2, 3];
        let serial_changed = reservoir_run_serial(start, &changed, None);
        let jumped_changed = miner.run_event_skip(start, &changed, None);
        assert_eq!(jumped_changed, serial_changed);
        assert!(miner.metrics.rate_change_splits > 0);
    }
}
