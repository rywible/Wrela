//! Real multi-thousand-slot pure-integer Episodic & Semantic Memory bank inside `BlanketScope`.
//!
//! Replaces 8-slot `htable8` toys with:
//! - `mem_slots` (default `4096`, configurable up to `16384+`) content-addressed episodic slots
//!   storing learned dense `key_dim`-dimensional integer keys (`i16`, Q10) and `val_dim`-dimensional
//!   integer values (`i16`, Q10), plus surprise salience & tick timestamp.
//! - Multi-bucket integer SimHash inverted index (`16` buckets via 4 deterministic hyperplanes +
//!   1-bit multi-probe fallback) for fast sub-linear content-addressed Top-K (`K = 4`) retrieval
//!   with exact pure-integer softmax weighting.
//! - `semantic_slots` (default `512`) consolidated semantic prototype slots updated during Sleep
//!   by merging high-salience episodic traces via integer EMA consolidation.
//! - Bounded episodic replay buffer storing multi-step experienced interaction traces strictly
//!   from the resident's own `SensoryPacket` stream for Sleep Integer-Muon / ParAD BPTT.

use crate::real_mind::backbone::{
    clamp_i16, clamp_i32, exp2_nonpos_q15, DetRng, GRID_CELLS, SENSORY_FLAT_DIM,
};

pub const NUM_LSH_BITS: usize = 4;
pub const NUM_LSH_BUCKETS: usize = 1 << NUM_LSH_BITS;
pub const TOP_K_RETRIEVE: usize = 4;

#[derive(Clone, Debug)]
pub struct MemorySlot {
    pub occupied: bool,
    pub key: Vec<i16>,   // Q10
    pub value: Vec<i16>, // Q10
    pub salience_q12: i32,
    pub tick: u64,
    pub bucket: u8,
    pub hit_count: u32,
}

impl MemorySlot {
    pub fn empty(key_dim: usize, val_dim: usize) -> Self {
        Self {
            occupied: false,
            key: vec![0i16; key_dim],
            value: vec![0i16; val_dim],
            salience_q12: 0,
            tick: 0,
            bucket: 0,
            hit_count: 0,
        }
    }
}

/// One sensory tick captured strictly at the resident's Markov blanket boundary.
#[derive(Clone, Debug)]
pub struct ReplayTick {
    pub flat_sensory: [i32; SENSORY_FLAT_DIM],
    pub acoustic_tokens: Vec<u16>,
}

/// Supervision target captured strictly from the physical acoustic or spatial sensory channel
/// during an awake episode (never from hidden world state!).
#[derive(Clone, Debug)]
pub enum ReplayTarget {
    /// Compositional multi-token acoustic utterance sequence `[bos, t0, t1, ...]`.
    Utterance { bos_token: u16, target_tokens: Vec<u16> },
    /// 2D `8x8` query grid + observed target output grid after physical step.
    SpatialGrid {
        query_grid: [u8; GRID_CELLS],
        target_grid: [u8; GRID_CELLS],
    },
}

/// Complete multi-step episode experienced by the resident, stored for Sleep BPTT replay.
#[derive(Clone, Debug)]
pub struct ReplayEpisode {
    pub ticks: Vec<ReplayTick>,
    pub target: ReplayTarget,
    pub salience_q12: i32,
    pub stored_tick: u64,
}

#[derive(Clone, Debug)]
pub struct EpisodicSemanticMemory {
    pub key_dim: usize,
    pub val_dim: usize,
    pub episodic_slots: Vec<MemorySlot>,
    pub semantic_slots: Vec<MemorySlot>,
    /// 4 deterministic integer LSH hyperplanes (`NUM_LSH_BITS x key_dim`, values in `{-1, +1}`).
    pub lsh_planes: Vec<i8>,
    /// Inverted index mapping bucket `0..16` -> slot indices currently in that bucket.
    pub buckets: [Vec<usize>; NUM_LSH_BUCKETS],
    pub write_cursor: usize,
    pub occupied_episodic: usize,
    pub occupied_semantic: usize,
    pub total_writes: u64,
    pub total_reads: u64,
    pub total_consolidations: u64,
    /// Multi-step episodic replay buffer for Sleep BPTT consolidation.
    pub replay_episodes: Vec<ReplayEpisode>,
    pub max_replay_episodes: usize,
    pub replay_cursor: usize,
}

impl EpisodicSemanticMemory {
    pub fn new(
        key_dim: usize,
        val_dim: usize,
        num_episodic: usize,
        num_semantic: usize,
        max_replay_episodes: usize,
        seed: u64,
    ) -> Self {
        let mut rng = DetRng::new(seed ^ 0x517c_c1b7_2722_0a95);
        let mut lsh_planes = Vec::with_capacity(NUM_LSH_BITS * key_dim);
        for _ in 0..(NUM_LSH_BITS * key_dim) {
            lsh_planes.push(if (rng.next_u64() & 1) == 0 { 1i8 } else { -1i8 });
        }
        let episodic_slots = (0..num_episodic)
            .map(|_| MemorySlot::empty(key_dim, val_dim))
            .collect();
        let semantic_slots = (0..num_semantic)
            .map(|_| MemorySlot::empty(key_dim, val_dim))
            .collect();
        Self {
            key_dim,
            val_dim,
            episodic_slots,
            semantic_slots,
            lsh_planes,
            buckets: std::array::from_fn(|_| Vec::new()),
            write_cursor: 0,
            occupied_episodic: 0,
            occupied_semantic: 0,
            total_writes: 0,
            total_reads: 0,
            total_consolidations: 0,
            replay_episodes: Vec::with_capacity(max_replay_episodes.min(2048)),
            max_replay_episodes: max_replay_episodes.max(16),
            replay_cursor: 0,
        }
    }

    /// Compute 4-bit integer SimHash bucket for a dense integer key/query vector.
    #[inline]
    pub fn bucket_of_i32(&self, vec: &[i32]) -> usize {
        let mut code = 0usize;
        for b in 0..NUM_LSH_BITS {
            let plane = &self.lsh_planes[b * self.key_dim..(b + 1) * self.key_dim];
            let mut dot: i64 = 0;
            for j in 0..self.key_dim {
                dot += (plane[j] as i64) * (vec[j] as i64);
            }
            if dot >= 0 {
                code |= 1 << b;
            }
        }
        code
    }

    #[inline]
    pub fn bucket_of_i16(&self, vec: &[i16]) -> usize {
        let mut code = 0usize;
        for b in 0..NUM_LSH_BITS {
            let plane = &self.lsh_planes[b * self.key_dim..(b + 1) * self.key_dim];
            let mut dot: i64 = 0;
            for j in 0..self.key_dim {
                dot += (plane[j] as i64) * (vec[j] as i64);
            }
            if dot >= 0 {
                code |= 1 << b;
            }
        }
        code
    }

    /// Store a dense `(key, value)` memory trace into the multi-thousand-slot episodic bank.
    pub fn write_episodic(&mut self, key: &[i16], value: &[i16], salience_q12: i32, tick: u64) {
        if self.episodic_slots.is_empty() {
            return;
        }
        let slot_idx = self.write_cursor % self.episodic_slots.len();
        self.write_cursor = self.write_cursor.wrapping_add(1);

        let new_bucket = self.bucket_of_i16(key);
        let old_occupied = self.episodic_slots[slot_idx].occupied;
        let old_bucket = self.episodic_slots[slot_idx].bucket as usize;
        if old_occupied {
            if let Some(pos) = self.buckets[old_bucket].iter().position(|&s| s == slot_idx) {
                self.buckets[old_bucket].swap_remove(pos);
            }
        } else {
            self.occupied_episodic += 1;
        }

        let slot = &mut self.episodic_slots[slot_idx];
        slot.occupied = true;
        slot.key.copy_from_slice(key);
        slot.value.copy_from_slice(value);
        slot.salience_q12 = salience_q12;
        slot.tick = tick;
        slot.bucket = new_bucket as u8;
        slot.hit_count = 0;

        self.buckets[new_bucket].push(slot_idx);
        self.total_writes += 1;
    }

    /// Record a complete multi-step experienced episode for Sleep BPTT replay.
    pub fn record_replay_episode(&mut self, ep: ReplayEpisode) {
        if self.replay_episodes.len() < self.max_replay_episodes {
            self.replay_episodes.push(ep);
        } else {
            let idx = self.replay_cursor % self.max_replay_episodes;
            self.replay_episodes[idx] = ep;
        }
        self.replay_cursor = self.replay_cursor.wrapping_add(1);
    }

    /// Content-addressed Top-K (`K = 4`) retrieval across the primary LSH bucket, 1-bit Hamming
    /// neighbor buckets (if sparse), and consolidated semantic prototypes.
    /// Returns `(retrieved_val_q12, macs)`.
    pub fn retrieve(&mut self, query_q12: &[i32]) -> (Vec<i32>, u64) {
        self.total_reads += 1;
        let mut out = vec![0i32; self.val_dim];
        if self.occupied_episodic == 0 && self.occupied_semantic == 0 {
            return (out, 0);
        }

        let b0 = self.bucket_of_i32(query_q12);
        let mut macs = (NUM_LSH_BITS * self.key_dim) as u64;

        // Collect Top-K candidates: (score_q12, is_semantic, slot_idx)
        let mut top: [(i32, bool, usize); TOP_K_RETRIEVE] = [(i32::MIN, false, 0); TOP_K_RETRIEVE];
        let mut found = 0usize;

        let mut score_candidate = |slot_key: &[i16], is_sem: bool, idx: usize, macs: &mut u64| {
            let mut dot: i64 = 0;
            for j in 0..self.key_dim {
                dot += (query_q12[j] as i64) * (slot_key[j] as i64);
            }
            *macs += self.key_dim as u64;
            // Scale by 1 / (1024 * sqrt(key_dim)) = 1 / (1024 * 8) = >> 13 to Q12 similarity
            let score = clamp_i32((dot >> 13) as i32, -32768, 32768);
            if found < TOP_K_RETRIEVE {
                top[found] = (score, is_sem, idx);
                found += 1;
            } else {
                // Replace minimum if strictly better
                let mut min_pos = 0usize;
                for k in 1..TOP_K_RETRIEVE {
                    if top[k].0 < top[min_pos].0 {
                        min_pos = k;
                    }
                }
                if score > top[min_pos].0 {
                    top[min_pos] = (score, is_sem, idx);
                }
            }
        };

        // 1. Probe primary LSH bucket (bounded to 128 most recent candidates if heavily populated)
        let primary = &self.buckets[b0];
        let step_stride = (primary.len() / 128).max(1);
        for &slot_idx in primary.iter().step_by(step_stride) {
            let s = &self.episodic_slots[slot_idx];
            if s.occupied {
                score_candidate(&s.key, false, slot_idx, &mut macs);
            }
        }

        // 2. If primary bucket had fewer than 8 items, also probe 1-bit Hamming neighbor buckets
        if primary.len() < 8 {
            for bit in 0..NUM_LSH_BITS {
                let nb = b0 ^ (1 << bit);
                for &slot_idx in self.buckets[nb].iter().take(32) {
                    let s = &self.episodic_slots[slot_idx];
                    if s.occupied {
                        score_candidate(&s.key, false, slot_idx, &mut macs);
                    }
                }
            }
        }

        // 3. Probe consolidated semantic memory prototypes (up to 64 active prototypes)
        let sem_limit = self.occupied_semantic.min(self.semantic_slots.len());
        let sem_stride = (sem_limit / 64).max(1);
        for idx in (0..sem_limit).step_by(sem_stride) {
            let s = &self.semantic_slots[idx];
            if s.occupied {
                score_candidate(&s.key, true, idx, &mut macs);
            }
        }

        if found == 0 {
            return (out, macs);
        }

        // Pure-integer softmax over Top-K scores
        let mut max_s = i32::MIN;
        for k in 0..found {
            if top[k].0 > max_s {
                max_s = top[k].0;
            }
        }
        let mut weights = [0u32; TOP_K_RETRIEVE];
        let mut sum_w: u64 = 0;
        for k in 0..found {
            let dz = (top[k].0 as i64 - max_s as i64).clamp(-65536, 0);
            let w = exp2_nonpos_q15(((dz * 5909) >> 12) as i32);
            weights[k] = w;
            sum_w += w as u64;
        }
        let sum_w = sum_w.max(1);

        for k in 0..found {
            let w_q15 = (((weights[k] as u64) << 15) / sum_w) as i64;
            let (is_sem, idx) = (top[k].1, top[k].2);
            let slot = if is_sem {
                &mut self.semantic_slots[idx]
            } else {
                &mut self.episodic_slots[idx]
            };
            slot.hit_count = slot.hit_count.saturating_add(1);
            // Values are stored in Q10 -> shift << 2 to Q12 before Q15 weighting (net >> 13)
            for j in 0..self.val_dim {
                out[j] = clamp_i32(
                    out[j].saturating_add(((w_q15 * (slot.value[j] as i64)) >> 13) as i32),
                    -65536,
                    65536,
                );
            }
        }
        macs += (found * self.val_dim) as u64;
        (out, macs)
    }

    /// Sleep memory consolidation: merge high-salience episodic traces into semantic prototypes
    /// via pure-integer EMA (`7/8 old + 1/8 new`), or allocate new semantic prototypes.
    pub fn consolidate_during_sleep(&mut self, max_items: usize) -> usize {
        if self.semantic_slots.is_empty() || self.occupied_episodic == 0 {
            return 0;
        }
        // Select up to `max_items` high-salience episodic slots
        let mut indices: Vec<usize> = self
            .episodic_slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.occupied)
            .map(|(i, _)| i)
            .collect();
        indices.sort_by(|&a, &b| {
            self.episodic_slots[b]
                .salience_q12
                .cmp(&self.episodic_slots[a].salience_q12)
                .then_with(|| b.cmp(&a))
        });

        let mut merged = 0usize;
        for &ep_idx in indices.iter().take(max_items) {
            let ep_key = self.episodic_slots[ep_idx].key.clone();
            let ep_val = self.episodic_slots[ep_idx].value.clone();
            let ep_sal = self.episodic_slots[ep_idx].salience_q12;
            let ep_tick = self.episodic_slots[ep_idx].tick;

            // Find closest existing semantic prototype
            let mut best_sem: Option<(usize, i64)> = None;
            for s_idx in 0..self.occupied_semantic {
                let sem = &self.semantic_slots[s_idx];
                let mut dot: i64 = 0;
                for j in 0..self.key_dim {
                    dot += (ep_key[j] as i64) * (sem.key[j] as i64);
                }
                if best_sem.map_or(true, |(_, best)| dot > best) {
                    best_sem = Some((s_idx, dot));
                }
            }

            // Merge threshold in Q20 dot product (~0.5 cosine for unit Q10 vectors)
            let merge_threshold: i64 = (self.key_dim as i64) * 262_144;
            if let Some((s_idx, best_dot)) = best_sem {
                if best_dot >= merge_threshold || self.occupied_semantic >= self.semantic_slots.len()
                {
                    let sem = &mut self.semantic_slots[s_idx];
                    for j in 0..self.key_dim {
                        sem.key[j] = clamp_i16(((sem.key[j] as i32) * 7 + (ep_key[j] as i32)) >> 3);
                    }
                    for j in 0..self.val_dim {
                        sem.value[j] =
                            clamp_i16(((sem.value[j] as i32) * 7 + (ep_val[j] as i32)) >> 3);
                    }
                    sem.salience_q12 = sem.salience_q12.max(ep_sal);
                    sem.tick = ep_tick;
                    merged += 1;
                    continue;
                }
            }

            // Otherwise allocate a fresh semantic prototype slot
            if self.occupied_semantic < self.semantic_slots.len() {
                let s_idx = self.occupied_semantic;
                self.occupied_semantic += 1;
                let sem = &mut self.semantic_slots[s_idx];
                sem.occupied = true;
                sem.key.copy_from_slice(&ep_key);
                sem.value.copy_from_slice(&ep_val);
                sem.salience_q12 = ep_sal;
                sem.tick = ep_tick;
                sem.hit_count = 0;
                merged += 1;
            }
        }
        self.total_consolidations += merged as u64;
        merged
    }
}
