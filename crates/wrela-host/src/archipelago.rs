//! Phase 44 (§7.5 / S4 / G4): Zero-Telepathy `HubConvergence` Archipelago & CoW Page Store.
//!
//! Guarantees:
//! - Strict zero-telepathy isolation across `N` islands (`16..1024+`): each island
//!   advances ONLY from its own local state, its own private CoW pages, and its
//!   own explicitly delivered physical `BoundaryPayload` inbox. No cross-island
//!   private reads, no weight averaging (`FedAvg`), and no hidden state sharing.
//! - Immutable shared base pages (`Arc<Vec<Vec<i32>>>`) with per-island sparse
//!   Copy-on-Write (`BTreeMap<usize, Vec<i32>>`) overlays and honest memory
//!   accounting (charging shared base, private CoW pages, and index metadata).
//! - Conserved physical transit (`WaveScroll`, `PhysicalCargo`, `Emissary`) with
//!   atomic departure debit, unique in-transit ownership, exact arrival tick, and
//!   strictly-once monotonic sequence receipts (`seq == consumed + 1`).
//! - Public-only `H0/H1` sheaf curation over `WaveScroll` claims (type-enforced
//!   blindness to private island/emissary memory).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

/// Errors raised by `Archipelago` (fail-closed on conservation, receipt, or bounds violations).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArchipelagoError {
    UnknownIsland(u32),
    InsufficientInventory {
        island: u32,
        available: i64,
        required: i64,
    },
    NegativeAmount(i64),
    InvalidTransitDelay(u64),
    InvalidReceiptSequence {
        from: u32,
        to: u32,
        expected: u64,
        got: u64,
    },
    MisroutedEnvelope {
        expected_to: u32,
        got_to: u32,
    },
    InvalidArrivalTick {
        expected_tick: u64,
        got_arrive_tick: u64,
    },
    InvalidPageIndex {
        page: usize,
        num_pages: usize,
    },
    ConservationViolation {
        expected: i64,
        actual: i64,
    },
}

impl fmt::Display for ArchipelagoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownIsland(id) => write!(f, "unknown island {id}"),
            Self::InsufficientInventory {
                island,
                available,
                required,
            } => write!(
                f,
                "island {island} insufficient inventory: have {available}, need {required}"
            ),
            Self::NegativeAmount(v) => write!(f, "negative physical quantity {v} forbidden"),
            Self::InvalidTransitDelay(d) => write!(f, "transit delay must be >= 1, got {d}"),
            Self::InvalidReceiptSequence {
                from,
                to,
                expected,
                got,
            } => write!(
                f,
                "receipt sequence violation ({from} -> {to}): expected {expected}, got {got}"
            ),
            Self::MisroutedEnvelope {
                expected_to,
                got_to,
            } => write!(
                f,
                "misrouted envelope: island {expected_to} received payload addressed to {got_to}"
            ),
            Self::InvalidArrivalTick {
                expected_tick,
                got_arrive_tick,
            } => write!(
                f,
                "arrival tick mismatch: island at tick {expected_tick} received envelope due at {got_arrive_tick}"
            ),
            Self::InvalidPageIndex { page, num_pages } => {
                write!(f, "CoW page index {page} out of bounds (num_pages={num_pages})")
            }
            Self::ConservationViolation { expected, actual } => {
                write!(f, "archipelago ledger violation: expected {expected}, got {actual}")
            }
        }
    }
}

impl std::error::Error for ArchipelagoError {}

/// Immutable base page store shared across all islands (read-only after init).
#[derive(Clone, Debug)]
pub struct SharedBasePages {
    pub page_words: usize,
    pub pages: Arc<Vec<Vec<i32>>>,
}

impl SharedBasePages {
    pub fn new(num_pages: usize, page_words: usize, fill_fn: impl Fn(usize, usize) -> i32) -> Self {
        let mut pages = Vec::with_capacity(num_pages);
        for p in 0..num_pages {
            let mut page = Vec::with_capacity(page_words);
            for w in 0..page_words {
                page.push(fill_fn(p, w));
            }
            pages.push(page);
        }
        Self {
            page_words,
            pages: Arc::new(pages),
        }
    }

    pub fn num_pages(&self) -> usize {
        self.pages.len()
    }

    pub fn byte_size(&self) -> usize {
        self.pages.len() * self.page_words * std::mem::size_of::<i32>()
    }
}

/// Per-island sparse private Copy-on-Write page overlay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CowPageOverlay {
    shared: Arc<Vec<Vec<i32>>>,
    page_words: usize,
    private_pages: BTreeMap<usize, Vec<i32>>,
}

impl CowPageOverlay {
    pub fn new(base: &SharedBasePages) -> Self {
        Self {
            shared: Arc::clone(&base.pages),
            page_words: base.page_words,
            private_pages: BTreeMap::new(),
        }
    }

    pub fn read_word(&self, page: usize, offset: usize) -> Result<i32, ArchipelagoError> {
        if page >= self.shared.len() {
            return Err(ArchipelagoError::InvalidPageIndex {
                page,
                num_pages: self.shared.len(),
            });
        }
        let slice = self
            .private_pages
            .get(&page)
            .map(Vec::as_slice)
            .unwrap_or_else(|| self.shared[page].as_slice());
        Ok(slice[offset])
    }

    /// Copy-on-write mutation: clones ONLY the touched page into this island's
    /// private overlay without mutating the shared base or any other island!
    pub fn write_word(
        &mut self,
        page: usize,
        offset: usize,
        value: i32,
    ) -> Result<(), ArchipelagoError> {
        if page >= self.shared.len() {
            return Err(ArchipelagoError::InvalidPageIndex {
                page,
                num_pages: self.shared.len(),
            });
        }
        let entry = self
            .private_pages
            .entry(page)
            .or_insert_with(|| self.shared[page].clone());
        entry[offset] = value;
        Ok(())
    }

    pub fn private_page_count(&self) -> usize {
        self.private_pages.len()
    }

    pub fn private_data_bytes(&self) -> usize {
        self.private_pages.len() * self.page_words * std::mem::size_of::<i32>()
    }

    pub fn index_overhead_bytes(&self) -> usize {
        // Honest per-entry BTreeMap + Vec header overhead estimate (48 bytes per private page).
        std::mem::size_of::<Self>() + self.private_pages.len() * 48
    }
}

/// Honest R2 memory sharing report across an archipelago.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CowMemoryReport {
    pub num_islands: usize,
    pub num_pages: usize,
    pub page_bytes: usize,
    pub shared_base_bytes: usize,
    pub total_private_cow_bytes: usize,
    pub total_index_overhead_bytes: usize,
    pub total_actual_bytes: usize,
    pub unshared_dense_bytes: usize,
    /// `unshared_dense_bytes * 100 / total_actual_bytes` (fixed-point 2-decimal ratio).
    pub compression_ratio_x100: u64,
}

/// Public physical knowledge record exchanged across islands (§7.5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveScroll {
    pub scroll_id: u64,
    pub author_island: u32,
    pub topic_id: u32,
    pub claim_value: i64,
    pub verified_proof: bool,
}

/// Embodied traveling emissary carrying conserved inventory, public scrolls, and
/// its own sealed private memory (never inspected or averaged by the Hub!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Emissary {
    pub emissary_id: u64,
    pub home_island: u32,
    pub carried_inventory: i64,
    pub carried_scrolls: Vec<WaveScroll>,
    pub private_memory: Vec<i64>,
}

/// Authorized physical payloads that may cross island boundaries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoundaryPayload {
    Scroll(WaveScroll),
    Cargo { units: i64 },
    Emissary(Emissary),
}

impl BoundaryPayload {
    pub fn conserved_inventory(&self) -> i64 {
        match self {
            Self::Scroll(_) => 0,
            Self::Cargo { units } => *units,
            Self::Emissary(e) => e.carried_inventory,
        }
    }
}

/// Unique in-flight physical envelope held exclusively in transit until `arrive_tick`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InTransitEnvelope {
    pub from: u32,
    pub to: u32,
    pub seq: u64,
    pub depart_tick: u64,
    pub arrive_tick: u64,
    pub transit_cost: i64,
    pub payload: BoundaryPayload,
}

/// Ordered audit events recorded per island.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IslandEvent {
    TickLocal { tick: u64, local_digest: i64 },
    ReceivedScroll { tick: u64, from: u32, seq: u64, scroll_id: u64 },
    ReceivedCargo { tick: u64, from: u32, seq: u64, units: i64 },
    ReceivedEmissary { tick: u64, from: u32, seq: u64, emissary_id: u64 },
}

/// Completely isolated island state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Island {
    pub id: u32,
    pub tick: u64,
    pub public_inventory: i64,
    pub public_scrolls: Vec<WaveScroll>,
    pub hosted_emissaries: Vec<Emissary>,
    /// STRICTLY PRIVATE state: never read by other islands or Hub curation!
    pub private_mind_state: Vec<i64>,
    pub cow_pages: CowPageOverlay,
    /// Strictly-once per-sender sequence tracker (`seq == consumed + 1`).
    pub consumed_seq: BTreeMap<u32, u64>,
    pub outgoing_seq: BTreeMap<u32, u64>,
    pub events: Vec<IslandEvent>,
}

impl Island {
    pub fn new(id: u32, initial_inventory: i64, private_seed: Vec<i64>, base: &SharedBasePages) -> Self {
        Self {
            id,
            tick: 0,
            public_inventory: initial_inventory,
            public_scrolls: Vec::new(),
            hosted_emissaries: Vec::new(),
            private_mind_state: private_seed,
            cow_pages: CowPageOverlay::new(base),
            consumed_seq: BTreeMap::new(),
            outgoing_seq: BTreeMap::new(),
            events: Vec::new(),
        }
    }

    pub fn total_inventory(&self) -> i64 {
        let em_inv: i64 = self.hosted_emissaries.iter().map(|e| e.carried_inventory).sum();
        self.public_inventory + em_inv
    }

    /// Deterministic local island step: reads ONLY `&mut self` and its own delivered
    /// physical `inbox` envelopes. Zero access to any other island!
    pub fn step_local(&mut self, inbox: &[InTransitEnvelope]) -> Result<(), ArchipelagoError> {
        // 1. Admit explicitly delivered physical boundary payloads in canonical order.
        for env in inbox {
            if env.to != self.id {
                return Err(ArchipelagoError::MisroutedEnvelope {
                    expected_to: self.id,
                    got_to: env.to,
                });
            }
            if env.arrive_tick != self.tick {
                return Err(ArchipelagoError::InvalidArrivalTick {
                    expected_tick: self.tick,
                    got_arrive_tick: env.arrive_tick,
                });
            }
            let prev_seq = self.consumed_seq.get(&env.from).copied().unwrap_or(0);
            if env.seq != prev_seq + 1 {
                return Err(ArchipelagoError::InvalidReceiptSequence {
                    from: env.from,
                    to: self.id,
                    expected: prev_seq + 1,
                    got: env.seq,
                });
            }
            self.consumed_seq.insert(env.from, env.seq);
            match &env.payload {
                BoundaryPayload::Scroll(scroll) => {
                    self.public_scrolls.push(scroll.clone());
                    // Island's private mind may learn ONLY from the received public scroll claim!
                    if let Some(slot) = self.private_mind_state.get_mut(0) {
                        *slot = slot.wrapping_add(scroll.claim_value);
                    }
                    self.events.push(IslandEvent::ReceivedScroll {
                        tick: self.tick,
                        from: env.from,
                        seq: env.seq,
                        scroll_id: scroll.scroll_id,
                    });
                }
                BoundaryPayload::Cargo { units } => {
                    self.public_inventory += *units;
                    self.events.push(IslandEvent::ReceivedCargo {
                        tick: self.tick,
                        from: env.from,
                        seq: env.seq,
                        units: *units,
                    });
                }
                BoundaryPayload::Emissary(em) => {
                    // Emissary preserves its private memory intact; only its public scrolls
                    // are shared on the local shelf (zero weight averaging!).
                    for sc in &em.carried_scrolls {
                        self.public_scrolls.push(sc.clone());
                        if let Some(slot) = self.private_mind_state.get_mut(0) {
                            *slot = slot.wrapping_add(sc.claim_value);
                        }
                    }
                    let em_id = em.emissary_id;
                    self.hosted_emissaries.push(em.clone());
                    self.events.push(IslandEvent::ReceivedEmissary {
                        tick: self.tick,
                        from: env.from,
                        seq: env.seq,
                        emissary_id: em_id,
                    });
                }
            }
        }

        // 2. Purely local private & CoW evolution.
        let mut digest: i64 = self.public_inventory;
        for (idx, lane) in self.private_mind_state.iter_mut().enumerate() {
            *lane = lane.wrapping_add((idx as i64) + 1);
            digest = digest.wrapping_mul(31).wrapping_add(*lane);
        }
        // Touch a deterministic CoW page only when inventory is nonzero and scroll arrived.
        if !inbox.is_empty() && self.cow_pages.shared.len() > 0 {
            let page_idx = (self.id as usize) % self.cow_pages.shared.len();
            let old = self.cow_pages.read_word(page_idx, 0)?;
            self.cow_pages
                .write_word(page_idx, 0, old.wrapping_add(inbox.len() as i32))?;
        }

        self.events.push(IslandEvent::TickLocal {
            tick: self.tick,
            local_digest: digest,
        });
        self.tick += 1;
        Ok(())
    }
}

/// Public `H0/H1` sheaf curation report over `WaveScroll` claims ONLY.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SheafCurationReport {
    /// Topics where all reporting public scrolls agree (`H0` global section).
    pub h0_consensus: BTreeMap<u32, i64>,
    /// Topics with conflicting public claims shelved side-by-side (`H1` obstruction).
    pub h1_obstructions: BTreeMap<u32, Vec<(u32, i64, bool)>>,
    pub verified_scroll_count: usize,
}

/// Curate public `WaveScroll`s into `H0` consensus sections and `H1` side-by-side
/// obstructions. Signature strictly accepts ONLY `&[WaveScroll]` — zero access
/// to any private island or emissary state!
pub fn curate_public_sheaf(scrolls: &[WaveScroll]) -> SheafCurationReport {
    let mut by_topic: BTreeMap<u32, Vec<&WaveScroll>> = BTreeMap::new();
    let mut verified_scroll_count = 0usize;
    for sc in scrolls {
        if sc.verified_proof {
            verified_scroll_count += 1;
        }
        by_topic.entry(sc.topic_id).or_default().push(sc);
    }

    let mut h0_consensus = BTreeMap::new();
    let mut h1_obstructions = BTreeMap::new();
    for (topic, list) in by_topic {
        let first_val = list[0].claim_value;
        if list.iter().all(|s| s.claim_value == first_val) {
            h0_consensus.insert(topic, first_val);
        } else {
            let entries: Vec<(u32, i64, bool)> = list
                .iter()
                .map(|s| (s.author_island, s.claim_value, s.verified_proof))
                .collect();
            h1_obstructions.insert(topic, entries);
        }
    }

    SheafCurationReport {
        h0_consensus,
        h1_obstructions,
        verified_scroll_count,
    }
}

/// Multi-island `HubConvergence` archipelago coordinator enforcing conservation,
/// strictly-once physical transport, CoW memory sharing, and zero telepathy.
pub struct ArchipelagoHub {
    pub base_pages: SharedBasePages,
    pub islands: Vec<Island>,
    pub in_transit: Vec<InTransitEnvelope>,
    pub spent_transit_energy: i64,
    pub initial_total_inventory: i64,
    pub current_tick: u64,
    pub wall_time_ns: u64,
}

impl ArchipelagoHub {
    pub fn new(
        num_islands: usize,
        initial_inventory_per_island: i64,
        base_pages: SharedBasePages,
        private_seed_fn: impl Fn(u32) -> Vec<i64>,
    ) -> Self {
        let mut islands = Vec::with_capacity(num_islands);
        let mut total = 0i64;
        for id in 0..num_islands as u32 {
            let isl = Island::new(id, initial_inventory_per_island, private_seed_fn(id), &base_pages);
            total += isl.total_inventory();
            islands.push(isl);
        }
        Self {
            base_pages,
            islands,
            in_transit: Vec::new(),
            spent_transit_energy: 0,
            initial_total_inventory: total,
            current_tick: 0,
            wall_time_ns: 0,
        }
    }

    /// Exact global inventory + transit energy conservation total.
    pub fn total_conserved_inventory(&self) -> i64 {
        let island_sum: i64 = self.islands.iter().map(Island::total_inventory).sum();
        let transit_sum: i64 = self
            .in_transit
            .iter()
            .map(|e| e.payload.conserved_inventory())
            .sum();
        island_sum + transit_sum + self.spent_transit_energy
    }

    pub fn verify_conservation(&self) -> Result<(), ArchipelagoError> {
        let actual = self.total_conserved_inventory();
        if actual != self.initial_total_inventory {
            return Err(ArchipelagoError::ConservationViolation {
                expected: self.initial_total_inventory,
                actual,
            });
        }
        Ok(())
    }

    /// Dispatch a physical payload from `from` to `to` with explicit travel delay
    /// and energy cost. Debits sender atomically and places payload in unique
    /// in-transit custody.
    pub fn dispatch_payload(
        &mut self,
        from: u32,
        to: u32,
        transit_ticks: u64,
        transit_cost: i64,
        payload: BoundaryPayload,
    ) -> Result<u64, ArchipelagoError> {
        if transit_ticks == 0 {
            return Err(ArchipelagoError::InvalidTransitDelay(0));
        }
        if transit_cost < 0 {
            return Err(ArchipelagoError::NegativeAmount(transit_cost));
        }
        let payload_inv = payload.conserved_inventory();
        if payload_inv < 0 {
            return Err(ArchipelagoError::NegativeAmount(payload_inv));
        }
        if (from as usize) >= self.islands.len() {
            return Err(ArchipelagoError::UnknownIsland(from));
        }
        if (to as usize) >= self.islands.len() {
            return Err(ArchipelagoError::UnknownIsland(to));
        }

        let sender = &mut self.islands[from as usize];
        let total_debit = transit_cost + payload_inv;
        if sender.public_inventory < total_debit {
            return Err(ArchipelagoError::InsufficientInventory {
                island: from,
                available: sender.public_inventory,
                required: total_debit,
            });
        }
        sender.public_inventory -= total_debit;
        let seq = sender.outgoing_seq.get(&to).copied().unwrap_or(0) + 1;
        sender.outgoing_seq.insert(to, seq);

        self.spent_transit_energy += transit_cost;
        self.in_transit.push(InTransitEnvelope {
            from,
            to,
            seq,
            depart_tick: self.current_tick,
            arrive_tick: self.current_tick + transit_ticks,
            transit_cost,
            payload,
        });
        self.verify_conservation()?;
        Ok(seq)
    }

    /// Advance all islands by one tick concurrently via `std::thread::scope`,
    /// delivering ONLY envelopes due at `self.current_tick` in canonical order.
    pub fn step_all_parallel(&mut self, num_threads: usize) -> Result<(), ArchipelagoError> {
        let t0 = Instant::now();
        let now = self.current_tick;

        // Partition due envelopes vs still-in-transit envelopes.
        let mut due_by_dest: Vec<Vec<InTransitEnvelope>> = vec![Vec::new(); self.islands.len()];
        let mut still_flying = Vec::with_capacity(self.in_transit.len());
        for env in self.in_transit.drain(..) {
            if env.arrive_tick == now {
                due_by_dest[env.to as usize].push(env);
            } else {
                still_flying.push(env);
            }
        }
        self.in_transit = still_flying;

        // Canonical deterministic delivery order per island: `(from, seq)`.
        for inbox in &mut due_by_dest {
            inbox.sort_by_key(|e| (e.from, e.seq));
        }

        // Step every island strictly isolated from all other islands!
        let n = self.islands.len();
        let workers = num_threads.min(n).max(1);
        let chunk_sz = (n + workers - 1) / workers;
        let mut first_err: Option<ArchipelagoError> = None;

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for (island_chunk, inbox_chunk) in self
                .islands
                .chunks_mut(chunk_sz)
                .zip(due_by_dest.chunks(chunk_sz))
            {
                handles.push(s.spawn(move || -> Result<(), ArchipelagoError> {
                    for (isl, inbox) in island_chunk.iter_mut().zip(inbox_chunk.iter()) {
                        isl.step_local(inbox)?;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                if let Err(e) = h.join().expect("archipelago worker panicked") {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        });

        if let Some(e) = first_err {
            return Err(e);
        }

        self.current_tick += 1;
        self.verify_conservation()?;
        self.wall_time_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// Collect all public `WaveScroll`s published across all islands and curate via `H0/H1`.
    pub fn curate_hub_scrolls(&self) -> SheafCurationReport {
        let mut public_all = Vec::new();
        for isl in &self.islands {
            public_all.extend(isl.public_scrolls.iter().cloned());
        }
        curate_public_sheaf(&public_all)
    }

    /// Compute honest R2 CoW memory footprint across all islands.
    pub fn memory_report(&self) -> CowMemoryReport {
        let shared_base_bytes = self.base_pages.byte_size();
        let total_private_cow_bytes: usize = self
            .islands
            .iter()
            .map(|isl| isl.cow_pages.private_data_bytes())
            .sum();
        let total_index_overhead_bytes: usize = self
            .islands
            .iter()
            .map(|isl| isl.cow_pages.index_overhead_bytes())
            .sum();
        let total_actual_bytes =
            shared_base_bytes + total_private_cow_bytes + total_index_overhead_bytes;
        let unshared_dense_bytes = self.islands.len() * shared_base_bytes;
        let compression_ratio_x100 = if total_actual_bytes == 0 {
            100
        } else {
            ((unshared_dense_bytes as u128 * 100) / total_actual_bytes as u128) as u64
        };
        CowMemoryReport {
            num_islands: self.islands.len(),
            num_pages: self.base_pages.num_pages(),
            page_bytes: self.base_pages.page_words * std::mem::size_of::<i32>(),
            shared_base_bytes,
            total_private_cow_bytes,
            total_index_overhead_bytes,
            total_actual_bytes,
            unshared_dense_bytes,
            compression_ratio_x100,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_telepathy_twin_intervention_and_exact_transit_delivery() {
        let base = SharedBasePages::new(16, 64, |p, w| (p * 100 + w) as i32);

        // Twin A: Island 1 has private mind [10, 20, 30].
        let mut twin_a = ArchipelagoHub::new(4, 1_000, base.clone(), |id| {
            if id == 1 {
                vec![10, 20, 30]
            } else {
                vec![id as i64; 3]
            }
        });
        // Twin B: Island 1 has COMPLETELY DIFFERENT private mind [999_999, -888_888, 777_777]
        // and mutates its private CoW pages heavily!
        let mut twin_b = ArchipelagoHub::new(4, 1_000, base, |id| {
            if id == 1 {
                vec![999_999, -888_888, 777_777]
            } else {
                vec![id as i64; 3]
            }
        });
        twin_b.islands[1].cow_pages.write_word(0, 0, 123_456).unwrap();

        // Advance 25 ticks with ZERO cross-island physical transport:
        // Island 0 MUST be 100% bit-identical across Twin A and Twin B!
        for _ in 0..25 {
            twin_a.step_all_parallel(2).unwrap();
            twin_b.step_all_parallel(2).unwrap();
            assert_eq!(
                twin_a.islands[0], twin_b.islands[0],
                "zero-telepathy violation: hidden Island 1 state leaked into Island 0!"
            );
        }

        // Now dispatch an authorized physical WaveScroll from Island 1 -> Island 0 on Twin B ONLY
        // with transit_ticks = 5 (departs tick 25, arrives tick 30).
        let scroll = WaveScroll {
            scroll_id: 77,
            author_island: 1,
            topic_id: 5,
            claim_value: 42,
            verified_proof: true,
        };
        twin_b
            .dispatch_payload(1, 0, 5, 10, BoundaryPayload::Scroll(scroll))
            .unwrap();

        // Ticks 25..29 (in flight): Island 0 MUST STILL BE 100% BIT-IDENTICAL!
        for t in 25..30 {
            twin_a.step_all_parallel(2).unwrap();
            twin_b.step_all_parallel(2).unwrap();
            assert_eq!(
                twin_a.islands[0], twin_b.islands[0],
                "causal violation: payload took effect before arrival at tick {t}!"
            );
        }

        // Tick 30 (exact arrival tick): Island 0 receives physical scroll and diverges!
        twin_a.step_all_parallel(2).unwrap();
        twin_b.step_all_parallel(2).unwrap();
        assert_ne!(twin_a.islands[0], twin_b.islands[0]);
        assert_eq!(twin_b.islands[0].public_scrolls.len(), 1);
        assert_eq!(twin_b.islands[0].public_scrolls[0].scroll_id, 77);
        assert_eq!(twin_a.islands[0].public_scrolls.len(), 0);
    }

    #[test]
    fn conservation_once_only_receipts_and_negative_rejections() {
        let base = SharedBasePages::new(8, 32, |_, _| 0);
        let mut hub = ArchipelagoHub::new(4, 500, base, |_| vec![1, 2]);
        assert_eq!(hub.initial_total_inventory, 2_000);

        // Unfunded dispatch rejected fail-closed.
        assert!(matches!(
            hub.dispatch_payload(0, 1, 2, 100, BoundaryPayload::Cargo { units: 450 }),
            Err(ArchipelagoError::InsufficientInventory { .. })
        ));
        assert_eq!(hub.total_conserved_inventory(), 2_000);

        // Zero transit delay rejected.
        assert!(matches!(
            hub.dispatch_payload(0, 1, 0, 10, BoundaryPayload::Cargo { units: 50 }),
            Err(ArchipelagoError::InvalidTransitDelay(0))
        ));

        // Valid cargo + emissary dispatch conserves exact total across departure, transit, arrival!
        let em = Emissary {
            emissary_id: 9,
            home_island: 2,
            carried_inventory: 80,
            carried_scrolls: vec![WaveScroll {
                scroll_id: 101,
                author_island: 2,
                topic_id: 3,
                claim_value: 19,
                verified_proof: true,
            }],
            private_memory: vec![7, 11, 13],
        };
        hub.dispatch_payload(0, 1, 3, 25, BoundaryPayload::Cargo { units: 100 })
            .unwrap();
        hub.dispatch_payload(2, 3, 2, 20, BoundaryPayload::Emissary(em))
            .unwrap();
        assert_eq!(hub.total_conserved_inventory(), 2_000);

        for _ in 0..5 {
            hub.step_all_parallel(2).unwrap();
            assert_eq!(hub.total_conserved_inventory(), 2_000);
        }
        assert_eq!(hub.islands[0].public_inventory, 375);
        assert_eq!(hub.islands[1].public_inventory, 600);
        assert_eq!(hub.islands[3].hosted_emissaries.len(), 1);
        assert_eq!(hub.islands[3].hosted_emissaries[0].private_memory, vec![7, 11, 13]);

        // Negative control: duplicate receipt sequence rejected fail-closed!
        let dup = InTransitEnvelope {
            from: 0,
            to: 1,
            seq: 1, // already consumed!
            depart_tick: 0,
            arrive_tick: 5,
            transit_cost: 0,
            payload: BoundaryPayload::Cargo { units: 10 },
        };
        assert!(matches!(
            hub.islands[1].step_local(&[dup]),
            Err(ArchipelagoError::InvalidReceiptSequence {
                from: 0,
                to: 1,
                expected: 2,
                got: 1,
            })
        ));

        // Negative control: misrouted envelope (env.to != self.id) rejected directly in step_local!
        let misrouted = InTransitEnvelope {
            from: 0,
            to: 2, // addressed to island 2, handed to island 1!
            seq: 2,
            depart_tick: 0,
            arrive_tick: 5,
            transit_cost: 0,
            payload: BoundaryPayload::Cargo { units: 10 },
        };
        assert!(matches!(
            hub.islands[1].step_local(&[misrouted]),
            Err(ArchipelagoError::MisroutedEnvelope {
                expected_to: 1,
                got_to: 2,
            })
        ));

        // Negative control: premature/late arrival tick (env.arrive_tick != self.tick) rejected!
        let early = InTransitEnvelope {
            from: 0,
            to: 1,
            seq: 2,
            depart_tick: 0,
            arrive_tick: 6, // island is at tick 5!
            transit_cost: 0,
            payload: BoundaryPayload::Cargo { units: 10 },
        };
        assert!(matches!(
            hub.islands[1].step_local(&[early]),
            Err(ArchipelagoError::InvalidArrivalTick {
                expected_tick: 5,
                got_arrive_tick: 6,
            })
        ));
    }

    #[test]
    fn sheaf_h0_h1_curation_and_1024_island_cow_scaling() {
        let scrolls = vec![
            WaveScroll { scroll_id: 1, author_island: 0, topic_id: 10, claim_value: 314, verified_proof: true },
            WaveScroll { scroll_id: 2, author_island: 1, topic_id: 10, claim_value: 314, verified_proof: true },
            WaveScroll { scroll_id: 3, author_island: 2, topic_id: 20, claim_value: 100, verified_proof: false },
            WaveScroll { scroll_id: 4, author_island: 3, topic_id: 20, claim_value: 105, verified_proof: true },
        ];
        let report = curate_public_sheaf(&scrolls);
        assert_eq!(report.h0_consensus.get(&10), Some(&314));
        assert_eq!(report.h1_obstructions.get(&20).unwrap().len(), 2);
        assert_eq!(report.verified_scroll_count, 3);

        // 1,024-island CoW memory scaling study (§7.5):
        // 64 shared base pages × 256 words (64 KiB base) with 1 private dirty page per island.
        let base = SharedBasePages::new(64, 256, |p, w| (p ^ w) as i32);
        let mut hub = ArchipelagoHub::new(1_024, 1_000, base, |id| vec![id as i64]);
        for i in 0..1_024 {
            hub.islands[i]
                .cow_pages
                .write_word(i % 64, 0, (i as i32) + 1)
                .unwrap();
        }
        let mem = hub.memory_report();
        assert_eq!(mem.num_islands, 1_024);
        // 64 pages total, 1 dirty page per island -> ~50x+ real CoW sharing ratio!
        assert!(
            mem.compression_ratio_x100 >= 3_600,
            "expected >= 36x real CoW memory sharing across 1024 islands, got {}.{:02}x",
            mem.compression_ratio_x100 / 100,
            mem.compression_ratio_x100 % 100
        );
    }
}
