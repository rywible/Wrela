//! Phase 44 (§7.2 / S6): Speculative Parallel-in-Time `Parareal` & Recursive `MGRIT`.
//!
//! Executes speculative time windows concurrently on isolated worker buffers using
//! `std::thread::scope` and commits ONLY a contiguous prefix verified by exact S6
//! structural equality (using 64-bit FNV-1a strictly as a fast rejection filter).
//!
//! Guarantees:
//! - Bit-exact equivalence with serial step-by-step execution regardless of coarse
//!   predictor quality (even corrupted or adversarial predictors converge bit-exact).
//! - Exact preservation of intermediate ordered events, detector continuation state,
//!   and earliest mandatory `FirstStop` triggers (immediately rolling back and
//!   discarding all speculative suffix windows beyond a trigger or boundary change).
//! - Adaptive concurrency backoff: halves active window concurrency `P` toward serial
//!   after 3 consecutive stalled iterations (`< 2` windows committed).
//! - Recursive multi-level `MGRIT` over arbitrary coarse hierarchies (e.g. 16, 256,
//!   4,096, 65,536 ticks).

use crate::fnv1a_64;
use std::fmt;
use std::time::Instant;

/// Canonical byte serialization for deterministic FNV-1a-64 fast rejection filtering.
/// Structural acceptance ALWAYS requires exact `Eq`, never hash equality alone.
pub trait CanonicalBytes {
    fn write_canonical(&self, out: &mut Vec<u8>);

    fn canonical_hash(&self) -> u64 {
        let mut buf = Vec::with_capacity(64);
        self.write_canonical(&mut buf);
        fnv1a_64(&buf)
    }
}

impl CanonicalBytes for u32 {
    #[inline]
    fn write_canonical(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

impl CanonicalBytes for i32 {
    #[inline]
    fn write_canonical(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

impl CanonicalBytes for u64 {
    #[inline]
    fn write_canonical(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

impl CanonicalBytes for i64 {
    #[inline]
    fn write_canonical(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

impl CanonicalBytes for String {
    #[inline]
    fn write_canonical(&self, out: &mut Vec<u8>) {
        (self.len() as u64).write_canonical(out);
        out.extend_from_slice(self.as_bytes());
    }
}

impl CanonicalBytes for Vec<u8> {
    #[inline]
    fn write_canonical(&self, out: &mut Vec<u8>) {
        (self.len() as u64).write_canonical(out);
        out.extend_from_slice(self);
    }
}

impl<T: CanonicalBytes> CanonicalBytes for Vec<T> {
    #[inline]
    fn write_canonical(&self, out: &mut Vec<u8>) {
        (self.len() as u64).write_canonical(out);
        for item in self {
            item.write_canonical(out);
        }
    }
}

impl<A: CanonicalBytes, B: CanonicalBytes> CanonicalBytes for (A, B) {
    #[inline]
    fn write_canonical(&self, out: &mut Vec<u8>) {
        self.0.write_canonical(out);
        self.1.write_canonical(out);
    }
}

/// Reason a mandatory `FirstStop` sealed a cursor (S6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StopKind {
    /// Physical or ledger invariant failed; the candidate state was rejected.
    InvariantFailure(String),
    /// Registered monitor triggered in canonical order; the triggering state was committed.
    MonitorTrigger(Vec<String>),
}

impl CanonicalBytes for StopKind {
    fn write_canonical(&self, out: &mut Vec<u8>) {
        match self {
            Self::InvariantFailure(msg) => {
                out.push(1);
                msg.write_canonical(out);
            }
            Self::MonitorTrigger(reasons) => {
                out.push(2);
                reasons.write_canonical(out);
            }
        }
    }
}

/// Recorded earliest mandatory stop with its exact 1-based tick offset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StopEvent {
    pub tick_offset: u64,
    pub kind: StopKind,
}

impl CanonicalBytes for StopEvent {
    fn write_canonical(&self, out: &mut Vec<u8>) {
        self.tick_offset.write_canonical(out);
        self.kind.write_canonical(out);
    }
}

/// Complete S6 execution cursor matching `WrelaVerify.History.Cursor`.
///
/// Carries the canonical world state, monitor detector continuation state,
/// ordered committed event trace, total committed tick count, auditor attempted
/// step count, and optional `FirstStop` seal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryCursor<S, D, E> {
    pub world: S,
    pub detector: D,
    pub committed_ticks: u64,
    pub attempted_ticks: u64,
    pub committed_events: Vec<E>,
    pub stop: Option<StopEvent>,
}

impl<S, D, E> HistoryCursor<S, D, E> {
    pub fn new(world: S, detector: D) -> Self {
        Self {
            world,
            detector,
            committed_ticks: 0,
            attempted_ticks: 0,
            committed_events: Vec::new(),
            stop: None,
        }
    }

    #[inline]
    pub fn is_sealed(&self) -> bool {
        self.stop.is_some()
    }
}

impl<S: CanonicalBytes, D: CanonicalBytes, E: CanonicalBytes> HistoryCursor<S, D, E> {
    /// Fast 64-bit FNV-1a boundary fingerprint over `(world, detector, committed_ticks,
    /// attempted_ticks, stop)`. Used STRICTLY as a fast rejection filter; acceptance
    /// ALWAYS compares the exact boundary state structurally (`==`).
    pub fn boundary_fingerprint(&self) -> u64 {
        let mut buf = Vec::with_capacity(128);
        self.world.write_canonical(&mut buf);
        self.detector.write_canonical(&mut buf);
        self.committed_ticks.write_canonical(&mut buf);
        self.attempted_ticks.write_canonical(&mut buf);
        match &self.stop {
            None => buf.push(0),
            Some(ev) => {
                buf.push(1);
                ev.write_canonical(&mut buf);
            }
        }
        fnv1a_64(&buf)
    }
}

/// Boundary state used to verify exact continuity between adjacent speculative windows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundaryState<S, D> {
    pub world: S,
    pub detector: D,
    pub committed_ticks: u64,
    pub attempted_ticks: u64,
    pub stop: Option<StopEvent>,
}

impl<S: Clone, D: Clone> BoundaryState<S, D> {
    pub fn from_cursor<E>(c: &HistoryCursor<S, D, E>) -> Self {
        Self {
            world: c.world.clone(),
            detector: c.detector.clone(),
            committed_ticks: c.committed_ticks,
            attempted_ticks: c.attempted_ticks,
            stop: c.stop.clone(),
        }
    }

    pub fn into_fresh_cursor<E>(self) -> HistoryCursor<S, D, E> {
        HistoryCursor {
            world: self.world,
            detector: self.detector,
            committed_ticks: self.committed_ticks,
            attempted_ticks: self.attempted_ticks,
            committed_events: Vec::new(),
            stop: self.stop,
        }
    }
}

impl<S: CanonicalBytes, D: CanonicalBytes> BoundaryState<S, D> {
    pub fn fingerprint(&self) -> u64 {
        let mut buf = Vec::with_capacity(128);
        self.world.write_canonical(&mut buf);
        self.detector.write_canonical(&mut buf);
        self.committed_ticks.write_canonical(&mut buf);
        self.attempted_ticks.write_canonical(&mut buf);
        match &self.stop {
            None => buf.push(0),
            Some(ev) => {
                buf.push(1);
                ev.write_canonical(&mut buf);
            }
        }
        fnv1a_64(&buf)
    }
}

/// Deterministic transition system compatible with S6 `Parareal` and `MGRIT`.
pub trait TimeWarpSystem: Sync {
    type State: Clone + Eq + Send + Sync + CanonicalBytes + fmt::Debug;
    type Detector: Clone + Eq + Send + Sync + CanonicalBytes + fmt::Debug;
    type Input: Clone + Send + Sync;
    type Event: Clone + Eq + Send + Sync + CanonicalBytes + fmt::Debug;

    /// Authoritative single-tick fine transition.
    fn fine_step(&self, state: &Self::State, input: &Self::Input) -> (Self::State, Self::Event);

    /// S6 invariant validator run BEFORE monitor observation; `Some(msg)` rejects
    /// the candidate state and seals the cursor at the previous state.
    fn check_invariant(&self, _before: &Self::State, _after: &Self::State) -> Option<String> {
        None
    }

    /// Deterministic S6 `FirstStop` monitor transducer returning `(next_detector, reasons)`.
    fn observe_monitor(
        &self,
        detector: &Self::Detector,
        _before: &Self::State,
        _after: &Self::State,
        _event: &Self::Event,
    ) -> (Self::Detector, Vec<String>);

    /// Untrusted coarse predictor proposing the boundary `(world, detector)` after `inputs`.
    /// Correctness NEVER depends on this predictor; it may be approximate, stale, or corrupted.
    fn coarse_predict_window(
        &self,
        start_world: &Self::State,
        start_detector: &Self::Detector,
        _inputs: &[Self::Input],
    ) -> (Self::State, Self::Detector) {
        (start_world.clone(), start_detector.clone())
    }
}

/// Exact serial S6 reference execution matching `WrelaVerify.History.advance`.
pub fn run_serial<Sys: TimeWarpSystem>(
    sys: &Sys,
    mut cursor: HistoryCursor<Sys::State, Sys::Detector, Sys::Event>,
    inputs: &[Sys::Input],
) -> HistoryCursor<Sys::State, Sys::Detector, Sys::Event> {
    for input in inputs {
        if cursor.is_sealed() {
            break;
        }
        let (candidate, event) = sys.fine_step(&cursor.world, input);
        cursor.attempted_ticks += 1;
        if let Some(reason) = sys.check_invariant(&cursor.world, &candidate) {
            cursor.stop = Some(StopEvent {
                tick_offset: cursor.attempted_ticks,
                kind: StopKind::InvariantFailure(reason),
            });
            break;
        }
        let (next_det, reasons) =
            sys.observe_monitor(&cursor.detector, &cursor.world, &candidate, &event);
        cursor.world = candidate;
        cursor.detector = next_det;
        cursor.committed_ticks += 1;
        cursor.committed_events.push(event);
        if !reasons.is_empty() {
            cursor.stop = Some(StopEvent {
                tick_offset: cursor.committed_ticks,
                kind: StopKind::MonitorTrigger(reasons),
            });
            break;
        }
    }
    cursor
}

/// Errors returned by `PararealScheduler` / `MgritScheduler`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PararealError {
    InvalidConfig(&'static str),
    ConvergenceLimitExceeded {
        committed_ticks: u64,
        total_ticks: u64,
        iterations: u32,
    },
    VerificationMismatch(String),
}

impl fmt::Display for PararealError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid parareal config: {msg}"),
            Self::ConvergenceLimitExceeded {
                committed_ticks,
                total_ticks,
                iterations,
            } => write!(
                f,
                "parareal failed to converge within {iterations} iterations ({committed_ticks}/{total_ticks} ticks)"
            ),
            Self::VerificationMismatch(msg) => write!(f, "parareal verification mismatch: {msg}"),
        }
    }
}

impl std::error::Error for PararealError {}

/// Configuration for `PararealScheduler`.
#[derive(Clone, Debug)]
pub struct PararealConfig {
    /// Ticks per fine window `W`.
    pub window_size: usize,
    /// Maximum simultaneous speculative windows `P` per batch (e.g. 64..1024).
    pub max_windows: usize,
    /// Maximum Parareal refinement iterations per batch before fallback/error.
    pub max_iterations: u32,
    /// Worker threads for parallel window evaluation.
    pub num_threads: usize,
    /// Halve `P` after 3 consecutive iterations with `< 2` committed windows (§7.2).
    pub adaptive_backoff: bool,
    /// If true, returns an error instead of falling back to serial on `max_iterations`.
    pub disable_serial_fallback: bool,
    /// Falsification hook: forces identical 64-bit hashes on all boundary comparisons
    /// to prove exact structural `Eq` STILL catches mismatches (S6 hash-collision control).
    pub force_hash_collision: bool,
}

impl Default for PararealConfig {
    fn default() -> Self {
        Self {
            window_size: 64,
            max_windows: 64,
            max_iterations: 64,
            num_threads: 4,
            adaptive_backoff: true,
            disable_serial_fallback: false,
            force_hash_collision: false,
        }
    }
}

/// Honest resource and verification accounting for a `Parareal` or `MGRIT` run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PararealMetrics {
    pub committed_ticks: u64,
    pub fine_steps_executed: u64,
    pub coarse_windows_predicted: u64,
    pub speculative_windows_accepted: u64,
    pub speculative_windows_rolled_back: u64,
    pub hash_rejections: u64,
    pub exact_eq_checks: u64,
    pub hash_collisions_caught: u64,
    pub iterations: u32,
    pub backoff_halvings: u32,
    pub early_stop_rollbacks: u32,
    pub serial_fallback_ticks: u64,
    pub wall_time_ns: u64,
}

/// Speculative parallel-in-time `Parareal` scheduler with exact S6 verification.
pub struct PararealScheduler {
    pub config: PararealConfig,
}

impl PararealScheduler {
    pub fn new(config: PararealConfig) -> Result<Self, PararealError> {
        if config.window_size == 0 {
            return Err(PararealError::InvalidConfig("window_size must be > 0"));
        }
        if config.max_windows == 0 {
            return Err(PararealError::InvalidConfig("max_windows must be > 0"));
        }
        if config.num_threads == 0 {
            return Err(PararealError::InvalidConfig("num_threads must be > 0"));
        }
        Ok(Self { config })
    }

    /// Execute `inputs` from `start` with bit-exact S6 guarantees against `run_serial`.
    pub fn run<Sys: TimeWarpSystem>(
        &self,
        sys: &Sys,
        mut cursor: HistoryCursor<Sys::State, Sys::Detector, Sys::Event>,
        inputs: &[Sys::Input],
    ) -> Result<(HistoryCursor<Sys::State, Sys::Detector, Sys::Event>, PararealMetrics), PararealError>
    {
        let t0 = Instant::now();
        let mut metrics = PararealMetrics::default();
        if inputs.is_empty() || cursor.is_sealed() {
            metrics.committed_ticks = cursor.committed_ticks;
            metrics.wall_time_ns = t0.elapsed().as_nanos() as u64;
            return Ok((cursor, metrics));
        }

        let all_windows: Vec<&[Sys::Input]> = inputs.chunks(self.config.window_size).collect();
        let mut next_win = 0usize;
        let mut active_p = self.config.max_windows;
        let mut stalled_iters = 0u32;

        while next_win < all_windows.len() && !cursor.is_sealed() {
            let batch_len = active_p.min(all_windows.len() - next_win);
            let batch = &all_windows[next_win..next_win + batch_len];
            let mut batch_committed = 0usize;
            let mut batch_iters = 0u32;

            // Keep previously verified fine ends for warm-starting predictor on subsequent iters.
            let mut prev_spec_ends: Vec<Option<BoundaryState<Sys::State, Sys::Detector>>> =
                vec![None; batch_len];

            while batch_committed < batch_len && !cursor.is_sealed() {
                if batch_iters >= self.config.max_iterations {
                    if self.config.disable_serial_fallback {
                        return Err(PararealError::ConvergenceLimitExceeded {
                            committed_ticks: cursor.committed_ticks,
                            total_ticks: inputs.len() as u64,
                            iterations: metrics.iterations,
                        });
                    }
                    // Safe S6 serial fallback for the remaining windows in this batch.
                    for win in &batch[batch_committed..] {
                        if cursor.is_sealed() {
                            break;
                        }
                        let before = cursor.attempted_ticks;
                        cursor = run_serial(sys, cursor, win);
                        let stepped = cursor.attempted_ticks - before;
                        metrics.fine_steps_executed += stepped;
                        metrics.serial_fallback_ticks += stepped;
                    }
                    break;
                }

                metrics.iterations += 1;
                batch_iters += 1;
                let rem_count = batch_len - batch_committed;

                // 1. Sequential coarse prediction chain for remaining windows `0..rem_count`.
                // Window 0 ALWAYS starts from the exact verified `cursor`.
                let mut predicted_starts: Vec<BoundaryState<Sys::State, Sys::Detector>> =
                    Vec::with_capacity(rem_count);
                let exact_head = BoundaryState::from_cursor(&cursor);
                predicted_starts.push(exact_head.clone());

                let mut pred_world = exact_head.world.clone();
                let mut pred_det = exact_head.detector.clone();
                let mut pred_ticks = exact_head.committed_ticks;
                let mut pred_attempted = exact_head.attempted_ticks;
                for local_idx in 0..rem_count.saturating_sub(1) {
                    let global_idx = batch_committed + local_idx;
                    let win_inputs = batch[global_idx];
                    // If we already have a warm fine-corrected end from an earlier iteration
                    // whose coarse start changed, prefer coarse propagation from current pred.
                    let _ = &prev_spec_ends[global_idx];
                    let (nw, nd) = sys.coarse_predict_window(&pred_world, &pred_det, win_inputs);
                    metrics.coarse_windows_predicted += 1;
                    pred_world = nw;
                    pred_det = nd;
                    pred_ticks += win_inputs.len() as u64;
                    pred_attempted += win_inputs.len() as u64;
                    predicted_starts.push(BoundaryState {
                        world: pred_world.clone(),
                        detector: pred_det.clone(),
                        committed_ticks: pred_ticks,
                        attempted_ticks: pred_attempted,
                        stop: None,
                    });
                }

                // 2. Concurrent exact fine transitions on isolated worker buffers.
                let rem_windows = &batch[batch_committed..];
                let worker_count = self.config.num_threads.min(rem_count).max(1);
                let chunk_per_thread = (rem_count + worker_count - 1) / worker_count;

                let mut results: Vec<Option<HistoryCursor<Sys::State, Sys::Detector, Sys::Event>>> =
                    (0..rem_count).map(|_| None).collect();

                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(worker_count);
                    for t in 0..worker_count {
                        let lo = t * chunk_per_thread;
                        let hi = ((t + 1) * chunk_per_thread).min(rem_count);
                        if lo >= hi {
                            continue;
                        }
                        let starts_slice = &predicted_starts[lo..hi];
                        let wins_slice = &rem_windows[lo..hi];
                        handles.push(s.spawn(move || {
                            let mut local_out = Vec::with_capacity(hi - lo);
                            for (st, win_in) in starts_slice.iter().zip(wins_slice.iter()) {
                                let fresh = st.clone().into_fresh_cursor();
                                let out = run_serial(sys, fresh, win_in);
                                local_out.push(out);
                            }
                            (lo, local_out)
                        }));
                    }
                    for h in handles {
                        let (lo, local_out) = h.join().expect("parareal worker thread panicked");
                        for (offset, out) in local_out.into_iter().enumerate() {
                            results[lo + offset] = Some(out);
                        }
                    }
                });

                // Account for all executed fine steps (including speculative ones!).
                for (i, res_opt) in results.iter().enumerate() {
                    let res = res_opt.as_ref().unwrap();
                    let start_att = predicted_starts[i].attempted_ticks;
                    metrics.fine_steps_executed += res.attempted_ticks.saturating_sub(start_att);
                    prev_spec_ends[batch_committed + i] = Some(BoundaryState::from_cursor(res));
                }

                // 3. Exact S6 prefix verification, commit, and suffix rollback.
                let mut newly_committed = 0usize;
                for i in 0..rem_count {
                    let spec = results[i].take().unwrap();
                    if i > 0 {
                        let actual_boundary = BoundaryState::from_cursor(&cursor);
                        let cand_boundary = &predicted_starts[i];
                        let actual_hash = if self.config.force_hash_collision {
                            0xDEAD_BEEF_CAFE_BABE
                        } else {
                            actual_boundary.fingerprint()
                        };
                        let cand_hash = if self.config.force_hash_collision {
                            0xDEAD_BEEF_CAFE_BABE
                        } else {
                            cand_boundary.fingerprint()
                        };

                        if actual_hash != cand_hash {
                            metrics.hash_rejections += 1;
                            metrics.speculative_windows_rolled_back += (rem_count - i) as u64;
                            break;
                        }
                        metrics.exact_eq_checks += 1;
                        if actual_boundary != *cand_boundary {
                            // Hash matched (or forced collision) yet exact boundary differed!
                            metrics.hash_collisions_caught += 1;
                            metrics.speculative_windows_rolled_back += (rem_count - i) as u64;
                            break;
                        }
                    }

                    // Exact S6 match (or i == 0 exact head): commit this window!
                    cursor.world = spec.world;
                    cursor.detector = spec.detector;
                    cursor.committed_ticks = spec.committed_ticks;
                    cursor.attempted_ticks = spec.attempted_ticks;
                    cursor.committed_events.extend(spec.committed_events);
                    cursor.stop = spec.stop;

                    newly_committed += 1;
                    if i > 0 {
                        metrics.speculative_windows_accepted += 1;
                    }

                    if cursor.is_sealed() {
                        // FirstStop triggered inside this window: discard ALL subsequent windows!
                        let discarded = rem_count - (i + 1);
                        if discarded > 0 {
                            metrics.early_stop_rollbacks += 1;
                            metrics.speculative_windows_rolled_back += discarded as u64;
                        }
                        break;
                    }
                }

                batch_committed += newly_committed;

                // Adaptive concurrency backoff (§7.2): after 3 stalled iterations (< 2 windows),
                // halve `active_p` toward serial.
                if self.config.adaptive_backoff && !cursor.is_sealed() && batch_committed < batch_len
                {
                    if newly_committed < 2 {
                        stalled_iters += 1;
                        if stalled_iters >= 3 && active_p > 1 {
                            active_p = (active_p / 2).max(1);
                            metrics.backoff_halvings += 1;
                            stalled_iters = 0;
                        }
                    } else {
                        stalled_iters = 0;
                    }
                }
            }

            next_win += batch_len;
        }

        metrics.committed_ticks = cursor.committed_ticks;
        metrics.wall_time_ns = t0.elapsed().as_nanos() as u64;
        Ok((cursor, metrics))
    }
}

/// Configuration for recursive multi-level `MgritScheduler` (§7.2).
#[derive(Clone, Debug)]
pub struct MgritConfig {
    /// Leaf fine block size (e.g. 16 ticks).
    pub leaf_window: usize,
    /// Branching factor per recursive coarse level (e.g. 4 or 16 -> 16, 256, 4096, 65536).
    pub coarsening_factor: usize,
    /// Maximum recursive depth.
    pub max_levels: usize,
    /// Worker threads for concurrent subtree speculation.
    pub num_threads: usize,
    /// Falsification hook: force identical 64-bit hashes to test exact structural verification.
    pub force_hash_collision: bool,
}

impl Default for MgritConfig {
    fn default() -> Self {
        Self {
            leaf_window: 16,
            coarsening_factor: 4,
            max_levels: 4,
            num_threads: 4,
            force_hash_collision: false,
        }
    }
}

/// Recursive multi-level `MGRIT` scheduler matching `WrelaVerify.TimeWarpCert.mgritEval`.
pub struct MgritScheduler {
    pub config: MgritConfig,
}

impl MgritScheduler {
    pub fn new(config: MgritConfig) -> Result<Self, PararealError> {
        if config.leaf_window == 0 || config.coarsening_factor < 2 || config.num_threads == 0 {
            return Err(PararealError::InvalidConfig(
                "mgrit requires leaf_window > 0, coarsening_factor >= 2, num_threads > 0",
            ));
        }
        Ok(Self { config })
    }

    pub fn run<Sys: TimeWarpSystem>(
        &self,
        sys: &Sys,
        cursor: HistoryCursor<Sys::State, Sys::Detector, Sys::Event>,
        inputs: &[Sys::Input],
    ) -> Result<(HistoryCursor<Sys::State, Sys::Detector, Sys::Event>, PararealMetrics), PararealError>
    {
        let t0 = Instant::now();
        let mut metrics = PararealMetrics::default();
        let out = self.eval_level(sys, cursor, inputs, self.config.max_levels, &mut metrics);
        metrics.committed_ticks = out.committed_ticks;
        metrics.wall_time_ns = t0.elapsed().as_nanos() as u64;
        Ok((out, metrics))
    }

    fn eval_level<Sys: TimeWarpSystem>(
        &self,
        sys: &Sys,
        mut cursor: HistoryCursor<Sys::State, Sys::Detector, Sys::Event>,
        inputs: &[Sys::Input],
        level: usize,
        metrics: &mut PararealMetrics,
    ) -> HistoryCursor<Sys::State, Sys::Detector, Sys::Event> {
        if inputs.is_empty() || cursor.is_sealed() {
            return cursor;
        }
        if level == 0 || inputs.len() <= self.config.leaf_window {
            let before = cursor.attempted_ticks;
            let out = run_serial(sys, cursor, inputs);
            metrics.fine_steps_executed += out.attempted_ticks - before;
            return out;
        }

        // Partition into `coarsening_factor` child intervals (or fewer if short).
        let child_len =
            ((inputs.len() + self.config.coarsening_factor - 1) / self.config.coarsening_factor)
                .max(self.config.leaf_window);
        let children: Vec<&[Sys::Input]> = inputs.chunks(child_len).collect();
        if children.len() <= 1 {
            return self.eval_level(sys, cursor, inputs, level - 1, metrics);
        }

        // Predict coarse boundaries across the child subtrees.
        let mut pred_starts: Vec<BoundaryState<Sys::State, Sys::Detector>> =
            Vec::with_capacity(children.len());
        let head = BoundaryState::from_cursor(&cursor);
        pred_starts.push(head.clone());

        let mut pw = head.world;
        let mut pd = head.detector;
        let mut pt = head.committed_ticks;
        let mut pa = head.attempted_ticks;
        for child_in in &children[..children.len() - 1] {
            let (nw, nd) = sys.coarse_predict_window(&pw, &pd, child_in);
            metrics.coarse_windows_predicted += 1;
            pw = nw;
            pd = nd;
            pt += child_in.len() as u64;
            pa += child_in.len() as u64;
            pred_starts.push(BoundaryState {
                world: pw.clone(),
                detector: pd.clone(),
                committed_ticks: pt,
                attempted_ticks: pa,
                stop: None,
            });
        }

        // Evaluate child subtrees concurrently on top level (avoid thread explosion on inner levels).
        let use_parallel = level == self.config.max_levels && self.config.num_threads > 1;
        let mut child_outputs: Vec<(HistoryCursor<Sys::State, Sys::Detector, Sys::Event>, PararealMetrics)> =
            Vec::with_capacity(children.len());

        if use_parallel {
            let mut slots: Vec<
                Option<(HistoryCursor<Sys::State, Sys::Detector, Sys::Event>, PararealMetrics)>,
            > = (0..children.len()).map(|_| None).collect();
            let workers = self.config.num_threads.min(children.len());
            let per_worker = (children.len() + workers - 1) / workers;
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers);
                for t in 0..workers {
                    let lo = t * per_worker;
                    let hi = ((t + 1) * per_worker).min(children.len());
                    if lo >= hi {
                        continue;
                    }
                    let ps = &pred_starts[lo..hi];
                    let ch = &children[lo..hi];
                    handles.push(s.spawn(move || {
                        let mut out_vec = Vec::with_capacity(hi - lo);
                        for (st, cin) in ps.iter().zip(ch.iter()) {
                            let mut sub_m = PararealMetrics::default();
                            let fresh = st.clone().into_fresh_cursor();
                            let r = self.eval_level(sys, fresh, cin, level - 1, &mut sub_m);
                            out_vec.push((r, sub_m));
                        }
                        (lo, out_vec)
                    }));
                }
                for h in handles {
                    let (lo, out_vec) = h.join().expect("mgrit worker panicked");
                    for (off, item) in out_vec.into_iter().enumerate() {
                        slots[lo + off] = Some(item);
                    }
                }
            });
            for slot in slots {
                child_outputs.push(slot.unwrap());
            }
        } else {
            for (st, cin) in pred_starts.iter().zip(children.iter()) {
                let mut sub_m = PararealMetrics::default();
                let fresh = st.clone().into_fresh_cursor();
                let r = self.eval_level(sys, fresh, cin, level - 1, &mut sub_m);
                child_outputs.push((r, sub_m));
            }
        }

        // Accumulate child metrics.
        for (_, sub_m) in &child_outputs {
            metrics.fine_steps_executed += sub_m.fine_steps_executed;
            metrics.coarse_windows_predicted += sub_m.coarse_windows_predicted;
            metrics.speculative_windows_accepted += sub_m.speculative_windows_accepted;
            metrics.speculative_windows_rolled_back += sub_m.speculative_windows_rolled_back;
            metrics.hash_rejections += sub_m.hash_rejections;
            metrics.exact_eq_checks += sub_m.exact_eq_checks;
            metrics.hash_collisions_caught += sub_m.hash_collisions_caught;
            metrics.early_stop_rollbacks += sub_m.early_stop_rollbacks;
        }

        // Exact S6 verification & commit across child boundaries; rollback and
        // recursively refine on mismatch or discard suffix on FirstStop!
        for (i, (spec, _)) in child_outputs.into_iter().enumerate() {
            if cursor.is_sealed() {
                metrics.early_stop_rollbacks += 1;
                metrics.speculative_windows_rolled_back += (children.len() - i) as u64;
                break;
            }
            if i == 0 {
                cursor.world = spec.world;
                cursor.detector = spec.detector;
                cursor.committed_ticks = spec.committed_ticks;
                cursor.attempted_ticks = spec.attempted_ticks;
                cursor.committed_events.extend(spec.committed_events);
                cursor.stop = spec.stop;
                continue;
            }

            let actual_b = BoundaryState::from_cursor(&cursor);
            let cand_b = &pred_starts[i];
            let actual_h = if self.config.force_hash_collision {
                0xCAFE_BABE_1234_5678
            } else {
                actual_b.fingerprint()
            };
            let cand_h = if self.config.force_hash_collision {
                0xCAFE_BABE_1234_5678
            } else {
                cand_b.fingerprint()
            };

            let matched = if actual_h != cand_h {
                metrics.hash_rejections += 1;
                false
            } else {
                metrics.exact_eq_checks += 1;
                if actual_b == *cand_b {
                    true
                } else {
                    metrics.hash_collisions_caught += 1;
                    false
                }
            };

            if matched {
                metrics.speculative_windows_accepted += 1;
                cursor.world = spec.world;
                cursor.detector = spec.detector;
                cursor.committed_ticks = spec.committed_ticks;
                cursor.attempted_ticks = spec.attempted_ticks;
                cursor.committed_events.extend(spec.committed_events);
                cursor.stop = spec.stop;
            } else {
                // Rollback this child and re-evaluate recursively from the exact verified boundary!
                metrics.speculative_windows_rolled_back += 1;
                let fresh = BoundaryState::from_cursor(&cursor).into_fresh_cursor();
                let repaired = self.eval_level(sys, fresh, children[i], level - 1, metrics);
                cursor.world = repaired.world;
                cursor.detector = repaired.detector;
                cursor.committed_ticks = repaired.committed_ticks;
                cursor.attempted_ticks = repaired.attempted_ticks;
                cursor.committed_events.extend(repaired.committed_events);
                cursor.stop = repaired.stop;
            }
        }

        cursor
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic physical oscillator + conserved ledger + FirstStop spike monitor.
    struct TestSystem {
        corrupt_predictor: bool,
        stop_threshold: i64,
        invariant_ceiling: i64,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct TestState {
        pos: i64,
        vel: i64,
        energy: i64,
    }

    impl CanonicalBytes for TestState {
        fn write_canonical(&self, out: &mut Vec<u8>) {
            self.pos.write_canonical(out);
            self.vel.write_canonical(out);
            self.energy.write_canonical(out);
        }
    }

    impl TimeWarpSystem for TestSystem {
        type State = TestState;
        type Detector = u64; // consecutive-tick counter
        type Input = i64;
        type Event = i64;

        fn fine_step(&self, s: &TestState, &inp: &i64) -> (TestState, i64) {
            let next_vel = s.vel + inp;
            let next_pos = s.pos + next_vel;
            let next_energy = s.energy + inp.abs();
            (
                TestState {
                    pos: next_pos,
                    vel: next_vel,
                    energy: next_energy,
                },
                next_pos ^ next_vel,
            )
        }

        fn check_invariant(&self, _before: &TestState, after: &TestState) -> Option<String> {
            if after.energy > self.invariant_ceiling {
                Some("energy_ceiling".to_string())
            } else {
                None
            }
        }

        fn observe_monitor(
            &self,
            &det: &u64,
            _before: &TestState,
            after: &TestState,
            _event: &i64,
        ) -> (u64, Vec<String>) {
            let next_det = if after.pos >= self.stop_threshold {
                det + 1
            } else {
                0
            };
            let reasons = if next_det >= 2 {
                vec!["sustained_threshold".to_string()]
            } else {
                vec![]
            };
            (next_det, reasons)
        }

        fn coarse_predict_window(
            &self,
            start_world: &TestState,
            start_det: &u64,
            inputs: &[i64],
        ) -> (TestState, u64) {
            if self.corrupt_predictor {
                // Deliberately adversarial garbage predictor!
                return (
                    TestState {
                        pos: start_world.pos.wrapping_add(777_777),
                        vel: -999,
                        energy: 42,
                    },
                    start_det.wrapping_add(13),
                );
            }
            // Exact coarse predictor for constant-input / predictable windows.
            let mut w = start_world.clone();
            let mut d = *start_det;
            for &inp in inputs {
                let (nw, ev) = self.fine_step(&w, &inp);
                let (nd, _) = self.observe_monitor(&d, &w, &nw, &ev);
                w = nw;
                d = nd;
            }
            (w, d)
        }
    }

    #[test]
    fn parareal_corrupted_predictor_still_converges_bit_exact() {
        let sys = TestSystem {
            corrupt_predictor: true,
            stop_threshold: 100_000,
            invariant_ceiling: 1_000_000,
        };
        let inputs: Vec<i64> = (0..128).map(|i| (i % 5) as i64 - 2).collect();
        let start = HistoryCursor::new(
            TestState {
                pos: 10,
                vel: 1,
                energy: 0,
            },
            0,
        );
        let serial = run_serial(&sys, start.clone(), &inputs);

        let sched = PararealScheduler::new(PararealConfig {
            window_size: 16,
            max_windows: 8,
            max_iterations: 16,
            num_threads: 4,
            adaptive_backoff: true,
            disable_serial_fallback: true,
            force_hash_collision: false,
        })
        .unwrap();
        let (par, metrics) = sched.run(&sys, start, &inputs).unwrap();

        assert_eq!(par, serial);
        assert_eq!(metrics.committed_ticks, 128);
        assert!(metrics.hash_rejections > 0);
        assert!(metrics.speculative_windows_rolled_back > 0);
        assert!(metrics.backoff_halvings > 0);
    }

    #[test]
    fn parareal_forced_hash_collision_rejected_by_exact_eq() {
        let sys = TestSystem {
            corrupt_predictor: true,
            stop_threshold: 100_000,
            invariant_ceiling: 1_000_000,
        };
        let inputs: Vec<i64> = (0..64).map(|i| (i % 3) as i64).collect();
        let start = HistoryCursor::new(
            TestState {
                pos: 0,
                vel: 0,
                energy: 0,
            },
            0,
        );
        let serial = run_serial(&sys, start.clone(), &inputs);

        let sched = PararealScheduler::new(PararealConfig {
            window_size: 16,
            max_windows: 4,
            max_iterations: 8,
            num_threads: 2,
            adaptive_backoff: false,
            disable_serial_fallback: true,
            force_hash_collision: true,
        })
        .unwrap();
        let (par, metrics) = sched.run(&sys, start, &inputs).unwrap();

        assert_eq!(par, serial);
        assert_eq!(metrics.hash_rejections, 0);
        assert!(
            metrics.hash_collisions_caught > 0,
            "forced hash collisions must be caught by exact structural Eq"
        );
    }

    #[test]
    fn parareal_early_stop_rolls_back_speculative_suffix() {
        let sys = TestSystem {
            corrupt_predictor: false,
            stop_threshold: 25,
            invariant_ceiling: 1_000_000,
        };
        let inputs: Vec<i64> = vec![1; 128];
        let start = HistoryCursor::new(
            TestState {
                pos: 0,
                vel: 0,
                energy: 0,
            },
            0,
        );
        let serial = run_serial(&sys, start.clone(), &inputs);
        assert!(serial.is_sealed());
        assert!(serial.committed_ticks < 128);

        let sched = PararealScheduler::new(PararealConfig {
            window_size: 16,
            max_windows: 8,
            max_iterations: 8,
            num_threads: 4,
            adaptive_backoff: true,
            disable_serial_fallback: true,
            force_hash_collision: false,
        })
        .unwrap();
        let (par, metrics) = sched.run(&sys, start, &inputs).unwrap();

        assert_eq!(par, serial);
        assert!(
            metrics.early_stop_rollbacks > 0,
            "must discard speculative suffix after FirstStop"
        );
        assert!(metrics.speculative_windows_rolled_back > 0);
    }

    #[test]
    fn mgrit_multilevel_bit_exact_with_corrupt_and_early_stop() {
        let sys = TestSystem {
            corrupt_predictor: true,
            stop_threshold: 500,
            invariant_ceiling: 10_000,
        };
        let inputs: Vec<i64> = (0..256).map(|i| if i % 7 == 0 { 2 } else { 0 }).collect();
        let start = HistoryCursor::new(
            TestState {
                pos: 0,
                vel: 1,
                energy: 0,
            },
            0,
        );
        let serial = run_serial(&sys, start.clone(), &inputs);
        assert!(serial.is_sealed());

        let mgrit = MgritScheduler::new(MgritConfig {
            leaf_window: 8,
            coarsening_factor: 4,
            max_levels: 3,
            num_threads: 4,
            force_hash_collision: true,
        })
        .unwrap();
        let (out, metrics) = mgrit.run(&sys, start, &inputs).unwrap();

        assert_eq!(out, serial);
        assert!(metrics.hash_collisions_caught > 0);
        assert!(metrics.early_stop_rollbacks > 0);
    }

    #[test]
    fn negative_mutation_missing_rollback_and_endpoint_only_divergence_caught() {
        // 1. Missing rollback mutation: committing a speculative suffix window from a stale
        //    coarse boundary diverges from serial, whereas Parareal catches & rolls it back.
        let sys = TestSystem {
            corrupt_predictor: true,
            stop_threshold: 100_000,
            invariant_ceiling: 1_000_000,
        };
        let inputs = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let start = HistoryCursor::new(
            TestState {
                pos: 0,
                vel: 0,
                energy: 0,
            },
            0,
        );
        let serial = run_serial(&sys, start.clone(), &inputs);
        let w0 = run_serial(&sys, start.clone(), &inputs[..4]);
        let (stale_w, stale_d) = sys.coarse_predict_window(&start.world, &start.detector, &inputs[..4]);
        let mut stale_cursor = HistoryCursor::new(stale_w.clone(), stale_d);
        stale_cursor.committed_ticks = 4;
        stale_cursor.attempted_ticks = 4;
        let naive_no_rollback = run_serial(&sys, stale_cursor, &inputs[4..]);
        assert_ne!(
            naive_no_rollback.world, serial.world,
            "missing rollback must visibly diverge from serial"
        );
        assert_ne!(w0.world, stale_w);

        let sched = PararealScheduler::new(PararealConfig {
            window_size: 4,
            max_windows: 2,
            max_iterations: 4,
            num_threads: 2,
            adaptive_backoff: false,
            disable_serial_fallback: true,
            force_hash_collision: false,
        })
        .unwrap();
        let (verified, _) = sched.run(&sys, start.clone(), &inputs).unwrap();
        assert_eq!(verified, serial);

        // 2. Endpoint-same, intermediate-event/FirstStop-different negative control:
        //    Two trajectories reach identical final `(pos, vel)` if FirstStop is ignored,
        //    but an intermediate spike seals trajectory A while trajectory B stays unsealed.
        let stop_sys = TestSystem {
            corrupt_predictor: false,
            stop_threshold: 10,
            invariant_ceiling: 1_000_000,
        };
        let spike_inputs = vec![10, 0, -20, 10];
        let calm_inputs = vec![1, 1, -2, 0];
        let c_spike = run_serial(&stop_sys, start.clone(), &spike_inputs);
        let c_calm = run_serial(&stop_sys, start.clone(), &calm_inputs);
        assert!(c_spike.is_sealed());
        assert!(!c_calm.is_sealed());
        let (p_spike, _) = sched.run(&stop_sys, start, &spike_inputs).unwrap();
        assert_eq!(p_spike, c_spike);
        assert_ne!(p_spike.committed_events, c_calm.committed_events);
    }
}
