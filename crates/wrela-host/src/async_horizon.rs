//! **QUARANTINED AC8 ANALYTICAL MICRO-SIMULATOR (Rule #214 / #220)**:
//! This module is a quarantined 64-tile Rust analytical micro-simulator built strictly to
//! measure R9 causal-horizon lookahead and low-cadence plasticity DRAM bounds pending
//! graduation onto real compiled `.Wrela` tile-horizon execution + `wrela-gpu::mind_gpu`.
//! Do NOT treat this standalone loop as a production `.Wrela` world or an AC8 completion claim;
//! for production Phase 44 execution on real compiled `.Wrela` cartridges see
//! `wrela_cli::spatial_runtime`.
//!
//! Phase 44 / AC8 Next Decisive Experiment (#196):
//! 1. **Sufficient Cross-Tile Event-Horizon Bounds (`AsyncHorizonExecutor`)**:
//!    Eliminates lockstep global window barriers and speculative cross-tile rollbacks by
//!    computing a mathematically sound per-tile lower bound `safe_emit_lb(u)` on each
//!    upstream tile's earliest possible cross-tile emission (`PKT_WATER_SPILLOVER` or
//!    `PKT_ACOUSTIC_SIGNAL`) from its committed state + known inbox + external forcing,
//!    propagating monotone causal horizons `H[0..N]` around the tile graph, and stepping
//!    every tile asynchronously in tile-local SRAM up to its own guaranteed-safe `H[i]`.
//! 2. **Low-Cadence Amortized Plasticity + In-SRAM Sufficient Summary Projection
//!    (`AsyncBlockPlasticityExecutor`)**:
//!    Keeps off-chip slow-weight slabs (`4 KiB..64 KiB` per learner) completely out of
//!    per-tick DRAM by accumulating exact associative `i64` eligibility×error sufficient
//!    statistics strictly in tile-local SRAM (`896 B <= 16,384 B`) and consolidating
//!    off-chip weights once every `P` ticks — reducing off-chip weight DRAM below
//!    `32 B/learner/tick` (`16 B/learner/t` at `P=512`, `8 B/learner/t` at `P=1024`)
//!    with 100% bit-exact parity against serial execution of the same `P`-cadence contract.

use crate::fnv1a_64;
use crate::fused_window::{
    record_packet_bytes, record_stop_bytes, step_single_tile, ActuatorCommand, CrossTilePacket,
    DramTrafficStats, FirstBottleneck, FirstStopEvent, LearnerState, LoopParams, LoopRunOutput,
    MandatoryStopKind, SensoryPacket48, SystemState, TickForcing, TileState, WindowExecStats,
    ACT_EMIT_SIGNAL, ACT_FIRE_KILN, ACT_HARVEST, ACT_IRRIGATE, ACT_REST,
    PER_TILE_FUSED_SRAM_BYTES, PKT_ACOUSTIC_SIGNAL, PKT_WATER_SPILLOVER,
    R9_60S_BUDGET_BYTES_PER_TICK, R9_BLACKWELL_BW_BYTES_PER_SEC, R9_CENTURY_TICKS,
    TILE_SRAM_BUDGET_BYTES,
};
use std::collections::BTreeMap;
use std::fmt;
use std::mem::size_of;
use std::time::Instant;

/// Number of off-chip `i16` slow weights per learner (`2,048 * 2 B = 4,096 B` per learner).
pub const SLOW_WEIGHT_LANES: usize = 2_048;
/// Number of active basis channels projected into tile-local SRAM.
pub const SRAM_BASIS_CHANNELS: usize = 32;
/// Slow weights per projected basis channel (`2048 / 32 = 64`).
pub const SLOW_WEIGHTS_PER_CHANNEL: usize = SLOW_WEIGHT_LANES / SRAM_BASIS_CHANNELS;

/// Exact 320-byte in-SRAM sufficient summary state for low-cadence amortized plasticity.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SramPlasticitySummary {
    /// Compact low-rank projection of the off-chip slow-weight slab (refreshed every `P` ticks).
    pub projected_basis: [i16; SRAM_BASIS_CHANNELS],
    /// Exact associative `i64` eligibility×TD-error sufficient statistics accumulated in SRAM.
    pub sufficient_grad_acc: [i64; SRAM_BASIS_CHANNELS],
}

const _: () = assert!(size_of::<SramPlasticitySummary>() == 320);

/// Total per-tile SRAM footprint including the 320-byte sufficient summary projection.
pub const PER_TILE_ASYNC_SUMMARY_SRAM_BYTES: usize =
    PER_TILE_FUSED_SRAM_BYTES + size_of::<SramPlasticitySummary>();

const _: () = assert!(PER_TILE_ASYNC_SUMMARY_SRAM_BYTES <= TILE_SRAM_BUDGET_BYTES);

/// Configuration for `AsyncHorizonExecutor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AsyncHorizonConfig {
    /// Epoch length `E` between global checkpoint / `FirstStop` sync barriers (e.g. `1024`, `2048`, `4096`).
    pub epoch_len: usize,
    /// Maximum local SRAM burst length per async wave inside an epoch.
    pub max_local_burst: usize,
    /// Worker threads (`1` single-threaded, `2..=8` via `std::thread::scope`).
    pub num_threads: usize,
    /// Optional off-chip weight bytes streamed per learner per sensor update.
    pub extra_offchip_weight_bytes_per_learner: u64,
    /// Negative-control fault injection: bypass sound `safe_emit_lb` bound (MUST diverge on coupled regimes!).
    pub inject_unsafe_horizon_overestimate_bug: bool,
}

impl Default for AsyncHorizonConfig {
    fn default() -> Self {
        Self {
            epoch_len: 2_048,
            max_local_burst: 2_048,
            num_threads: 4,
            extra_offchip_weight_bytes_per_learner: 0,
            inject_unsafe_horizon_overestimate_bug: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AsyncHorizonError {
    ZeroEpochLength,
    ZeroBurstLength,
    ZeroThreads,
    ZeroPlasticityBlock,
    TileCountMismatch { state: usize, params: usize },
}

impl fmt::Display for AsyncHorizonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroEpochLength => write!(f, "epoch_len must be >= 1"),
            Self::ZeroBurstLength => write!(f, "max_local_burst must be >= 1"),
            Self::ZeroThreads => write!(f, "num_threads must be >= 1"),
            Self::ZeroPlasticityBlock => write!(f, "plasticity_block_p must be >= 1"),
            Self::TileCountMismatch { state, params } => {
                write!(f, "state tile count {state} != params.num_tiles {params}")
            }
        }
    }
}

/// Detailed execution telemetry separating global lockstep epoch barriers from local async waves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AsyncHorizonTelemetry {
    pub epoch_len_configured: usize,
    pub num_threads: usize,
    pub global_epoch_barriers: u64,
    pub local_async_waves: u64,
    pub total_tile_bursts_launched: u64,
    pub cross_tile_rollbacks: u64,
    pub first_stop_tile_rollbacks: u64,
    pub committed_tile_ticks: u64,
    pub wasted_tile_ticks: u64,
    pub horizon_lookahead_scans: u64,
    pub wall_time_us: u64,
    pub dram: DramTrafficStats,
}

impl AsyncHorizonTelemetry {
    pub fn mean_local_tile_burst(&self) -> f64 {
        if self.total_tile_bursts_launched == 0 {
            0.0
        } else {
            (self.committed_tile_ticks as f64) / (self.total_tile_bursts_launched as f64)
        }
    }

    pub fn effective_global_epoch_ticks(&self, committed_ticks: u64) -> f64 {
        if self.global_epoch_barriers == 0 {
            0.0
        } else {
            (committed_ticks as f64) / (self.global_epoch_barriers as f64)
        }
    }

    pub fn wasted_fraction(&self) -> f64 {
        let total = self.committed_tile_ticks + self.wasted_tile_ticks;
        if total == 0 {
            0.0
        } else {
            (self.wasted_tile_ticks as f64) / (total as f64)
        }
    }
}

/// Analytical R9 ceiling report for asynchronous causal-horizon stepping.
#[derive(Clone, Copy, Debug)]
pub struct AsyncR9Report {
    pub effective_dram_bytes_per_tick: f64,
    pub offchip_weight_bytes_per_learner_per_tick: f64,
    pub r9_60s_bw_ratio: f64,
    pub bw_floor_seconds_century: f64,
    pub global_barrier_floor_s_at_1us: f64,
    pub global_barrier_floor_s_at_10us: f64,
    pub local_wave_floor_s_at_100ns: f64,
    pub mean_local_tile_burst: f64,
    pub wasted_fraction: f64,
    pub meets_60s_bw_ceiling: bool,
    pub meets_60s_joint_at_1us_global_100ns_local: bool,
    pub first_bottleneck: FirstBottleneck,
}

pub fn analyze_async_r9(
    committed_ticks: u64,
    num_tiles: usize,
    tel: &AsyncHorizonTelemetry,
) -> AsyncR9Report {
    let ticks = committed_ticks.max(1) as f64;
    let eff_bpt = (tel.dram.total_dram_bytes() as f64) / ticks;
    let offchip_per_learner =
        (tel.dram.offchip_weight_stream_bytes as f64) / (ticks * (num_tiles.max(1) as f64));
    let r9_ratio = eff_bpt / R9_60S_BUDGET_BYTES_PER_TICK;
    let bw_floor_s = (eff_bpt * (R9_CENTURY_TICKS as f64)) / R9_BLACKWELL_BW_BYTES_PER_SEC;
    let global_bar_per_tick = (tel.global_epoch_barriers as f64) / ticks;
    let local_wave_per_tick = (tel.local_async_waves as f64) / ticks;
    let global_1us = global_bar_per_tick * (R9_CENTURY_TICKS as f64) * 1e-6;
    let global_10us = global_bar_per_tick * (R9_CENTURY_TICKS as f64) * 10e-6;
    // Honest local on-chip/mailbox wave coordination floor (~100 ns per async wave on GPU/SRAM)
    let local_100ns = local_wave_per_tick * (R9_CENTURY_TICKS as f64) * 0.1e-6;
    let wasted = tel.wasted_fraction();
    let meets_bw = eff_bpt < R9_60S_BUDGET_BYTES_PER_TICK;
    let meets_joint = bw_floor_s.max(global_1us).max(local_100ns) < 60.0;

    let first_bottleneck = if !meets_bw {
        let weight_bpt = (tel.dram.offchip_weight_stream_bytes as f64) / ticks;
        let forcing_bpt = (tel.dram.external_forcing_bytes as f64) / ticks;
        if weight_bpt >= R9_60S_BUDGET_BYTES_PER_TICK {
            FirstBottleneck::OffChipWeightStreamingDram
        } else if tel.dram.rollback_bytes > 0 && wasted >= 0.25 {
            FirstBottleneck::RollbackAmplifiedOverhead
        } else if forcing_bpt >= R9_60S_BUDGET_BYTES_PER_TICK {
            FirstBottleneck::ExternalForcingInputFloor
        } else {
            FirstBottleneck::TileAndLearnerStateDram
        }
    } else if global_1us >= 60.0 || local_100ns >= 60.0 {
        FirstBottleneck::SerialBarrierLatency
    } else {
        FirstBottleneck::WithinBwAndBarrierFloorComputeBound
    };

    AsyncR9Report {
        effective_dram_bytes_per_tick: eff_bpt,
        offchip_weight_bytes_per_learner_per_tick: offchip_per_learner,
        r9_60s_bw_ratio: r9_ratio,
        bw_floor_seconds_century: bw_floor_s,
        global_barrier_floor_s_at_1us: global_1us,
        global_barrier_floor_s_at_10us: global_10us,
        local_wave_floor_s_at_100ns: local_100ns,
        mean_local_tile_burst: tel.mean_local_tile_burst(),
        wasted_fraction: wasted,
        meets_60s_bw_ceiling: meets_bw,
        meets_60s_joint_at_1us_global_100ns_local: meets_joint,
        first_bottleneck,
    }
}

/// Sound mathematical lower bound on the earliest tick `t in [start_tick, end_tick)` at which
/// `tile` can possibly emit ANY cross-tile packet (`PKT_WATER_SPILLOVER` or `PKT_ACOUSTIC_SIGNAL`),
/// given `tile`'s committed state at `start_tick`, `forcings`, and ONLY the already-known packets
/// in `inbox`.
///
/// Soundness proof:
/// - `canal_water` only increases from `max(0, rain_in) + max(0, incoming_water)`; seepage and
///   irrigation only decrease it. Hence `c_upper(t) >= actual_canal_water(t)` on every tick `t`.
/// - `hazard_level` only increases from `thermal_shock + max(0, incoming_signal/4) + (rain>40 ? 3 : 0)`;
///   moisture cooling `>= 0` only decreases it, and clamping to `[0, 10_000]` is monotone.
///   Hence `h_upper(t) >= actual_hazard_level(t)` on every tick `t`.
/// - Therefore, if `c_upper(t) <= spillover_threshold` AND (`!enable_acoustic_signals` OR
///   `t % sensor_cadence != 0` OR `h_upper(t) < acoustic_alert_threshold`), emitting any packet
///   at tick `t` is mathematically impossible.
#[inline]
pub fn sound_earliest_emit_tick(
    tile: &TileState,
    start_tick: u64,
    end_tick: u64,
    base_tick: u64,
    forcings: &[TickForcing],
    inbox: &BTreeMap<u64, (i32, i32)>,
    params: &LoopParams,
) -> u64 {
    let tid = tile.tile_id as usize;
    let cadence = params.sensor_cadence.max(1);
    let mut c_upper = tile.canal_water;
    let mut h_upper = tile.hazard_level as i64;

    for t in start_tick..end_tick {
        let (rain_in, _solar, thermal, _ext_stop) =
            forcings[(t - base_tick) as usize].tile_input(tid);
        let (in_w, in_s) = inbox.get(&t).copied().unwrap_or((0, 0));
        let rain_clamped = rain_in.max(0) as i64;

        c_upper = c_upper
            .saturating_add(rain_clamped)
            .saturating_add((in_w as i64).max(0));
        if c_upper > params.spillover_threshold {
            return t;
        }

        let rain_bonus = if rain_clamped > 40 { 3i64 } else { 0i64 };
        let sig_term = ((in_s as i64) / 4).max(0);
        h_upper = (h_upper + (thermal as i64) + sig_term + rain_bonus).clamp(0, 10_000);
        if params.enable_acoustic_signals
            && (t % cadence == 0)
            && h_upper >= (params.acoustic_alert_threshold as i64)
        {
            return t;
        }
    }
    end_tick
}

/// Output of `AsyncHorizonExecutor::run` (identical verifiable state/event contract as `LoopRunOutput`
/// plus detailed async telemetry).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsyncRunOutput {
    pub loop_out: LoopRunOutput,
    pub telemetry: AsyncHorizonTelemetry,
}

struct AsyncTileWaveOut {
    tile: TileState,
    learner: LearnerState,
    end_tick: u64,
    rain_added: i64,
    sensor_runs: u64,
    earliest_plasticity_tick: Option<u64>,
    emitted: Vec<(u64, CrossTilePacket)>,
    stop: Option<FirstStopEvent>,
}

fn run_async_tile_wave(
    mut tile: TileState,
    mut learner: LearnerState,
    start_tick: u64,
    target_end_tick: u64,
    base_tick: u64,
    forcings: &[TickForcing],
    inbox: &BTreeMap<u64, (i32, i32)>,
    params: &LoopParams,
) -> AsyncTileWaveOut {
    let tid = tile.tile_id as usize;
    let mut rain_added = 0i64;
    let mut sensor_runs = 0u64;
    let mut earliest_plasticity_tick = None;
    let mut emitted = Vec::new();
    let mut stop = None;
    let mut cur = start_tick;

    while cur < target_end_tick {
        let (in_w, in_s) = inbox.get(&cur).copied().unwrap_or((0, 0));
        let (rain_in, solar, thermal, ext_stop) =
            forcings[(cur - base_tick) as usize].tile_input(tid);
        let out = step_single_tile(
            &mut tile,
            &mut learner,
            cur,
            rain_in,
            solar,
            thermal,
            ext_stop,
            in_w,
            in_s,
            params,
        );
        rain_added += out.rain_added;
        if out.sensor_ran {
            sensor_runs += 1;
            if earliest_plasticity_tick.is_none() {
                earliest_plasticity_tick = Some(cur);
            }
        }
        for pkt in out.emitted_packets {
            emitted.push((cur, pkt));
        }
        let finished_tick = cur;
        cur += 1;
        if let Some(kind) = out.stop {
            stop = Some(FirstStopEvent {
                tick: finished_tick,
                tile_id: tile.tile_id as u16,
                kind,
            });
            break;
        }
    }

    AsyncTileWaveOut {
        tile,
        learner,
        end_tick: cur,
        rain_added,
        sensor_runs,
        earliest_plasticity_tick,
        emitted,
        stop,
    }
}

/// Per-tile asynchronous causal-horizon executor with sound monotone lookahead.
pub struct AsyncHorizonExecutor {
    pub config: AsyncHorizonConfig,
}

impl AsyncHorizonExecutor {
    pub fn new(config: AsyncHorizonConfig) -> Result<Self, AsyncHorizonError> {
        if config.epoch_len == 0 {
            return Err(AsyncHorizonError::ZeroEpochLength);
        }
        if config.max_local_burst == 0 {
            return Err(AsyncHorizonError::ZeroBurstLength);
        }
        if config.num_threads == 0 {
            return Err(AsyncHorizonError::ZeroThreads);
        }
        Ok(Self { config })
    }

    pub fn run(
        &self,
        initial: &SystemState,
        forcings: &[TickForcing],
        params: &LoopParams,
    ) -> Result<AsyncRunOutput, AsyncHorizonError> {
        let n = initial.tiles.len();
        if n != params.num_tiles {
            return Err(AsyncHorizonError::TileCountMismatch {
                state: n,
                params: params.num_tiles,
            });
        }

        let t0 = Instant::now();
        let mut state = initial.clone();
        let delay = params.cross_tile_delay.max(1);
        let mut tel = AsyncHorizonTelemetry {
            epoch_len_configured: self.config.epoch_len,
            num_threads: self.config.num_threads,
            ..Default::default()
        };

        let mut committed_ticks = 0u64;
        let mut final_first_stop: Option<FirstStopEvent> = None;
        let mut earliest_cross_tile_event: Option<CrossTilePacket> = None;
        let mut earliest_plasticity_tick: Option<u64> = None;
        let mut event_bytes = Vec::new();
        let base_tick = state.tick;
        let mut epoch_start = base_tick;
        let total_end = base_tick + (forcings.len() as u64);

        while epoch_start < total_end {
            let epoch_end = (epoch_start + (self.config.epoch_len as u64)).min(total_end);

            // Snapshot epoch start state (for exact single-time FirstStop rollback if needed)
            let snap_tiles = state.tiles.clone();
            let snap_learners = state.learners.clone();
            let snap_transit = state.transit_queue.clone();

            // Charge epoch-entry DRAM load ONCE per epoch (all tiles keep state in SRAM across async waves!)
            tel.dram.tile_state_bytes += (n * size_of::<TileState>()) as u64;
            tel.dram.learner_state_bytes += (n * size_of::<LearnerState>()) as u64;

            // Populate per-tile inboxes from already-in-flight transit packets due inside this epoch
            let mut inboxes: Vec<BTreeMap<u64, (i32, i32)>> = vec![BTreeMap::new(); n];
            for pkt in state.transit_queue.drain(..) {
                if pkt.deliver_tick < epoch_end {
                    let entry = inboxes[pkt.to_tile as usize]
                        .entry(pkt.deliver_tick)
                        .or_insert((0, 0));
                    entry.0 = entry.0.saturating_add(pkt.water_amount);
                    entry.1 = entry.1.saturating_add(pkt.signal_value);
                }
            }

            let mut tile_clock = vec![epoch_start; n];
            let mut tile_rain = vec![0i64; n];
            let mut tile_sensor_runs = vec![0u64; n];
            let mut tile_earliest_plasticity: Vec<Option<u64>> = vec![None; n];
            let mut tile_emitted: Vec<Vec<(u64, CrossTilePacket)>> = vec![Vec::new(); n];
            let mut epoch_stop: Option<FirstStopEvent> = None;
            let mut stop_cap = epoch_end;

            // Asynchronous causal waves inside `[epoch_start, stop_cap)`:
            loop {
                let min_clock = tile_clock.iter().copied().min().unwrap_or(stop_cap);
                if min_clock >= stop_cap {
                    break;
                }

                // 1. Compute maximal sound per-tile horizons `H[0..N]` via monotone relaxation
                let mut horizons = vec![stop_cap; n];
                for i in 0..n {
                    let cap_burst = tile_clock[i].saturating_add(self.config.max_local_burst as u64);
                    horizons[i] = stop_cap.min(cap_burst).max(tile_clock[i]);
                }

                if !self.config.inject_unsafe_horizon_overestimate_bug {
                    // Monotone fixed-point relaxation: guaranteed to terminate and satisfy
                    // `horizons[succ(u)] <= sound_earliest_emit_tick(u) + delay` for all u!
                    loop {
                        let mut changed = false;
                        for u in 0..n {
                            if tile_clock[u] >= horizons[u] {
                                // Tile u is not advancing further in this wave; its earliest unknown
                                // emission is `tile_clock[u]`.
                                let bound = tile_clock[u].saturating_add(delay);
                                let succ = (u + 1) % n;
                                let new_h = bound.max(tile_clock[succ]);
                                if new_h < horizons[succ] {
                                    horizons[succ] = new_h;
                                    changed = true;
                                }
                                continue;
                            }
                            tel.horizon_lookahead_scans += 1;
                            let emit_lb = sound_earliest_emit_tick(
                                &state.tiles[u],
                                tile_clock[u],
                                horizons[u],
                                base_tick,
                                forcings,
                                &inboxes[u],
                                params,
                            );
                            let bound = emit_lb.saturating_add(delay);
                            let succ = (u + 1) % n;
                            let new_h = bound.max(tile_clock[succ]);
                            if new_h < horizons[succ] {
                                horizons[succ] = new_h;
                                changed = true;
                            }
                        }
                        if !changed {
                            break;
                        }
                    }
                }

                // 2. Collect all tiles that can advance (`horizons[i] > tile_clock[i]`)
                let active_tiles: Vec<usize> = (0..n)
                    .filter(|&i| tile_clock[i] < horizons[i])
                    .collect();
                debug_assert!(
                    !active_tiles.is_empty(),
                    "causal lookahead must guarantee forward progress at min_clock"
                );
                tel.local_async_waves += 1;
                tel.total_tile_bursts_launched += active_tiles.len() as u64;

                // 3. Execute active tile bursts asynchronously in tile-local SRAM
                let wave_outs = self.execute_wave(
                    &active_tiles,
                    &state.tiles,
                    &state.learners,
                    &tile_clock,
                    &horizons,
                    base_tick,
                    forcings,
                    &inboxes,
                    params,
                );

                // 4. Commit tile wave outputs and route emitted packets to receiver inboxes
                for (idx, out) in active_tiles.into_iter().zip(wave_outs.into_iter()) {
                    state.tiles[idx] = out.tile;
                    state.learners[idx] = out.learner;
                    tile_clock[idx] = out.end_tick;
                    tile_rain[idx] += out.rain_added;
                    tile_sensor_runs[idx] += out.sensor_runs;
                    if let Some(pt) = out.earliest_plasticity_tick {
                        tile_earliest_plasticity[idx] = match tile_earliest_plasticity[idx] {
                            None => Some(pt),
                            Some(cur) => Some(cur.min(pt)),
                        };
                    }
                    for (emit_t, pkt) in out.emitted {
                        // Charge cross-tile mailbox packet write (+ read when delivered)
                        tel.dram.cross_tile_packet_bytes += size_of::<CrossTilePacket>() as u64;
                        if pkt.deliver_tick < epoch_end {
                            let entry = inboxes[pkt.to_tile as usize]
                                .entry(pkt.deliver_tick)
                                .or_insert((0, 0));
                            entry.0 = entry.0.saturating_add(pkt.water_amount);
                            entry.1 = entry.1.saturating_add(pkt.signal_value);
                        }
                        tile_emitted[idx].push((emit_t, pkt));
                    }
                    if let Some(ev) = out.stop {
                        if epoch_stop.is_none() || Some(ev) < epoch_stop {
                            epoch_stop = Some(ev);
                            stop_cap = stop_cap.min(ev.tick + 1);
                        }
                    }
                }
            }

            // Global epoch barrier (1 per epoch!)
            tel.global_epoch_barriers += 1;
            tel.dram.barrier_and_check_bytes += (n * 16) as u64;

            let commit_end = if let Some(ev) = epoch_stop {
                ev.tick + 1
            } else {
                epoch_end
            };
            let epoch_committed_ticks = commit_end - epoch_start;

            // Charge committed external forcing bytes for `[epoch_start, commit_end)`
            for t in epoch_start..commit_end {
                tel.dram.external_forcing_bytes +=
                    forcings[(t - base_tick) as usize].dram_read_bytes(n);
            }

            // If a FirstStop fired inside the epoch, roll back ONLY tiles that ran past `commit_end`!
            if epoch_stop.is_some() {
                for i in 0..n {
                    if tile_clock[i] > commit_end {
                        tel.first_stop_tile_rollbacks += 1;
                        tel.wasted_tile_ticks += tile_clock[i] - commit_end;
                        tel.dram.rollback_bytes +=
                            (size_of::<TileState>() + size_of::<LearnerState>()) as u64;
                        tel.dram.offchip_weight_stream_bytes +=
                            tile_sensor_runs[i] * self.config.extra_offchip_weight_bytes_per_learner;

                        // Replay tile i cleanly from `epoch_start` to `commit_end` using exact inbox
                        let replayed = run_async_tile_wave(
                            snap_tiles[i],
                            snap_learners[i],
                            epoch_start,
                            commit_end,
                            base_tick,
                            forcings,
                            &inboxes[i],
                            params,
                        );
                        state.tiles[i] = replayed.tile;
                        state.learners[i] = replayed.learner;
                        tile_clock[i] = replayed.end_tick;
                        tile_rain[i] = replayed.rain_added;
                        tile_sensor_runs[i] = replayed.sensor_runs;
                        tile_earliest_plasticity[i] = replayed.earliest_plasticity_tick;
                        tile_emitted[i] = replayed.emitted;
                    } else {
                        // Filter any packets emitted strictly past `commit_end - 1` (impossible since tile_clock <= commit_end)
                        tile_emitted[i].retain(|(et, _)| *et < commit_end);
                    }
                }
            }

            // Charge epoch-exit DRAM store once per epoch!
            tel.dram.tile_state_bytes += (n * size_of::<TileState>()) as u64;
            tel.dram.learner_state_bytes += (n * size_of::<LearnerState>()) as u64;

            // Aggregate ledgers, sensor runs, earliest plasticity tick (< commit_end), and emitted packets
            let mut all_epoch_emitted: Vec<(u64, CrossTilePacket)> = Vec::new();
            let mut epoch_sensor_runs = 0u64;
            for i in 0..n {
                state.ledgers.cumulative_rain_in += tile_rain[i];
                epoch_sensor_runs += tile_sensor_runs[i];
                if let Some(pt) = tile_earliest_plasticity[i] {
                    if pt < commit_end {
                        earliest_plasticity_tick = match earliest_plasticity_tick {
                            None => Some(pt),
                            Some(cur) => Some(cur.min(pt)),
                        };
                    }
                }
                all_epoch_emitted.extend(tile_emitted[i].iter().copied());
            }
            tel.dram.offchip_weight_stream_bytes +=
                epoch_sensor_runs * self.config.extra_offchip_weight_bytes_per_learner;
            tel.committed_tile_ticks += (n as u64) * epoch_committed_ticks;

            // Sort all emitted packets strictly by `(emit_tick, CrossTilePacket)` to match serial bit-for-bit!
            all_epoch_emitted.sort();
            let mut next_transit = Vec::new();
            let mut delivered_count = 0u64;

            // Packets initially in transit at `epoch_start`
            for pkt in &snap_transit {
                if pkt.deliver_tick < commit_end {
                    delivered_count += 1;
                    tel.dram.cross_tile_packet_bytes += size_of::<CrossTilePacket>() as u64;
                } else {
                    next_transit.push(*pkt);
                }
            }
            // Packets emitted during `[epoch_start, commit_end)`
            for (_emit_t, pkt) in &all_epoch_emitted {
                if earliest_cross_tile_event.is_none() || Some(*pkt) < earliest_cross_tile_event {
                    earliest_cross_tile_event = Some(*pkt);
                }
                record_packet_bytes(pkt, &mut event_bytes);
                state.ledgers.total_cross_tile_packets_emitted += 1;
                if pkt.deliver_tick < commit_end {
                    delivered_count += 1;
                    tel.dram.cross_tile_packet_bytes += size_of::<CrossTilePacket>() as u64;
                } else {
                    next_transit.push(*pkt);
                }
            }
            next_transit.sort();
            state.transit_queue = next_transit;
            state.ledgers.total_cross_tile_packets_delivered += delivered_count;

            state.tick = commit_end;
            committed_ticks += epoch_committed_ticks;
            epoch_start = commit_end;

            if let Some(ev) = epoch_stop {
                record_stop_bytes(&ev, &mut event_bytes);
                final_first_stop = Some(ev);
                break;
            }
        }

        tel.wall_time_us = t0.elapsed().as_micros().max(1) as u64;
        let state_hash = state.canonical_hash();
        let event_log_hash = fnv1a_64(&event_bytes);

        let stats = WindowExecStats {
            window_len_configured: self.config.epoch_len,
            num_threads: self.config.num_threads,
            total_windows_launched: tel.local_async_waves,
            clean_full_windows: tel.global_epoch_barriers,
            aborted_for_ext_dep: tel.cross_tile_rollbacks,
            aborted_for_first_stop: tel.first_stop_tile_rollbacks,
            pre_bounded_for_inflight_dep: 0,
            window_barriers: tel.global_epoch_barriers,
            committed_tile_ticks: tel.committed_tile_ticks,
            aborted_speculative_tile_ticks: tel.wasted_tile_ticks,
            rollback_replay_tile_ticks: if tel.first_stop_tile_rollbacks > 0 {
                tel.first_stop_tile_rollbacks * (self.config.epoch_len as u64)
            } else {
                0
            },
            sensor_updates_executed: 0,
            cross_tile_packets_emitted: state.ledgers.total_cross_tile_packets_emitted,
            wall_time_us: tel.wall_time_us,
            dram: tel.dram,
        };

        Ok(AsyncRunOutput {
            loop_out: LoopRunOutput {
                final_state: state,
                committed_ticks,
                first_stop: final_first_stop,
                earliest_cross_tile_event,
                earliest_plasticity_tick,
                event_log_hash,
                state_hash,
                stats,
            },
            telemetry: tel,
        })
    }

    fn execute_wave(
        &self,
        active_tiles: &[usize],
        tiles: &[TileState],
        learners: &[LearnerState],
        tile_clock: &[u64],
        horizons: &[u64],
        base_tick: u64,
        forcings: &[TickForcing],
        inboxes: &[BTreeMap<u64, (i32, i32)>],
        params: &LoopParams,
    ) -> Vec<AsyncTileWaveOut> {
        let m = active_tiles.len();
        if self.config.num_threads <= 1 || m <= 1 {
            let mut out = Vec::with_capacity(m);
            for &i in active_tiles {
                out.push(run_async_tile_wave(
                    tiles[i],
                    learners[i],
                    tile_clock[i],
                    horizons[i],
                    base_tick,
                    forcings,
                    &inboxes[i],
                    params,
                ));
            }
            return out;
        }

        let threads = self.config.num_threads.min(m);
        let chunk = (m + threads - 1) / threads;
        let mut results: Vec<Option<AsyncTileWaveOut>> = (0..m).map(|_| None).collect();

        std::thread::scope(|s| {
            for (chunk_idx, out_chunk) in results.chunks_mut(chunk).enumerate() {
                let start = chunk_idx * chunk;
                s.spawn(move || {
                    for (local_k, slot) in out_chunk.iter_mut().enumerate() {
                        let i = active_tiles[start + local_k];
                        *slot = Some(run_async_tile_wave(
                            tiles[i],
                            learners[i],
                            tile_clock[i],
                            horizons[i],
                            base_tick,
                            forcings,
                            &inboxes[i],
                            params,
                        ));
                    }
                });
            }
        });

        results.into_iter().map(|r| r.unwrap()).collect()
    }
}

// ============================================================================
// Part (b): Low-Cadence Amortized Plasticity + In-SRAM Sufficient Summary Projection
// ============================================================================

/// Off-chip slow-weight slab owned privately by one learner (`4,096 B` concrete `i16` weights).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlowWeightSlab {
    pub weights: Vec<i16>,
    /// Logical off-chip active slab size charged to DRAM at each consolidation boundary
    /// (default `4,096 B` matching `weights.len() * 2`; configurable up to `65,536 B` to
    /// test larger-slab sensitivity honestly).
    pub logical_slab_bytes: u64,
}

impl SlowWeightSlab {
    pub fn new(seed: u64, tile_id: usize, logical_slab_bytes: u64) -> Self {
        let mut x = seed ^ ((tile_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut weights = Vec::with_capacity(SLOW_WEIGHT_LANES);
        for _ in 0..SLOW_WEIGHT_LANES {
            x = splitmix64_local(x);
            weights.push(((x & 0xFF) as i16) - 128);
        }
        Self {
            weights,
            logical_slab_bytes: logical_slab_bytes.max((SLOW_WEIGHT_LANES * 2) as u64),
        }
    }

    /// Compute the exact 32-channel SRAM projection from the off-chip `SlowWeightSlab`.
    pub fn project_to_sram(&self) -> [i16; SRAM_BASIS_CHANNELS] {
        let mut proj = [0i16; SRAM_BASIS_CHANNELS];
        for c in 0..SRAM_BASIS_CHANNELS {
            let base = c * SLOW_WEIGHTS_PER_CHANNEL;
            let mut sum = 0i64;
            for k in 0..SLOW_WEIGHTS_PER_CHANNEL {
                sum += self.weights[base + k] as i64;
            }
            proj[c] = (sum >> 6).clamp(-512, 512) as i16;
        }
        proj
    }

    /// Consolidate exact SRAM sufficient statistics into the off-chip slow-weight slab once
    /// every `P` ticks and return the refreshed SRAM projection.
    pub fn consolidate_from_summary(
        &mut self,
        summary: &mut SramPlasticitySummary,
    ) {
        for c in 0..SRAM_BASIS_CHANNELS {
            let delta_c = (summary.sufficient_grad_acc[c] >> 7).clamp(-32, 32);
            if delta_c != 0 {
                let base = c * SLOW_WEIGHTS_PER_CHANNEL;
                for k in 0..SLOW_WEIGHTS_PER_CHANNEL {
                    let sign = if ((c + k) & 1) == 0 { 1i64 } else { -1i64 };
                    let step = (delta_c * sign) >> 1;
                    self.weights[base + k] =
                        ((self.weights[base + k] as i64) + step).clamp(-512, 512) as i16;
                }
            }
            summary.sufficient_grad_acc[c] = 0;
        }
        summary.projected_basis = self.project_to_sram();
    }
}

/// Full system state extended with off-chip `SlowWeightSlab`s + in-SRAM `SramPlasticitySummary`s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockPlasticityState {
    pub sys: SystemState,
    pub summaries: Vec<SramPlasticitySummary>,
    pub slow_slabs: Vec<SlowWeightSlab>,
    pub consolidations_completed: u64,
}

impl BlockPlasticityState {
    pub fn new(num_tiles: usize, seed: u64, logical_slab_bytes: u64) -> Self {
        let sys = SystemState::new(num_tiles, seed);
        let mut slow_slabs = Vec::with_capacity(num_tiles);
        let mut summaries = Vec::with_capacity(num_tiles);
        for i in 0..num_tiles {
            let slab = SlowWeightSlab::new(seed ^ 0x51AB_C0DE, i, logical_slab_bytes);
            let proj = slab.project_to_sram();
            summaries.push(SramPlasticitySummary {
                projected_basis: proj,
                sufficient_grad_acc: [0; SRAM_BASIS_CHANNELS],
            });
            slow_slabs.push(slab);
        }
        Self {
            sys,
            summaries,
            slow_slabs,
            consolidations_completed: 0,
        }
    }

    pub fn canonical_hash(&self) -> u64 {
        let mut buf = Vec::with_capacity(128 + self.slow_slabs.len() * 128);
        buf.extend_from_slice(&self.sys.canonical_hash().to_le_bytes());
        buf.extend_from_slice(&self.consolidations_completed.to_le_bytes());
        for s in &self.summaries {
            for p in s.projected_basis {
                buf.extend_from_slice(&p.to_le_bytes());
            }
            for g in s.sufficient_grad_acc {
                buf.extend_from_slice(&g.to_le_bytes());
            }
        }
        for slab in &self.slow_slabs {
            for &w in &slab.weights {
                buf.extend_from_slice(&w.to_le_bytes());
            }
        }
        fnv1a_64(&buf)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockPlasticityOutput {
    pub final_state: BlockPlasticityState,
    pub committed_ticks: u64,
    pub first_stop: Option<FirstStopEvent>,
    pub event_log_hash: u64,
    pub state_hash: u64,
    pub telemetry: AsyncHorizonTelemetry,
}

/// Pure-integer single-tile step under the declared `plasticity_block_p` cadence contract:
/// uses SRAM `summary.projected_basis` + fast weights on every sensor tick, accumulates exact
/// associative `i64` sufficient statistics in SRAM (0 off-chip DRAM touches), and consolidates
/// the off-chip `SlowWeightSlab` strictly at `(tick + 1) % plasticity_block_p == 0`.
fn step_single_tile_block_plasticity(
    tile: &mut TileState,
    learner: &mut LearnerState,
    summary: &mut SramPlasticitySummary,
    slow_slab: &mut SlowWeightSlab,
    tick: u64,
    rain_in: i32,
    solar_luma: i32,
    thermal_shock: i32,
    ext_stop: bool,
    incoming_water: i32,
    incoming_signal: i32,
    params: &LoopParams,
    plasticity_block_p: u64,
) -> (i64, Vec<CrossTilePacket>, Option<MandatoryStopKind>, bool) {
    let mut emitted_packets = Vec::new();
    let rain_clamped = rain_in.max(0) as i64;

    // 1. Producer physical update (identical conservation law!)
    tile.canal_water += rain_clamped + (incoming_water as i64);
    tile.last_rain = rain_clamped as i32;
    let seep = (tile.canal_water / 64).min(12).max(0);
    tile.canal_water -= seep;
    tile.soil_moisture += seep;

    let cooling = ((tile.soil_moisture / 256).min(12)) as i32;
    let raw_hazard = (tile.hazard_level as i64)
        + (thermal_shock as i64)
        + ((incoming_signal as i64) / 4)
        - (cooling as i64)
        + ((rain_clamped > 40) as i64 * 3);
    tile.hazard_level = raw_hazard.clamp(0, 10_000) as i32;

    if tile.canal_water > params.spillover_threshold {
        let spill = ((tile.canal_water - params.spillover_threshold) / 2).clamp(1, 500) as i32;
        tile.canal_water -= spill as i64;
        let to_tile = ((tile.tile_id as usize + 1) % params.num_tiles) as u16;
        emitted_packets.push(CrossTilePacket {
            deliver_tick: tick + params.cross_tile_delay.max(1),
            from_tile: tile.tile_id as u16,
            to_tile,
            kind: PKT_WATER_SPILLOVER,
            _pad: 0,
            water_amount: spill,
            signal_value: 0,
        });
    }

    // 2. Sensor -> Learner (with SRAM projected slow-weight basis) -> Actuator
    let cadence = params.sensor_cadence.max(1);
    if tick % cadence == 0 {
        let pkt = SensoryPacket48 {
            tick_lo: (tick & 0xFFFF_FFFF) as u32,
            tick_hi: (tick >> 32) as u32,
            tile_id: tile.tile_id as u16,
            flags: tile.flags as u16,
            soil_moisture: tile.soil_moisture.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            canal_water: tile.canal_water.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            harvest_stock: tile.harvest_stock.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            kiln_clay: tile.kiln_clay.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            kiln_ceramic: tile.kiln_ceramic.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            hazard_level: tile.hazard_level,
            boundary_flux_in: incoming_water.saturating_add(incoming_signal),
            energy_reserve: learner
                .metabolic_energy
                .clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            acoustic_energy: incoming_signal.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            optical_luma: solar_luma.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
        };

        let obs: [i32; 8] = [
            pkt.soil_moisture >> 3,
            pkt.canal_water >> 3,
            pkt.harvest_stock >> 2,
            pkt.kiln_clay,
            pkt.hazard_level,
            pkt.boundary_flux_in,
            pkt.energy_reserve >> 4,
            (pkt.optical_luma as i32) + (pkt.acoustic_energy as i32),
        ];
        for c in 0..8 {
            let eff_w = (learner.weights[c] as i64) + ((summary.projected_basis[c] as i64) >> 2);
            let decay = (learner.ssm_h[c] as i64 * 7) >> 3;
            let drive = (obs[c] as i64 * eff_w) >> 7;
            learner.ssm_h[c] = (decay + drive).clamp(-32_768, 32_768) as i32;
        }

        learner.rng_state =
            splitmix64_local(learner.rng_state ^ tick.wrapping_mul(0x517C_C1B7_2722_0A95));
        let mut scores = [0i64; 4];
        for a in 0..4 {
            let mut acc = 0i64;
            let base = a * 8;
            for c in 0..8 {
                let eff_w = (learner.weights[base + c] as i64)
                    + ((summary.projected_basis[base + c] as i64) >> 2);
                acc += (learner.ssm_h[c] as i64) * eff_w;
            }
            let jitter = (((learner.rng_state >> (a * 16)) & 0x3F) as i64) - 32;
            scores[a] = (acc >> 8) + jitter;
        }

        let pred = ((scores[0] + scores[1]) >> 1).clamp(-16_384, 16_384) as i32;
        let target = ((pkt.soil_moisture as i64) - (pkt.hazard_level as i64 * 2))
            .clamp(-16_384, 16_384) as i32;
        let td_err = ((target as i64) - (learner.last_prediction as i64)).clamp(-512, 512) as i32;
        learner.last_prediction = pred;

        // Accumulate exact associative `i64` sufficient statistics strictly in SRAM!
        let err_step = (td_err >> 5) as i64;
        for idx in 0..SRAM_BASIS_CHANNELS {
            let h_val = (learner.ssm_h[idx & 7] >> 6) as i64;
            let new_e = ((learner.elig[idx] as i64 * 3) >> 2) + h_val;
            learner.elig[idx] = new_e.clamp(-256, 256) as i16;
            let outer = (learner.elig[idx] as i64) * err_step;
            summary.sufficient_grad_acc[idx] =
                summary.sufficient_grad_acc[idx].saturating_add(outer);
            // Compact SRAM fast-adapter updates in-place in SRAM (0 DRAM bytes!)
            let dw_fast = outer >> 7;
            learner.weights[idx] = ((learner.weights[idx] as i64) + dw_fast).clamp(-512, 512) as i16;
        }
        learner.plasticity_updates += 1;

        let cmd = if params.enable_acoustic_signals
            && pkt.hazard_level >= params.acoustic_alert_threshold
            && learner.metabolic_energy > params.energy_stop_floor + 40
        {
            learner.alert_latch = 1;
            ActuatorCommand {
                kind: ACT_EMIT_SIGNAL,
                target_delta_tile: 1,
                _pad: [0; 2],
                amount: 0,
                energy_cost: 12,
                signal_payload: (pkt.hazard_level / 8).clamp(8, 120),
            }
        } else if learner.metabolic_energy < 1_500 {
            learner.alert_latch = 0;
            ActuatorCommand {
                kind: ACT_REST,
                target_delta_tile: 0,
                _pad: [0; 2],
                amount: 60,
                energy_cost: 0,
                signal_payload: 0,
            }
        } else {
            learner.alert_latch = 0;
            let mut best_a = 0usize;
            for a in 1..4 {
                if scores[a] > scores[best_a] {
                    best_a = a;
                }
            }
            match best_a {
                0 => ActuatorCommand {
                    kind: ACT_REST,
                    target_delta_tile: 0,
                    _pad: [0; 2],
                    amount: 24,
                    energy_cost: 0,
                    signal_payload: 0,
                },
                1 => ActuatorCommand {
                    kind: ACT_IRRIGATE,
                    target_delta_tile: 0,
                    _pad: [0; 2],
                    amount: 20,
                    energy_cost: 6,
                    signal_payload: 0,
                },
                2 => ActuatorCommand {
                    kind: ACT_HARVEST,
                    target_delta_tile: 0,
                    _pad: [0; 2],
                    amount: 5,
                    energy_cost: 4,
                    signal_payload: 0,
                },
                _ => ActuatorCommand {
                    kind: ACT_FIRE_KILN,
                    target_delta_tile: 0,
                    _pad: [0; 2],
                    amount: 1,
                    energy_cost: 10,
                    signal_payload: 0,
                },
            }
        };
        learner.last_action = cmd.kind;

        match cmd.kind {
            ACT_REST => {
                let gain = (cmd.amount as i64).min(tile.ambient_energy.max(0));
                tile.ambient_energy -= gain;
                learner.metabolic_energy += gain;
            }
            ACT_IRRIGATE => {
                let cost = (cmd.energy_cost as i64).min(learner.metabolic_energy.max(0));
                learner.metabolic_energy -= cost;
                tile.ambient_energy += cost;
                let move_w = (cmd.amount as i64).min(tile.canal_water.max(0));
                tile.canal_water -= move_w;
                tile.soil_moisture += move_w;
            }
            ACT_HARVEST => {
                let cost = (cmd.energy_cost as i64).min(learner.metabolic_energy.max(0));
                learner.metabolic_energy -= cost;
                tile.ambient_energy += cost;
                if tile.soil_moisture >= 200 {
                    tile.harvest_stock += cmd.amount as i64;
                }
            }
            ACT_FIRE_KILN => {
                let cost = (cmd.energy_cost as i64).min(learner.metabolic_energy.max(0));
                learner.metabolic_energy -= cost;
                tile.ambient_energy += cost;
                let fire = (cmd.amount as i64).min(tile.kiln_clay.max(0));
                tile.kiln_clay -= fire;
                tile.kiln_ceramic += fire;
            }
            ACT_EMIT_SIGNAL => {
                let cost = (cmd.energy_cost as i64).min(learner.metabolic_energy.max(0));
                learner.metabolic_energy -= cost;
                tile.ambient_energy += cost;
                let to_tile =
                    ((tile.tile_id as usize + cmd.target_delta_tile as usize) % params.num_tiles)
                        as u16;
                emitted_packets.push(CrossTilePacket {
                    deliver_tick: tick + params.cross_tile_delay.max(1),
                    from_tile: tile.tile_id as u16,
                    to_tile,
                    kind: PKT_ACOUSTIC_SIGNAL,
                    _pad: 0,
                    water_amount: 0,
                    signal_value: cmd.signal_payload,
                });
            }
            _ => {}
        }
    }

    // 3. Low-cadence off-chip slow-weight consolidation strictly at `(tick + 1) % P == 0`!
    let consolidated = ((tick + 1) % plasticity_block_p.max(1)) == 0;
    if consolidated {
        slow_slab.consolidate_from_summary(summary);
    }

    let stop = if tile.hazard_level >= params.hazard_stop_threshold {
        Some(MandatoryStopKind::HazardThreshold)
    } else if learner.metabolic_energy <= params.energy_stop_floor {
        Some(MandatoryStopKind::EnergyDepletion)
    } else if ext_stop {
        Some(MandatoryStopKind::ExternalRevocation)
    } else {
        None
    };

    (rain_clamped, emitted_packets, stop, consolidated)
}

/// Exact serial reference runner for the declared `plasticity_block_p` cadence contract.
pub fn run_serial_block_plasticity(
    initial: &BlockPlasticityState,
    forcings: &[TickForcing],
    params: &LoopParams,
    plasticity_block_p: u64,
) -> BlockPlasticityOutput {
    let t0 = Instant::now();
    let mut state = initial.clone();
    let n = state.sys.tiles.len();
    let mut tel = AsyncHorizonTelemetry {
        epoch_len_configured: 1,
        num_threads: 1,
        ..Default::default()
    };
    let mut committed_ticks = 0u64;
    let mut first_stop = None;
    let mut event_bytes = Vec::new();

    for forcing in forcings {
        let tick = state.sys.tick;
        let mut incoming_water = vec![0i32; n];
        let mut incoming_signal = vec![0i32; n];
        let mut kept = Vec::with_capacity(state.sys.transit_queue.len());
        let mut delivered = 0u64;
        for pkt in state.sys.transit_queue.drain(..) {
            if pkt.deliver_tick == tick {
                let dst = pkt.to_tile as usize;
                incoming_water[dst] = incoming_water[dst].saturating_add(pkt.water_amount);
                incoming_signal[dst] = incoming_signal[dst].saturating_add(pkt.signal_value);
                delivered += 1;
            } else {
                kept.push(pkt);
            }
        }
        state.sys.transit_queue = kept;
        state.sys.ledgers.total_cross_tile_packets_delivered += delivered;
        tel.dram.cross_tile_packet_bytes += delivered * (size_of::<CrossTilePacket>() as u64);
        tel.dram.external_forcing_bytes += forcing.dram_read_bytes(n);
        tel.dram.tile_state_bytes += (n * size_of::<TileState>() * 2) as u64;
        tel.dram.learner_state_bytes += (n * size_of::<LearnerState>() * 2) as u64;
        tel.dram.sensory_packet_write_only_bytes += (n * size_of::<SensoryPacket48>()) as u64;
        tel.dram.sensory_packet_rw_bytes += (n * size_of::<SensoryPacket48>() * 2) as u64;
        tel.dram.actuator_cmd_bytes += (n * size_of::<ActuatorCommand>() * 2) as u64;
        tel.dram.barrier_and_check_bytes += (n * 16) as u64;

        let mut tick_emitted = Vec::new();
        let mut tick_stop: Option<FirstStopEvent> = None;
        let mut any_consolidated = false;

        for i in 0..n {
            let (rain_in, solar, thermal, ext_stop) = forcing.tile_input(i);
            let (rain_add, pkts, stop, consolidated) = step_single_tile_block_plasticity(
                &mut state.sys.tiles[i],
                &mut state.sys.learners[i],
                &mut state.summaries[i],
                &mut state.slow_slabs[i],
                tick,
                rain_in,
                solar,
                thermal,
                ext_stop,
                incoming_water[i],
                incoming_signal[i],
                params,
                plasticity_block_p,
            );
            state.sys.ledgers.cumulative_rain_in += rain_add;
            if consolidated {
                any_consolidated = true;
                // Read + Write off-chip slow-weight slab at consolidation boundary!
                tel.dram.offchip_weight_stream_bytes += state.slow_slabs[i].logical_slab_bytes * 2;
            }
            tick_emitted.extend(pkts);
            if let Some(kind) = stop {
                let ev = FirstStopEvent {
                    tick,
                    tile_id: i as u16,
                    kind,
                };
                if tick_stop.is_none() || Some(ev) < tick_stop {
                    tick_stop = Some(ev);
                }
            }
        }
        if any_consolidated {
            state.consolidations_completed += 1;
        }
        tick_emitted.sort();
        for pkt in tick_emitted {
            record_packet_bytes(&pkt, &mut event_bytes);
            state.sys.transit_queue.push(pkt);
            state.sys.ledgers.total_cross_tile_packets_emitted += 1;
            tel.dram.cross_tile_packet_bytes += size_of::<CrossTilePacket>() as u64;
        }
        state.sys.transit_queue.sort();
        state.sys.tick = tick + 1;
        committed_ticks += 1;
        tel.global_epoch_barriers += 1;
        tel.local_async_waves += 1;
        tel.total_tile_bursts_launched += n as u64;
        tel.committed_tile_ticks += n as u64;

        if let Some(ev) = tick_stop {
            record_stop_bytes(&ev, &mut event_bytes);
            first_stop = Some(ev);
            break;
        }
    }

    tel.wall_time_us = t0.elapsed().as_micros().max(1) as u64;
    let state_hash = state.canonical_hash();
    let event_log_hash = fnv1a_64(&event_bytes);

    BlockPlasticityOutput {
        final_state: state,
        committed_ticks,
        first_stop,
        event_log_hash,
        state_hash,
        telemetry: tel,
    }
}

/// Combined **Asynchronous Causal-Horizon + Low-Cadence Amortized Plasticity** executor.
///
/// Runs per-tile asynchronous SRAM bursts (zero cross-tile rollbacks, zero per-tick off-chip
/// slow-weight DRAM traffic) and consolidates off-chip `SlowWeightSlab`s strictly at
/// `(tick + 1) % plasticity_block_p == 0`, proving 100% bit-exact equivalence against
/// `run_serial_block_plasticity`.
pub struct AsyncBlockPlasticityExecutor {
    pub epoch_len: usize,
    pub max_local_burst: usize,
    pub num_threads: usize,
    pub plasticity_block_p: u64,
}

impl AsyncBlockPlasticityExecutor {
    pub fn new(
        epoch_len: usize,
        max_local_burst: usize,
        num_threads: usize,
        plasticity_block_p: u64,
    ) -> Result<Self, AsyncHorizonError> {
        if epoch_len == 0 {
            return Err(AsyncHorizonError::ZeroEpochLength);
        }
        if max_local_burst == 0 {
            return Err(AsyncHorizonError::ZeroBurstLength);
        }
        if num_threads == 0 {
            return Err(AsyncHorizonError::ZeroThreads);
        }
        if plasticity_block_p == 0 {
            return Err(AsyncHorizonError::ZeroPlasticityBlock);
        }
        Ok(Self {
            epoch_len,
            max_local_burst,
            num_threads,
            plasticity_block_p,
        })
    }

    pub fn run(
        &self,
        initial: &BlockPlasticityState,
        forcings: &[TickForcing],
        params: &LoopParams,
    ) -> Result<BlockPlasticityOutput, AsyncHorizonError> {
        let n = initial.sys.tiles.len();
        if n != params.num_tiles {
            return Err(AsyncHorizonError::TileCountMismatch {
                state: n,
                params: params.num_tiles,
            });
        }

        let t0 = Instant::now();
        let mut state = initial.clone();
        let delay = params.cross_tile_delay.max(1);
        let mut tel = AsyncHorizonTelemetry {
            epoch_len_configured: self.epoch_len,
            num_threads: self.num_threads,
            ..Default::default()
        };

        let mut committed_ticks = 0u64;
        let mut final_first_stop: Option<FirstStopEvent> = None;
        let mut event_bytes = Vec::new();
        let base_tick = state.sys.tick;
        let mut epoch_start = base_tick;
        let total_end = base_tick + (forcings.len() as u64);

        while epoch_start < total_end {
            let epoch_end = (epoch_start + (self.epoch_len as u64)).min(total_end);
            let snap_tiles = state.sys.tiles.clone();
            let snap_learners = state.sys.learners.clone();
            let snap_summaries = state.summaries.clone();
            let snap_slabs = state.slow_slabs.clone();
            let snap_transit = state.sys.transit_queue.clone();

            // Epoch-entry DRAM load: TileState + LearnerState + SramPlasticitySummary ONCE per epoch!
            tel.dram.tile_state_bytes += (n * size_of::<TileState>()) as u64;
            tel.dram.learner_state_bytes +=
                (n * (size_of::<LearnerState>() + size_of::<SramPlasticitySummary>())) as u64;

            let mut inboxes: Vec<BTreeMap<u64, (i32, i32)>> = vec![BTreeMap::new(); n];
            for pkt in state.sys.transit_queue.drain(..) {
                if pkt.deliver_tick < epoch_end {
                    let entry = inboxes[pkt.to_tile as usize]
                        .entry(pkt.deliver_tick)
                        .or_insert((0, 0));
                    entry.0 = entry.0.saturating_add(pkt.water_amount);
                    entry.1 = entry.1.saturating_add(pkt.signal_value);
                }
            }

            let mut tile_clock = vec![epoch_start; n];
            let mut tile_rain = vec![0i64; n];
            let mut tile_consolidations = vec![0u64; n];
            let mut tile_emitted: Vec<Vec<(u64, CrossTilePacket)>> = vec![Vec::new(); n];
            let mut epoch_stop: Option<FirstStopEvent> = None;
            let mut stop_cap = epoch_end;

            loop {
                let min_clock = tile_clock.iter().copied().min().unwrap_or(stop_cap);
                if min_clock >= stop_cap {
                    break;
                }

                let mut horizons = vec![stop_cap; n];
                for i in 0..n {
                    let cap_burst = tile_clock[i].saturating_add(self.max_local_burst as u64);
                    horizons[i] = stop_cap.min(cap_burst).max(tile_clock[i]);
                }

                loop {
                    let mut changed = false;
                    for u in 0..n {
                        if tile_clock[u] >= horizons[u] {
                            let bound = tile_clock[u].saturating_add(delay);
                            let succ = (u + 1) % n;
                            let new_h = bound.max(tile_clock[succ]);
                            if new_h < horizons[succ] {
                                horizons[succ] = new_h;
                                changed = true;
                            }
                            continue;
                        }
                        tel.horizon_lookahead_scans += 1;
                        let emit_lb = sound_earliest_emit_tick(
                            &state.sys.tiles[u],
                            tile_clock[u],
                            horizons[u],
                            base_tick,
                            forcings,
                            &inboxes[u],
                            params,
                        );
                        let bound = emit_lb.saturating_add(delay);
                        let succ = (u + 1) % n;
                        let new_h = bound.max(tile_clock[succ]);
                        if new_h < horizons[succ] {
                            horizons[succ] = new_h;
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                }

                let active_tiles: Vec<usize> =
                    (0..n).filter(|&i| tile_clock[i] < horizons[i]).collect();
                tel.local_async_waves += 1;
                tel.total_tile_bursts_launched += active_tiles.len() as u64;

                // Execute active tiles in parallel (zero shared mutable state across tiles!)
                let m = active_tiles.len();
                let threads = self.num_threads.min(m).max(1);
                let chunk = (m + threads - 1) / threads;

                struct WaveSlot {
                    tile: TileState,
                    learner: LearnerState,
                    summary: SramPlasticitySummary,
                    slab: SlowWeightSlab,
                    end_tick: u64,
                    rain_added: i64,
                    consolidations: u64,
                    emitted: Vec<(u64, CrossTilePacket)>,
                    stop: Option<FirstStopEvent>,
                }

                let mut slots: Vec<Option<WaveSlot>> = (0..m).map(|_| None).collect();
                let block_p = self.plasticity_block_p;

                let run_one = |i: usize| -> WaveSlot {
                    let mut tile = state.sys.tiles[i];
                    let mut learner = state.sys.learners[i];
                    let mut summary = state.summaries[i];
                    let mut slab = state.slow_slabs[i].clone();
                    let mut cur = tile_clock[i];
                    let target = horizons[i];
                    let mut rain_added = 0i64;
                    let mut consolidations = 0u64;
                    let mut emitted = Vec::new();
                    let mut stop = None;

                    while cur < target {
                        let (in_w, in_s) = inboxes[i].get(&cur).copied().unwrap_or((0, 0));
                        let (rain_in, solar, thermal, ext_stop) =
                            forcings[(cur - base_tick) as usize].tile_input(i);
                        let (r_add, pkts, st, cons) = step_single_tile_block_plasticity(
                            &mut tile,
                            &mut learner,
                            &mut summary,
                            &mut slab,
                            cur,
                            rain_in,
                            solar,
                            thermal,
                            ext_stop,
                            in_w,
                            in_s,
                            params,
                            block_p,
                        );
                        rain_added += r_add;
                        if cons {
                            consolidations += 1;
                        }
                        for p in pkts {
                            emitted.push((cur, p));
                        }
                        let finished = cur;
                        cur += 1;
                        if let Some(kind) = st {
                            stop = Some(FirstStopEvent {
                                tick: finished,
                                tile_id: i as u16,
                                kind,
                            });
                            break;
                        }
                    }
                    WaveSlot {
                        tile,
                        learner,
                        summary,
                        slab,
                        end_tick: cur,
                        rain_added,
                        consolidations,
                        emitted,
                        stop,
                    }
                };

                if threads == 1 {
                    for (k, &i) in active_tiles.iter().enumerate() {
                        slots[k] = Some(run_one(i));
                    }
                } else {
                    std::thread::scope(|s| {
                        for (cidx, out_chunk) in slots.chunks_mut(chunk).enumerate() {
                            let base = cidx * chunk;
                            let active_ref = &active_tiles;
                            let run_ref = &run_one;
                            s.spawn(move || {
                                for (lk, slot) in out_chunk.iter_mut().enumerate() {
                                    let i = active_ref[base + lk];
                                    *slot = Some(run_ref(i));
                                }
                            });
                        }
                    });
                }

                for (i, wout) in active_tiles
                    .into_iter()
                    .zip(slots.into_iter().map(|o| o.unwrap()))
                {
                    state.sys.tiles[i] = wout.tile;
                    state.sys.learners[i] = wout.learner;
                    state.summaries[i] = wout.summary;
                    state.slow_slabs[i] = wout.slab;
                    tile_clock[i] = wout.end_tick;
                    tile_rain[i] += wout.rain_added;
                    tile_consolidations[i] += wout.consolidations;
                    for (et, pkt) in wout.emitted {
                        tel.dram.cross_tile_packet_bytes += size_of::<CrossTilePacket>() as u64;
                        if pkt.deliver_tick < epoch_end {
                            let entry = inboxes[pkt.to_tile as usize]
                                .entry(pkt.deliver_tick)
                                .or_insert((0, 0));
                            entry.0 = entry.0.saturating_add(pkt.water_amount);
                            entry.1 = entry.1.saturating_add(pkt.signal_value);
                        }
                        tile_emitted[i].push((et, pkt));
                    }
                    if let Some(ev) = wout.stop {
                        if epoch_stop.is_none() || Some(ev) < epoch_stop {
                            epoch_stop = Some(ev);
                            stop_cap = stop_cap.min(ev.tick + 1);
                        }
                    }
                }
            }

            tel.global_epoch_barriers += 1;
            tel.dram.barrier_and_check_bytes += (n * 16) as u64;

            let commit_end = if let Some(ev) = epoch_stop {
                ev.tick + 1
            } else {
                epoch_end
            };
            let epoch_committed_ticks = commit_end - epoch_start;

            for t in epoch_start..commit_end {
                tel.dram.external_forcing_bytes +=
                    forcings[(t - base_tick) as usize].dram_read_bytes(n);
            }

            // Exact rollback for any tile that ran past `commit_end` on a `FirstStop`
            if epoch_stop.is_some() {
                for i in 0..n {
                    if tile_clock[i] > commit_end {
                        tel.first_stop_tile_rollbacks += 1;
                        tel.wasted_tile_ticks += tile_clock[i] - commit_end;
                        tel.dram.rollback_bytes +=
                            (size_of::<TileState>()
                                + size_of::<LearnerState>()
                                + size_of::<SramPlasticitySummary>()) as u64;
                        // Charge off-chip slab bytes for any discarded speculative consolidations
                        tel.dram.offchip_weight_stream_bytes +=
                            tile_consolidations[i] * state.slow_slabs[i].logical_slab_bytes * 2;

                        let mut tile = snap_tiles[i];
                        let mut learner = snap_learners[i];
                        let mut summary = snap_summaries[i];
                        let mut slab = snap_slabs[i].clone();
                        let mut r_add = 0i64;
                        let mut cons_count = 0u64;
                        let mut em = Vec::new();
                        for cur in epoch_start..commit_end {
                            let (in_w, in_s) = inboxes[i].get(&cur).copied().unwrap_or((0, 0));
                            let (rain_in, solar, thermal, ext_stop) =
                                forcings[(cur - base_tick) as usize].tile_input(i);
                            let (ra, pkts, _st, cons) = step_single_tile_block_plasticity(
                                &mut tile,
                                &mut learner,
                                &mut summary,
                                &mut slab,
                                cur,
                                rain_in,
                                solar,
                                thermal,
                                ext_stop,
                                in_w,
                                in_s,
                                params,
                                self.plasticity_block_p,
                            );
                            r_add += ra;
                            if cons {
                                cons_count += 1;
                            }
                            for p in pkts {
                                em.push((cur, p));
                            }
                        }
                        state.sys.tiles[i] = tile;
                        state.sys.learners[i] = learner;
                        state.summaries[i] = summary;
                        state.slow_slabs[i] = slab;
                        tile_clock[i] = commit_end;
                        tile_rain[i] = r_add;
                        tile_consolidations[i] = cons_count;
                        tile_emitted[i] = em;
                    } else {
                        tile_emitted[i].retain(|(et, _)| *et < commit_end);
                    }
                }
            }

            // Epoch-exit DRAM store + exact off-chip slow-weight slab consolidation DRAM charge!
            tel.dram.tile_state_bytes += (n * size_of::<TileState>()) as u64;
            tel.dram.learner_state_bytes +=
                (n * (size_of::<LearnerState>() + size_of::<SramPlasticitySummary>())) as u64;

            let mut all_emitted = Vec::new();
            for i in 0..n {
                state.sys.ledgers.cumulative_rain_in += tile_rain[i];
                tel.dram.offchip_weight_stream_bytes +=
                    tile_consolidations[i] * state.slow_slabs[i].logical_slab_bytes * 2;
                all_emitted.extend(tile_emitted[i].iter().copied());
            }
            if n > 0 {
                debug_assert!(tile_consolidations.iter().all(|&c| c == tile_consolidations[0]));
                state.consolidations_completed += tile_consolidations[0];
            }
            tel.committed_tile_ticks += (n as u64) * epoch_committed_ticks;

            all_emitted.sort();
            let mut next_transit = Vec::new();
            let mut delivered = 0u64;
            for pkt in &snap_transit {
                if pkt.deliver_tick < commit_end {
                    delivered += 1;
                    tel.dram.cross_tile_packet_bytes += size_of::<CrossTilePacket>() as u64;
                } else {
                    next_transit.push(*pkt);
                }
            }
            for (_et, pkt) in &all_emitted {
                record_packet_bytes(pkt, &mut event_bytes);
                state.sys.ledgers.total_cross_tile_packets_emitted += 1;
                if pkt.deliver_tick < commit_end {
                    delivered += 1;
                    tel.dram.cross_tile_packet_bytes += size_of::<CrossTilePacket>() as u64;
                } else {
                    next_transit.push(*pkt);
                }
            }
            next_transit.sort();
            state.sys.transit_queue = next_transit;
            state.sys.ledgers.total_cross_tile_packets_delivered += delivered;
            state.sys.tick = commit_end;
            committed_ticks += epoch_committed_ticks;
            epoch_start = commit_end;

            if let Some(ev) = epoch_stop {
                record_stop_bytes(&ev, &mut event_bytes);
                final_first_stop = Some(ev);
                break;
            }
        }

        tel.wall_time_us = t0.elapsed().as_micros().max(1) as u64;
        let state_hash = state.canonical_hash();
        let event_log_hash = fnv1a_64(&event_bytes);

        Ok(BlockPlasticityOutput {
            final_state: state,
            committed_ticks,
            first_stop: final_first_stop,
            event_log_hash,
            state_hash,
            telemetry: tel,
        })
    }
}

#[inline]
fn splitmix64_local(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fused_window::{build_regime_forcings, run_serial_unfused, DiagnosticRegime};

    #[test]
    fn async_horizon_sram_budget_and_zero_cross_tile_rollback_parity() {
        assert_eq!(size_of::<SramPlasticitySummary>(), 320);
        assert!(PER_TILE_ASYNC_SUMMARY_SRAM_BYTES <= TILE_SRAM_BUDGET_BYTES);

        let params = LoopParams::default();
        let init = SystemState::new(params.num_tiles, 0xAC81_0001);
        let forcings = build_regime_forcings(
            DiagnosticRegime::StormWithFirstStop,
            320,
            params.num_tiles,
            0x5104_9999,
        );
        let serial = run_serial_unfused(&init, &forcings, &params, 0);
        let async_out = AsyncHorizonExecutor::new(AsyncHorizonConfig {
            epoch_len: 512,
            max_local_burst: 512,
            num_threads: 4,
            ..Default::default()
        })
        .unwrap()
        .run(&init, &forcings, &params)
        .unwrap();

        assert_eq!(async_out.loop_out.final_state, serial.final_state);
        assert_eq!(async_out.loop_out.committed_ticks, serial.committed_ticks);
        assert_eq!(async_out.loop_out.first_stop, serial.first_stop);
        assert_eq!(async_out.loop_out.event_log_hash, serial.event_log_hash);
        assert_eq!(async_out.telemetry.cross_tile_rollbacks, 0);
        assert_eq!(async_out.loop_out.final_state.conservation_drifts(), (0, 0, 0));
    }

    #[test]
    fn async_horizon_unsafe_overestimate_negative_control_diverges() {
        let params = LoopParams::default();
        let init = SystemState::new(params.num_tiles, 0xAC81_0002);
        let forcings = build_regime_forcings(
            DiagnosticRegime::CoupledWatershed,
            256,
            params.num_tiles,
            0x7711_0001,
        );
        let serial = run_serial_unfused(&init, &forcings, &params, 0);
        let broken = AsyncHorizonExecutor::new(AsyncHorizonConfig {
            epoch_len: 256,
            max_local_burst: 256,
            num_threads: 1,
            inject_unsafe_horizon_overestimate_bug: true,
            ..Default::default()
        })
        .unwrap()
        .run(&init, &forcings, &params)
        .unwrap();
        assert_ne!(
            broken.loop_out.final_state, serial.final_state,
            "negative control failed: bypassing safe_emit_lb did not diverge!"
        );
    }

    #[test]
    fn block_plasticity_async_matches_serial_bit_exact_and_distinguishes_p1_contract() {
        let params = LoopParams::default();
        let init = BlockPlasticityState::new(params.num_tiles, 0xAC81_0003, 4_096);
        let forcings = build_regime_forcings(
            DiagnosticRegime::CoupledWatershed,
            512,
            params.num_tiles,
            0x7711_0002,
        );
        let ser_p256 = run_serial_block_plasticity(&init, &forcings, &params, 256);
        let async_p256 = AsyncBlockPlasticityExecutor::new(512, 512, 4, 256)
            .unwrap()
            .run(&init, &forcings, &params)
            .unwrap();
        assert_eq!(async_p256.final_state, ser_p256.final_state);
        assert_eq!(async_p256.event_log_hash, ser_p256.event_log_hash);
        assert_eq!(async_p256.final_state.sys.conservation_drifts(), (0, 0, 0));
        assert_eq!(async_p256.final_state.consolidations_completed, 2);
        assert_ne!(async_p256.final_state.slow_slabs, init.slow_slabs);

        // Honest semantic-contract negative control: P=256 is NOT identical to P=1!
        let ser_p1 = run_serial_block_plasticity(&init, &forcings, &params, 1);
        assert_ne!(
            ser_p256.final_state.slow_slabs, ser_p1.final_state.slow_slabs,
            "P=256 vs P=1 must be distinct declared plasticity cadence contracts"
        );
    }
}
