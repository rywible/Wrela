//! **QUARANTINED AC8 ANALYTICAL MICRO-SIMULATOR (Rule #214 / #220)**:
//! This module is a quarantined 64-tile Rust analytical micro-simulator built strictly to
//! measure R9 DRAM bandwidth, global barrier, and rollback bounds pending graduation onto
//! real compiled `.Wrela` tile-horizon execution + `wrela-gpu::mind_gpu` amortized plasticity.
//! Do NOT treat this standalone loop as a production `.Wrela` world or an AC8 completion claim;
//! for production Phase 44 execution on real compiled `.Wrela` cartridges see
//! `wrela_cli::spatial_runtime`.
//!
//! Phase 44 / AC8 Research Instrumentation: Live `producer -> sensor -> learner -> actuator`
//! Loop, Exact R9 DRAM Bandwidth Accounting, and Fused Tile-Local Time Windows.
//!
//! Directly tests the R9 arithmetic from `docs/WRELA_FRONTIER_RESOURCE_MODEL.md`:
//! - `T = 63,072,000,000` committed world ticks (100 years at 20 Hz).
//! - RTX PRO 6000 Blackwell Server Edition peak bandwidth = `1,597 GB/s` (decimal).
//! - At 60 s wall budget, total system device-memory allowance is `1,519.216 B/tick`.
//! - Unfused `64 learners * 48 B` sensory packets alone move `3,072 B/tick` write-only
//!   (`6,144 B/tick` write + read), exceeding the entire 60 s R9 budget by `2.02x` (`4.04x`)
//!   before tile state, learner state, plasticity, or ledgers are even counted.
//!
//! This module implements:
//! 1. A pure-integer (zero-float state transition) 64-tile `producer -> SensoryPacket48 ->
//!    learner (SSM + online E-Prop plasticity + SplitMix64 RNG) -> actuator` simulation
//!    with exact water/matter/energy conservation ledgers, cross-tile causal packets, and
//!    mandatory E5/S6 `FirstStop` detectors.
//! 2. Exact DRAM vs tile-local SRAM byte accounting across sensor cadences (`1, 4, 16, 64`)
//!    and fused tile-local window lengths (`W in {1, 4, 16, 64, 256, 1024}`), including
//!    checks, cross-tile packets, changing external forcing, and aborted-window rollbacks.
//! 3. A bit-exact `FusedWindowExecutor` that executes tile-local SRAM bursts (single- or
//!    multi-threaded via `std::thread::scope`) and terminates/rolls back strictly at the
//!    earliest unresolved external cross-tile dependency or mandatory `FirstStop`.
//! 4. Explicit fault-injection flags for negative controls proving that omitting rollback
//!    or ignoring unresolved external dependencies breaks bit-exact parity.

use crate::fnv1a_64;
use std::collections::BTreeMap;
use std::fmt;
use std::mem::size_of;
use std::time::Instant;

/// R9 canonical century length: `100 * 365 * 86,400 * 20 = 63,072,000,000` ticks.
pub const R9_CENTURY_TICKS: u64 = 63_072_000_000;
/// R9 Blackwell Server Edition decimal peak memory bandwidth (`1,597 GB/s`).
pub const R9_BLACKWELL_BW_BYTES_PER_SEC: f64 = 1_597_000_000_000.0;
/// R9 60-second century ceiling: `1,597e9 * 60 / 63,072,000,000 = 1,519.2161339... B/tick`.
pub const R9_60S_BUDGET_BYTES_PER_TICK: f64 =
    (R9_BLACKWELL_BW_BYTES_PER_SEC * 60.0) / (R9_CENTURY_TICKS as f64);
/// R9 1-hour century ceiling: `1,597e9 * 3600 / 63,072,000,000 = 91,152.968... B/tick`.
pub const R9_3600S_BUDGET_BYTES_PER_TICK: f64 =
    (R9_BLACKWELL_BW_BYTES_PER_SEC * 3600.0) / (R9_CENTURY_TICKS as f64);
/// Canonical R9 learner cohort size.
pub const DEFAULT_NUM_TILES: usize = 64;
/// Wrela hardware tile-local SRAM budget cap (16 KiB).
pub const TILE_SRAM_BUDGET_BYTES: usize = 16_384;

/// Exact 48-byte sensory packet matching the R9 arithmetic (`64 * 48 B = 3,072 B/tick`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SensoryPacket48 {
    pub tick_lo: u32,
    pub tick_hi: u32,
    pub tile_id: u16,
    pub flags: u16,
    pub soil_moisture: i32,
    pub canal_water: i32,
    pub harvest_stock: i32,
    pub kiln_clay: i32,
    pub kiln_ceramic: i32,
    pub hazard_level: i32,
    pub boundary_flux_in: i32,
    pub energy_reserve: i32,
    pub acoustic_energy: i16,
    pub optical_luma: i16,
}

/// Exact 64-byte physical producer tile state.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileState {
    pub tile_id: u32,
    pub flags: u32,
    pub soil_moisture: i64,
    pub canal_water: i64,
    pub harvest_stock: i64,
    pub kiln_clay: i64,
    pub kiln_ceramic: i64,
    pub ambient_energy: i64,
    pub hazard_level: i32,
    pub last_rain: i32,
}

/// Exact 192-byte embodied learner state (SSM + mutable E-Prop weights + eligibility + RNG + ledger).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LearnerState {
    pub ssm_h: [i32; 8],
    pub weights: [i16; 32],
    pub elig: [i16; 32],
    pub rng_state: u64,
    pub metabolic_energy: i64,
    pub plasticity_updates: u64,
    pub last_prediction: i32,
    pub last_action: u8,
    pub alert_latch: u8,
    pub _pad: [u8; 2],
}

/// Exact 16-byte actuator command emitted by a learner back into its tile producer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActuatorCommand {
    pub kind: u8,
    pub target_delta_tile: u8,
    pub _pad: [u8; 2],
    pub amount: i32,
    pub energy_cost: i32,
    pub signal_payload: i32,
}

/// Exact 24-byte cross-tile causal packet (water spillover or acoustic/emissary signal).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CrossTilePacket {
    pub deliver_tick: u64,
    pub from_tile: u16,
    pub to_tile: u16,
    pub kind: u16,
    pub _pad: u16,
    pub water_amount: i32,
    pub signal_value: i32,
}

/// Exact 16-byte external forcing word for a tick (global weather/solar/thermal/revocation).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GlobalForcing16 {
    pub rain_delta: i32,
    pub solar_luma: i32,
    pub thermal_shock: i32,
    pub ext_stop_flag: u32,
}

/// Exact 16-byte per-tile external perturbation attached to a tick's changing input.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TilePerturbation16 {
    pub tile_id: u32,
    pub rain_delta: i32,
    pub thermal_delta: i32,
    pub stop_flag: u32,
}

const _: () = assert!(size_of::<SensoryPacket48>() == 48);
const _: () = assert!(size_of::<TileState>() == 64);
const _: () = assert!(size_of::<LearnerState>() == 192);
const _: () = assert!(size_of::<ActuatorCommand>() == 16);
const _: () = assert!(size_of::<CrossTilePacket>() == 24);
const _: () = assert!(size_of::<GlobalForcing16>() == 16);
const _: () = assert!(size_of::<TilePerturbation16>() == 16);

/// Total tile-local SRAM footprint required to keep `producer -> sensor -> learner -> actuator`
/// fused on-chip for one tile.
pub const PER_TILE_FUSED_SRAM_BYTES: usize = size_of::<TileState>()
    + size_of::<SensoryPacket48>()
    + size_of::<LearnerState>()
    + size_of::<ActuatorCommand>()
    + 256; // local outbox & scratch

const _: () = assert!(PER_TILE_FUSED_SRAM_BYTES <= TILE_SRAM_BUDGET_BYTES);

/// Actuator action codes.
pub const ACT_REST: u8 = 0;
pub const ACT_IRRIGATE: u8 = 1;
pub const ACT_HARVEST: u8 = 2;
pub const ACT_FIRE_KILN: u8 = 3;
pub const ACT_EMIT_SIGNAL: u8 = 4;

/// Cross-tile packet kind codes.
pub const PKT_WATER_SPILLOVER: u16 = 0;
pub const PKT_ACOUSTIC_SIGNAL: u16 = 1;

/// Mandatory E5 / S6 stop kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MandatoryStopKind {
    HazardThreshold = 0,
    EnergyDepletion = 1,
    ExternalRevocation = 2,
}

/// Canonical earliest mandatory stop (`FirstStop`), ordered lexicographically by
/// `(tick, tile_id, kind)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FirstStopEvent {
    pub tick: u64,
    pub tile_id: u16,
    pub kind: MandatoryStopKind,
}

/// Changing external forcing slice for a single world tick.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TickForcing {
    pub global: GlobalForcing16,
    /// Optional per-tile perturbations (sorted by `tile_id`); empty for broadcast-only ticks.
    pub tile_overrides: Vec<TilePerturbation16>,
    /// If `true`, DRAM accounting charges full per-tile forcing (`num_tiles * 16 B`) rather
    /// than compressed broadcast (`16 B + overrides`).
    pub dense_per_tile_forcing_stream: bool,
}

impl TickForcing {
    pub fn dram_read_bytes(&self, num_tiles: usize) -> u64 {
        if self.dense_per_tile_forcing_stream {
            (num_tiles * size_of::<GlobalForcing16>()) as u64
        } else {
            (size_of::<GlobalForcing16>()
                + self.tile_overrides.len() * size_of::<TilePerturbation16>()) as u64
        }
    }

    #[inline]
    pub fn tile_input(&self, tile_id: usize) -> (i32, i32, i32, bool) {
        let mut rain = self.global.rain_delta;
        let mut thermal = self.global.thermal_shock;
        let mut stop = self.global.ext_stop_flag != 0;
        let tid = tile_id as u32;
        for ov in &self.tile_overrides {
            if ov.tile_id == tid {
                rain = rain.saturating_add(ov.rain_delta);
                thermal = thermal.saturating_add(ov.thermal_delta);
                if ov.stop_flag != 0 {
                    stop = true;
                }
            }
        }
        (rain, self.global.solar_luma, thermal, stop)
    }
}

/// Exact integer conservation ledgers for the 64-tile coupled system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConservationLedgers {
    pub initial_water: i64,
    pub cumulative_rain_in: i64,
    pub initial_matter: i64,
    pub initial_energy: i64,
    pub total_cross_tile_packets_emitted: u64,
    pub total_cross_tile_packets_delivered: u64,
}

/// Physics & detector parameters (immutable across a run).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopParams {
    pub num_tiles: usize,
    /// Sensor/learner/actuator update cadence (`1, 4, 16, 64`). Producer physics runs every tick.
    pub sensor_cadence: u64,
    /// Canal water threshold above which excess water spills into neighbor tile `(i + 1) % N`.
    pub spillover_threshold: i64,
    /// Hazard level above which mandatory `HazardThreshold` `FirstStop` triggers.
    pub hazard_stop_threshold: i32,
    /// Minimum metabolic energy at or below which mandatory `EnergyDepletion` `FirstStop` triggers.
    pub energy_stop_floor: i64,
    /// Whether learners may emit acoustic cross-tile signals when `alert_latch` activates.
    pub enable_acoustic_signals: bool,
    /// Acoustic alert threshold on local hazard level.
    pub acoustic_alert_threshold: i32,
    /// Cross-tile delivery delay in ticks (must be >= 1 for strict causal ordering).
    pub cross_tile_delay: u64,
}

impl Default for LoopParams {
    fn default() -> Self {
        Self {
            num_tiles: DEFAULT_NUM_TILES,
            sensor_cadence: 1,
            spillover_threshold: 1_800,
            hazard_stop_threshold: 1_000,
            energy_stop_floor: 50,
            enable_acoustic_signals: true,
            acoustic_alert_threshold: 220,
            cross_tile_delay: 1,
        }
    }
}

/// Full canonical simulation state (producer tiles + embodied learners + ledgers + transit queue).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SystemState {
    pub tick: u64,
    pub tiles: Vec<TileState>,
    pub learners: Vec<LearnerState>,
    pub ledgers: ConservationLedgers,
    /// In-flight cross-tile packets sorted by `(deliver_tick, from_tile, to_tile, kind)`.
    pub transit_queue: Vec<CrossTilePacket>,
}

impl SystemState {
    /// Deterministic pure-integer initialization for `num_tiles` coupled producer-learner tiles.
    pub fn new(num_tiles: usize, seed: u64) -> Self {
        let mut tiles = Vec::with_capacity(num_tiles);
        let mut learners = Vec::with_capacity(num_tiles);
        let mut initial_water = 0i64;
        let mut initial_matter = 0i64;
        let mut initial_energy = 0i64;

        for i in 0..num_tiles {
            let mix = splitmix64(seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let soil = 800 + ((mix & 0xFF) as i64);
            let canal = 600 + (((mix >> 8) & 0xFF) as i64);
            let clay = 200 + (((mix >> 16) & 0x3F) as i64);
            let ambient = 50_000 + (((mix >> 24) & 0xFFF) as i64);
            let metabolic = 4_000 + (((mix >> 36) & 0x1FF) as i64);

            initial_water += soil + canal;
            initial_matter += clay;
            initial_energy += ambient + metabolic;

            tiles.push(TileState {
                tile_id: i as u32,
                flags: 0,
                soil_moisture: soil,
                canal_water: canal,
                harvest_stock: 100,
                kiln_clay: clay,
                kiln_ceramic: 0,
                ambient_energy: ambient,
                hazard_level: 10 + ((i % 7) as i32),
                last_rain: 0,
            });

            let mut weights = [0i16; 32];
            let mut rng = splitmix64(mix ^ 0xA5A5_5A5A_1234_5678);
            for w in &mut weights {
                rng = splitmix64(rng);
                *w = ((rng & 0x7F) as i16) - 64;
            }
            learners.push(LearnerState {
                ssm_h: [0; 8],
                weights,
                elig: [0; 32],
                rng_state: rng,
                metabolic_energy: metabolic,
                plasticity_updates: 0,
                last_prediction: 0,
                last_action: ACT_REST,
                alert_latch: 0,
                _pad: [0; 2],
            });
        }

        Self {
            tick: 0,
            tiles,
            learners,
            ledgers: ConservationLedgers {
                initial_water,
                cumulative_rain_in: 0,
                initial_matter,
                initial_energy,
                total_cross_tile_packets_emitted: 0,
                total_cross_tile_packets_delivered: 0,
            },
            transit_queue: Vec::new(),
        }
    }

    /// Exact conservation drift check across water, matter, and energy (all must equal 0).
    pub fn conservation_drifts(&self) -> (i64, i64, i64) {
        let mut water = 0i64;
        let mut matter = 0i64;
        let mut energy = 0i64;
        for t in &self.tiles {
            water += t.soil_moisture + t.canal_water;
            matter += t.kiln_clay + t.kiln_ceramic;
            energy += t.ambient_energy;
        }
        for l in &self.learners {
            energy += l.metabolic_energy;
        }
        for p in &self.transit_queue {
            water += p.water_amount as i64;
        }
        let water_drift = water - (self.ledgers.initial_water + self.ledgers.cumulative_rain_in);
        let matter_drift = matter - self.ledgers.initial_matter;
        let energy_drift = energy - self.ledgers.initial_energy;
        (water_drift, matter_drift, energy_drift)
    }

    /// Canonical FNV-1a-64 digest over every byte of `SystemState` (tiles, learners, RNG,
    /// plasticity weights, eligibilities, ledgers, and sorted transit queue).
    pub fn canonical_hash(&self) -> u64 {
        let mut buf = Vec::with_capacity(
            64 + self.tiles.len() * 64 + self.learners.len() * 192 + self.transit_queue.len() * 24,
        );
        buf.extend_from_slice(&self.tick.to_le_bytes());
        buf.extend_from_slice(&self.ledgers.initial_water.to_le_bytes());
        buf.extend_from_slice(&self.ledgers.cumulative_rain_in.to_le_bytes());
        buf.extend_from_slice(&self.ledgers.initial_matter.to_le_bytes());
        buf.extend_from_slice(&self.ledgers.initial_energy.to_le_bytes());
        buf.extend_from_slice(&self.ledgers.total_cross_tile_packets_emitted.to_le_bytes());
        buf.extend_from_slice(&self.ledgers.total_cross_tile_packets_delivered.to_le_bytes());
        for t in &self.tiles {
            buf.extend_from_slice(&t.tile_id.to_le_bytes());
            buf.extend_from_slice(&t.flags.to_le_bytes());
            buf.extend_from_slice(&t.soil_moisture.to_le_bytes());
            buf.extend_from_slice(&t.canal_water.to_le_bytes());
            buf.extend_from_slice(&t.harvest_stock.to_le_bytes());
            buf.extend_from_slice(&t.kiln_clay.to_le_bytes());
            buf.extend_from_slice(&t.kiln_ceramic.to_le_bytes());
            buf.extend_from_slice(&t.ambient_energy.to_le_bytes());
            buf.extend_from_slice(&t.hazard_level.to_le_bytes());
            buf.extend_from_slice(&t.last_rain.to_le_bytes());
        }
        for l in &self.learners {
            for h in l.ssm_h {
                buf.extend_from_slice(&h.to_le_bytes());
            }
            for w in l.weights {
                buf.extend_from_slice(&w.to_le_bytes());
            }
            for e in l.elig {
                buf.extend_from_slice(&e.to_le_bytes());
            }
            buf.extend_from_slice(&l.rng_state.to_le_bytes());
            buf.extend_from_slice(&l.metabolic_energy.to_le_bytes());
            buf.extend_from_slice(&l.plasticity_updates.to_le_bytes());
            buf.extend_from_slice(&l.last_prediction.to_le_bytes());
            buf.push(l.last_action);
            buf.push(l.alert_latch);
        }
        buf.extend_from_slice(&(self.transit_queue.len() as u64).to_le_bytes());
        for p in &self.transit_queue {
            buf.extend_from_slice(&p.deliver_tick.to_le_bytes());
            buf.extend_from_slice(&p.from_tile.to_le_bytes());
            buf.extend_from_slice(&p.to_tile.to_le_bytes());
            buf.extend_from_slice(&p.kind.to_le_bytes());
            buf.extend_from_slice(&p.water_amount.to_le_bytes());
            buf.extend_from_slice(&p.signal_value.to_le_bytes());
        }
        fnv1a_64(&buf)
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn clamp_i32(v: i64, lo: i32, hi: i32) -> i32 {
    v.clamp(lo as i64, hi as i64) as i32
}

#[inline]
fn clamp_i16(v: i64, lo: i16, hi: i16) -> i16 {
    v.clamp(lo as i64, hi as i64) as i16
}

/// Output of a single pure-integer tile step (deterministic, zero-float, zero global access).
#[derive(Clone, Debug)]
pub(crate) struct SingleTileStepOut {
    pub(crate) rain_added: i64,
    pub(crate) emitted_packets: Vec<CrossTilePacket>,
    pub(crate) stop: Option<MandatoryStopKind>,
    pub(crate) sensor_ran: bool,
}

/// Pure-integer single-tile `producer -> SensoryPacket48 -> learner -> actuator -> FirstStop`
/// transition function. Shared identically by serial reference, lockstep fused windows, and
/// asynchronous causal-horizon stepping.
#[inline]
pub(crate) fn step_single_tile(
    tile: &mut TileState,
    learner: &mut LearnerState,
    tick: u64,
    rain_in: i32,
    solar_luma: i32,
    thermal_shock: i32,
    ext_stop: bool,
    incoming_water: i32,
    incoming_signal: i32,
    params: &LoopParams,
) -> SingleTileStepOut {
    let mut emitted_packets = Vec::new();
    let rain_clamped = rain_in.max(0) as i64;

    // 1. Producer physical update (conserved water + hazard dynamics + incoming boundary flux)
    tile.canal_water += rain_clamped + (incoming_water as i64);
    tile.last_rain = rain_clamped as i32;

    // Natural passive seepage from canal to soil (strictly zero-sum)
    let seep = (tile.canal_water / 64).min(12).max(0);
    tile.canal_water -= seep;
    tile.soil_moisture += seep;

    // Hazard dynamics respond to thermal shock, incoming acoustic alert, and moisture damping
    let cooling = ((tile.soil_moisture / 256).min(12)) as i32;
    let raw_hazard = (tile.hazard_level as i64)
        + (thermal_shock as i64)
        + ((incoming_signal as i64) / 4)
        - (cooling as i64)
        + ((rain_clamped > 40) as i64 * 3);
    tile.hazard_level = clamp_i32(raw_hazard, 0, 10_000);

    // Spillover check: physical excess canal water spills to neighbor `(tile + 1) % N`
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

    // 2. Sensor -> Learner -> Actuator loop (runs when `tick % sensor_cadence == 0`)
    let cadence = params.sensor_cadence.max(1);
    let sensor_ran = (tick % cadence) == 0;
    if sensor_ran {
        let pkt = SensoryPacket48 {
            tick_lo: (tick & 0xFFFF_FFFF) as u32,
            tick_hi: (tick >> 32) as u32,
            tile_id: tile.tile_id as u16,
            flags: tile.flags as u16,
            soil_moisture: clamp_i32(tile.soil_moisture, i32::MIN, i32::MAX),
            canal_water: clamp_i32(tile.canal_water, i32::MIN, i32::MAX),
            harvest_stock: clamp_i32(tile.harvest_stock, i32::MIN, i32::MAX),
            kiln_clay: clamp_i32(tile.kiln_clay, i32::MIN, i32::MAX),
            kiln_ceramic: clamp_i32(tile.kiln_ceramic, i32::MIN, i32::MAX),
            hazard_level: tile.hazard_level,
            boundary_flux_in: incoming_water.saturating_add(incoming_signal),
            energy_reserve: clamp_i32(learner.metabolic_energy, i32::MIN, i32::MAX),
            acoustic_energy: clamp_i16(incoming_signal as i64, i16::MIN, i16::MAX),
            optical_luma: clamp_i16(solar_luma as i64, i16::MIN, i16::MAX),
        };

        // 2a. Learner SSM recurrent update (8 integer channels)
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
            let decay = (learner.ssm_h[c] as i64 * 7) >> 3;
            let drive = (obs[c] as i64 * (learner.weights[c] as i64)) >> 7;
            learner.ssm_h[c] = clamp_i32(decay + drive, -32_768, 32_768);
        }

        // 2b. Linear readout over 4 action scores (4 x 8 = 32 weights) + deterministic RNG jitter
        learner.rng_state = splitmix64(learner.rng_state ^ tick.wrapping_mul(0x517C_C1B7_2722_0A95));
        let mut scores = [0i64; 4];
        for a in 0..4 {
            let mut acc = 0i64;
            let base = a * 8;
            for c in 0..8 {
                acc += (learner.ssm_h[c] as i64) * (learner.weights[base + c] as i64);
            }
            let jitter = (((learner.rng_state >> (a * 16)) & 0x3F) as i64) - 32;
            scores[a] = (acc >> 8) + jitter;
        }

        // Prediction + TD-style surprise target (predicting next-step local moisture/hazard balance)
        let pred = clamp_i32((scores[0] + scores[1]) >> 1, -16_384, 16_384);
        let target = clamp_i32(
            (pkt.soil_moisture as i64) - (pkt.hazard_level as i64 * 2),
            -16_384,
            16_384,
        );
        let td_err = clamp_i32((target as i64) - (learner.last_prediction as i64), -512, 512);
        learner.last_prediction = pred;

        // 2c. Online E-Prop eligibility decay & integer plasticity update (all 32 weights)
        let err_step = td_err >> 5;
        for idx in 0..32 {
            let h_val = learner.ssm_h[idx & 7] >> 6;
            let new_e = ((learner.elig[idx] as i64 * 3) >> 2) + (h_val as i64);
            learner.elig[idx] = clamp_i16(new_e, -256, 256);
            let dw = ((learner.elig[idx] as i64) * (err_step as i64)) >> 7;
            learner.weights[idx] = clamp_i16((learner.weights[idx] as i64) + dw, -512, 512);
        }
        learner.plasticity_updates += 1;

        // 2d. Action selection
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

        // 3. Actuator application (strictly conserved water, matter, and energy!)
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

    // 4. Mandatory E5 / S6 FirstStop detectors (checked on EVERY tick!)
    let stop = if tile.hazard_level >= params.hazard_stop_threshold {
        Some(MandatoryStopKind::HazardThreshold)
    } else if learner.metabolic_energy <= params.energy_stop_floor {
        Some(MandatoryStopKind::EnergyDepletion)
    } else if ext_stop {
        Some(MandatoryStopKind::ExternalRevocation)
    } else {
        None
    };

    SingleTileStepOut {
        rain_added: rain_clamped,
        emitted_packets,
        stop,
        sensor_ran,
    }
}

/// Detailed DRAM traffic breakdown (exact bytes crossing off-chip device memory).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DramTrafficStats {
    /// Sensory packet write-only traffic (`64 * 48 B = 3,072 B/tick` unfused at cadence=1).
    pub sensory_packet_write_only_bytes: u64,
    /// Total sensory packet DRAM traffic (write + read when unfused; `0` inside fused SRAM).
    pub sensory_packet_rw_bytes: u64,
    /// Producer `TileState` DRAM load + store bytes at DRAM boundaries.
    pub tile_state_bytes: u64,
    /// Embodied `LearnerState` DRAM load + store bytes at DRAM boundaries.
    pub learner_state_bytes: u64,
    /// `ActuatorCommand` DRAM write + read bytes (nonzero when unfused; `0` inside fused SRAM).
    pub actuator_cmd_bytes: u64,
    /// External changing input / forcing stream bytes read from DRAM.
    pub external_forcing_bytes: u64,
    /// Cross-tile causal packet DRAM write + read bytes.
    pub cross_tile_packet_bytes: u64,
    /// Global barrier, dependency-check, and `FirstStop` reduction metadata bytes.
    pub barrier_and_check_bytes: u64,
    /// Rollback reload DRAM bytes caused by aborted/truncated speculative windows.
    pub rollback_bytes: u64,
    /// Optional off-chip weight-slab streaming bytes (`extra_offchip_weight_bytes_per_learner`).
    pub offchip_weight_stream_bytes: u64,
}

impl DramTrafficStats {
    pub fn total_dram_bytes(&self) -> u64 {
        self.sensory_packet_rw_bytes
            + self.tile_state_bytes
            + self.learner_state_bytes
            + self.actuator_cmd_bytes
            + self.external_forcing_bytes
            + self.cross_tile_packet_bytes
            + self.barrier_and_check_bytes
            + self.rollback_bytes
            + self.offchip_weight_stream_bytes
    }

    pub fn effective_bytes_per_tick(&self, committed_ticks: u64) -> f64 {
        if committed_ticks == 0 {
            0.0
        } else {
            (self.total_dram_bytes() as f64) / (committed_ticks as f64)
        }
    }
}

/// Execution counters including checks, barriers, aborts, and wall time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WindowExecStats {
    pub window_len_configured: usize,
    pub num_threads: usize,
    pub total_windows_launched: u64,
    pub clean_full_windows: u64,
    pub aborted_for_ext_dep: u64,
    pub aborted_for_first_stop: u64,
    pub pre_bounded_for_inflight_dep: u64,
    pub window_barriers: u64,
    pub committed_tile_ticks: u64,
    pub aborted_speculative_tile_ticks: u64,
    pub rollback_replay_tile_ticks: u64,
    pub sensor_updates_executed: u64,
    pub cross_tile_packets_emitted: u64,
    pub wall_time_us: u64,
    pub dram: DramTrafficStats,
}

impl WindowExecStats {
    pub fn effective_mean_window(&self, committed_ticks: u64) -> f64 {
        if self.window_barriers == 0 {
            0.0
        } else {
            (committed_ticks as f64) / (self.window_barriers as f64)
        }
    }

    pub fn wasted_speculative_fraction(&self) -> f64 {
        let total = self.committed_tile_ticks + self.aborted_speculative_tile_ticks;
        if total == 0 {
            0.0
        } else {
            (self.aborted_speculative_tile_ticks as f64) / (total as f64)
        }
    }
}

/// Full verifiable execution result returned by BOTH serial and fused window runners.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopRunOutput {
    pub final_state: SystemState,
    pub committed_ticks: u64,
    pub first_stop: Option<FirstStopEvent>,
    pub earliest_cross_tile_event: Option<CrossTilePacket>,
    pub earliest_plasticity_tick: Option<u64>,
    pub event_log_hash: u64,
    pub state_hash: u64,
    pub stats: WindowExecStats,
}

/// Configuration for `FusedWindowExecutor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusedWindowConfig {
    /// Fused tile-local SRAM window length (`W in {1, 4, 16, 64, 256, 1024}`).
    pub window_len: usize,
    /// Worker thread count (`1` for single-threaded fused, `2..=8` for `std::thread::scope`).
    pub num_threads: usize,
    /// Optional off-chip weight bytes streamed per learner per sensor update (default `0` for
    /// SRAM-resident compact learners; nonzero tests R9 non-SRAM weight-slab streaming).
    pub extra_offchip_weight_bytes_per_learner: u64,
    /// Negative-control fault injection: skip rollback on mid-window cross-tile arrival.
    pub inject_ignore_ext_dep_bug: bool,
    /// Negative-control fault injection: skip rollback on mid-window `FirstStop`.
    pub inject_skip_first_stop_rollback_bug: bool,
}

impl Default for FusedWindowConfig {
    fn default() -> Self {
        Self {
            window_len: 64,
            num_threads: 1,
            extra_offchip_weight_bytes_per_learner: 0,
            inject_ignore_ext_dep_bug: false,
            inject_skip_first_stop_rollback_bug: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FusedWindowError {
    ZeroWindowLength,
    ZeroThreads,
    TileCountMismatch { state: usize, params: usize },
}

impl fmt::Display for FusedWindowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroWindowLength => write!(f, "window_len must be >= 1"),
            Self::ZeroThreads => write!(f, "num_threads must be >= 1"),
            Self::TileCountMismatch { state, params } => {
                write!(f, "state tile count {state} != params.num_tiles {params}")
            }
        }
    }
}

/// Exact serial reference runner (`W = 1`, unfused DRAM traffic baseline).
///
/// Advances one world tick at a time across all `N` tiles with full unfused DRAM traffic
/// accounting (`producer -> DRAM(48B) -> learner -> DRAM(16B) -> actuator`) so both exact
/// state/event reference and unfused R9 DRAM traffic are measured directly.
pub fn run_serial_unfused(
    initial: &SystemState,
    forcings: &[TickForcing],
    params: &LoopParams,
    extra_offchip_weight_bytes_per_learner: u64,
) -> LoopRunOutput {
    let t0 = Instant::now();
    let mut state = initial.clone();
    let n = state.tiles.len();
    let mut stats = WindowExecStats {
        window_len_configured: 1,
        num_threads: 1,
        ..Default::default()
    };
    let mut committed_ticks = 0u64;
    let mut first_stop: Option<FirstStopEvent> = None;
    let mut earliest_cross_tile_event: Option<CrossTilePacket> = None;
    let mut earliest_plasticity_tick: Option<u64> = None;
    let mut event_bytes = Vec::new();

    for forcing in forcings {
        let tick = state.tick;
        // Partition transit queue: deliver all packets due at `tick`
        let mut incoming_water = vec![0i32; n];
        let mut incoming_signal = vec![0i32; n];
        let mut remaining_queue = Vec::with_capacity(state.transit_queue.len());
        let mut delivered_this_tick = 0u64;
        for pkt in state.transit_queue.drain(..) {
            if pkt.deliver_tick == tick {
                let dst = pkt.to_tile as usize;
                incoming_water[dst] = incoming_water[dst].saturating_add(pkt.water_amount);
                incoming_signal[dst] = incoming_signal[dst].saturating_add(pkt.signal_value);
                delivered_this_tick += 1;
            } else {
                remaining_queue.push(pkt);
            }
        }
        state.transit_queue = remaining_queue;
        state.ledgers.total_cross_tile_packets_delivered += delivered_this_tick;
        stats.dram.cross_tile_packet_bytes +=
            delivered_this_tick * (size_of::<CrossTilePacket>() as u64);

        // External forcing read
        stats.dram.external_forcing_bytes += forcing.dram_read_bytes(n);

        // Unfused per-tick DRAM traffic:
        // Producer reads + writes TileState (64 B * 2 per tile)
        stats.dram.tile_state_bytes += (n * size_of::<TileState>() * 2) as u64;
        // Global per-tick FirstStop + ledger barrier metadata (16 B per tile)
        stats.dram.barrier_and_check_bytes += (n * 16) as u64;

        let mut tick_emitted = Vec::new();
        let mut tick_stop: Option<FirstStopEvent> = None;
        let mut tick_sensor_runs = 0u64;

        for i in 0..n {
            let (rain_in, solar, thermal, ext_stop) = forcing.tile_input(i);
            let out = step_single_tile(
                &mut state.tiles[i],
                &mut state.learners[i],
                tick,
                rain_in,
                solar,
                thermal,
                ext_stop,
                incoming_water[i],
                incoming_signal[i],
                params,
            );
            state.ledgers.cumulative_rain_in += out.rain_added;
            if out.sensor_ran {
                tick_sensor_runs += 1;
                if earliest_plasticity_tick.is_none() {
                    earliest_plasticity_tick = Some(tick);
                }
            }
            for pkt in out.emitted_packets {
                tick_emitted.push(pkt);
            }
            if let Some(kind) = out.stop {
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

        if tick_sensor_runs > 0 {
            // Exact R9 unfused sensory packet accounting: 48 B write + 48 B read per active learner
            let pkt_w = tick_sensor_runs * (size_of::<SensoryPacket48>() as u64);
            stats.dram.sensory_packet_write_only_bytes += pkt_w;
            stats.dram.sensory_packet_rw_bytes += pkt_w * 2;
            // Unfused learner state load + store (192 B * 2 per active learner)
            stats.dram.learner_state_bytes +=
                tick_sensor_runs * (size_of::<LearnerState>() as u64) * 2;
            // Unfused actuator command write + read (16 B * 2 per active learner)
            stats.dram.actuator_cmd_bytes +=
                tick_sensor_runs * (size_of::<ActuatorCommand>() as u64) * 2;
            stats.dram.offchip_weight_stream_bytes +=
                tick_sensor_runs * extra_offchip_weight_bytes_per_learner;
            stats.sensor_updates_executed += tick_sensor_runs;
        }

        // Record emitted cross-tile packets deterministically
        tick_emitted.sort();
        for pkt in tick_emitted {
            if earliest_cross_tile_event.is_none() {
                earliest_cross_tile_event = Some(pkt);
            }
            record_packet_bytes(&pkt, &mut event_bytes);
            state.transit_queue.push(pkt);
            state.ledgers.total_cross_tile_packets_emitted += 1;
            stats.cross_tile_packets_emitted += 1;
            stats.dram.cross_tile_packet_bytes += size_of::<CrossTilePacket>() as u64;
        }
        state.transit_queue.sort();

        state.tick = tick + 1;
        committed_ticks += 1;
        stats.total_windows_launched += 1;
        stats.clean_full_windows += 1;
        stats.window_barriers += 1;
        stats.committed_tile_ticks += n as u64;

        if let Some(ev) = tick_stop {
            record_stop_bytes(&ev, &mut event_bytes);
            first_stop = Some(ev);
            break;
        }
    }

    stats.wall_time_us = t0.elapsed().as_micros().max(1) as u64;
    let state_hash = state.canonical_hash();
    let event_log_hash = fnv1a_64(&event_bytes);

    LoopRunOutput {
        final_state: state,
        committed_ticks,
        first_stop,
        earliest_cross_tile_event,
        earliest_plasticity_tick,
        event_log_hash,
        state_hash,
        stats,
    }
}

/// Result of one tile executing a fused SRAM burst over `[start_tick, start_tick + burst_len)`.
struct TileBurstResult {
    tile: TileState,
    learner: LearnerState,
    ticks_executed: usize,
    rain_added: i64,
    sensor_runs: u64,
    earliest_plasticity_tick: Option<u64>,
    emitted_packets: Vec<CrossTilePacket>,
    local_stop: Option<FirstStopEvent>,
}

/// Run a single tile's fused SRAM burst over `window_forcings` starting at `start_tick`.
/// Packets already scheduled in `initial_in_water[0]` / `initial_in_signal[0]` are consumed
/// strictly on the first tick (`offset == 0`) because `window_len` is pre-bounded by any
/// already-in-flight packets at ticks `> start_tick`.
fn run_tile_sram_burst(
    mut tile: TileState,
    mut learner: LearnerState,
    start_tick: u64,
    window_forcings: &[TickForcing],
    init_in_water: i32,
    init_in_signal: i32,
    params: &LoopParams,
    cap_on_local_emit: bool,
) -> TileBurstResult {
    let tid = tile.tile_id as usize;
    let mut rain_added = 0i64;
    let mut sensor_runs = 0u64;
    let mut earliest_plasticity_tick = None;
    let mut emitted_packets = Vec::new();
    let mut local_stop = None;
    let mut ticks_executed = 0usize;
    let mut local_limit = window_forcings.len();

    for (offset, forcing) in window_forcings.iter().enumerate() {
        if offset >= local_limit {
            break;
        }
        let tick = start_tick + (offset as u64);
        let (in_w, in_s) = if offset == 0 {
            (init_in_water, init_in_signal)
        } else {
            (0, 0)
        };
        let (rain_in, solar, thermal, ext_stop) = forcing.tile_input(tid);
        let out = step_single_tile(
            &mut tile,
            &mut learner,
            tick,
            rain_in,
            solar,
            thermal,
            ext_stop,
            in_w,
            in_s,
            params,
        );
        ticks_executed += 1;
        rain_added += out.rain_added;
        if out.sensor_ran {
            sensor_runs += 1;
            if earliest_plasticity_tick.is_none() {
                earliest_plasticity_tick = Some(tick);
            }
        }
        if !out.emitted_packets.is_empty() {
            if cap_on_local_emit {
                for pkt in &out.emitted_packets {
                    let dep_offset = pkt.deliver_tick.saturating_sub(start_tick) as usize;
                    if dep_offset < local_limit {
                        local_limit = dep_offset;
                    }
                }
            }
            emitted_packets.extend(out.emitted_packets);
        }
        if let Some(kind) = out.stop {
            local_stop = Some(FirstStopEvent {
                tick,
                tile_id: tile.tile_id as u16,
                kind,
            });
            // Stop local SRAM burst immediately at own FirstStop!
            break;
        }
    }

    TileBurstResult {
        tile,
        learner,
        ticks_executed,
        rain_added,
        sensor_runs,
        earliest_plasticity_tick,
        emitted_packets,
        local_stop,
    }
}

/// Fused producer/consumer tile-local time-window executor.
///
/// Inside each window of up to `W` ticks, each tile runs its full
/// `producer -> SensoryPacket48 -> learner (SSM + E-Prop + RNG) -> actuator` loop strictly
/// in tile-local SRAM (`PER_TILE_FUSED_SRAM_BYTES = 576 B <= 16,384 B`).
/// At the window barrier, execution commits ONLY the causally valid prefix strictly before
/// the earliest unresolved cross-tile dependency or through the earliest `FirstStop`; any
/// tiles that speculated past the causal cut roll back cleanly to their pre-window checkpoint
/// and replay only the exact valid prefix.
pub struct FusedWindowExecutor {
    pub config: FusedWindowConfig,
}

impl FusedWindowExecutor {
    pub fn new(config: FusedWindowConfig) -> Result<Self, FusedWindowError> {
        if config.window_len == 0 {
            return Err(FusedWindowError::ZeroWindowLength);
        }
        if config.num_threads == 0 {
            return Err(FusedWindowError::ZeroThreads);
        }
        Ok(Self { config })
    }

    pub fn run(
        &self,
        initial: &SystemState,
        forcings: &[TickForcing],
        params: &LoopParams,
    ) -> Result<LoopRunOutput, FusedWindowError> {
        let n = initial.tiles.len();
        if n != params.num_tiles {
            return Err(FusedWindowError::TileCountMismatch {
                state: n,
                params: params.num_tiles,
            });
        }

        let t0 = Instant::now();
        let mut state = initial.clone();
        let mut stats = WindowExecStats {
            window_len_configured: self.config.window_len,
            num_threads: self.config.num_threads,
            ..Default::default()
        };
        let mut committed_ticks = 0u64;
        let mut first_stop: Option<FirstStopEvent> = None;
        let mut earliest_cross_tile_event: Option<CrossTilePacket> = None;
        let mut earliest_plasticity_tick: Option<u64> = None;
        let mut event_bytes = Vec::new();
        let mut cursor = 0usize;

        while cursor < forcings.len() {
            let start_tick = state.tick;
            let remaining = forcings.len() - cursor;

            // 1. Deliver all in-flight packets scheduled for `start_tick` and check the
            //    earliest ALREADY-in-flight packet strictly after `start_tick`.
            let mut init_in_water = vec![0i32; n];
            let mut init_in_signal = vec![0i32; n];
            let mut next_inflight_tick: Option<u64> = None;
            let mut kept_queue = Vec::with_capacity(state.transit_queue.len());
            let mut delivered_now = 0u64;

            for pkt in state.transit_queue.drain(..) {
                if pkt.deliver_tick == start_tick {
                    let dst = pkt.to_tile as usize;
                    init_in_water[dst] = init_in_water[dst].saturating_add(pkt.water_amount);
                    init_in_signal[dst] = init_in_signal[dst].saturating_add(pkt.signal_value);
                    delivered_now += 1;
                } else {
                    if pkt.deliver_tick > start_tick {
                        next_inflight_tick = match next_inflight_tick {
                            None => Some(pkt.deliver_tick),
                            Some(cur) => Some(cur.min(pkt.deliver_tick)),
                        };
                    }
                    kept_queue.push(pkt);
                }
            }
            state.transit_queue = kept_queue;
            state.ledgers.total_cross_tile_packets_delivered += delivered_now;
            stats.dram.cross_tile_packet_bytes +=
                delivered_now * (size_of::<CrossTilePacket>() as u64);

            // Bound planned window by remaining forcing length and already-known in-flight arrival
            let mut planned_len = self.config.window_len.min(remaining);
            if let Some(arr_tick) = next_inflight_tick {
                let gap = (arr_tick - start_tick) as usize;
                if gap < planned_len && !self.config.inject_ignore_ext_dep_bug {
                    planned_len = gap.max(1);
                    stats.pre_bounded_for_inflight_dep += 1;
                }
            }

            let window_slice = &forcings[cursor..cursor + planned_len];
            let has_sensor_in_planned =
                window_contains_sensor_tick(start_tick, planned_len, params.sensor_cadence);

            // Charge window-entry DRAM reads: tile (+ learner when sensor runs in window) once per window!
            stats.dram.tile_state_bytes += (n * size_of::<TileState>()) as u64;
            if has_sensor_in_planned {
                stats.dram.learner_state_bytes += (n * size_of::<LearnerState>()) as u64;
            }

            // 2. Execute tile-local SRAM bursts (optionally parallel across threads)
            let burst_results = self.execute_tiles_burst(
                &state.tiles,
                &state.learners,
                start_tick,
                window_slice,
                &init_in_water,
                &init_in_signal,
                params,
            );

            stats.total_windows_launched += 1;
            stats.window_barriers += 1;
            // Global window barrier & dependency/stop check metadata (16 B per tile)
            stats.dram.barrier_and_check_bytes += (n * 16) as u64;

            // 3. Global causal barrier: find earliest unresolved cross-tile delivery AND
            //    earliest mandatory FirstStop across all N tiles!
            let window_end_tick = start_tick + (planned_len as u64);
            let mut earliest_mid_dep_tick: Option<u64> = None;
            let mut earliest_stop: Option<FirstStopEvent> = None;

            for res in &burst_results {
                if let Some(ev) = res.local_stop {
                    if earliest_stop.is_none() || Some(ev) < earliest_stop {
                        earliest_stop = Some(ev);
                    }
                }
                for pkt in &res.emitted_packets {
                    if pkt.deliver_tick < window_end_tick {
                        earliest_mid_dep_tick = match earliest_mid_dep_tick {
                            None => Some(pkt.deliver_tick),
                            Some(cur) => Some(cur.min(pkt.deliver_tick)),
                        };
                    }
                }
            }

            // Determine exact causally valid commit prefix `commit_len`:
            // - If an unresolved mid-window cross-tile dependency arrives at `t_dep <= t_stop`:
            //   every tick strictly before `t_dep` is causally valid; ticks `>= t_dep` MUST roll back!
            // - Else if `FirstStop` fires at `t_stop < t_dep`:
            //   ticks `[start_tick, t_stop]` inclusive are causally valid; ticks `> t_stop` roll back!
            // - Else: full `planned_len` commits cleanly!
            enum CutReason {
                CleanFull,
                UnresolvedExtDep,
                MandatoryFirstStop(FirstStopEvent),
            }

            let (commit_len, cut_reason) = match (earliest_mid_dep_tick, earliest_stop) {
                (Some(t_dep), Some(stop_ev))
                    if t_dep <= stop_ev.tick && !self.config.inject_ignore_ext_dep_bug =>
                {
                    ((t_dep - start_tick) as usize, CutReason::UnresolvedExtDep)
                }
                (Some(t_dep), None) if !self.config.inject_ignore_ext_dep_bug => {
                    ((t_dep - start_tick) as usize, CutReason::UnresolvedExtDep)
                }
                (_, Some(stop_ev)) if !self.config.inject_skip_first_stop_rollback_bug => (
                    ((stop_ev.tick - start_tick) + 1) as usize,
                    CutReason::MandatoryFirstStop(stop_ev),
                ),
                (_, Some(stop_ev)) => {
                    // Fault-injection negative control: skip rollback on FirstStop!
                    (planned_len, CutReason::MandatoryFirstStop(stop_ev))
                }
                (None, None) => (planned_len, CutReason::CleanFull),
                (Some(_), None) => {
                    // Fault-injection negative control: ignore mid-window cross-tile dep!
                    (planned_len, CutReason::CleanFull)
                }
            };

            let commit_slice = &forcings[cursor..cursor + commit_len];
            // Charge committed forcing bytes to external_forcing_bytes, and discarded speculative
            // forcing reads (`window_slice[commit_len..]`) honestly to rollback_bytes!
            for f in commit_slice {
                stats.dram.external_forcing_bytes += f.dram_read_bytes(n);
            }
            for f in &window_slice[commit_len..] {
                stats.dram.rollback_bytes += f.dram_read_bytes(n);
            }
            let mut emitted_valid = Vec::new();
            let mut tiles_rolled_back = 0u64;

            // 4. Commit or rollback+replay per tile cleanly
            let mut final_results: Vec<TileBurstResult> = Vec::with_capacity(n);
            for (i, res) in burst_results.into_iter().enumerate() {
                if res.ticks_executed == commit_len {
                    // This tile executed the EXACT valid prefix — commit directly with zero replay!
                    final_results.push(res);
                } else {
                    // Tile speculated past `commit_len`: charge wasted speculative ticks & rollback
                    // DRAM reload, then replay strictly the exact causal prefix `commit_len`!
                    tiles_rolled_back += 1;
                    stats.aborted_speculative_tile_ticks +=
                        res.ticks_executed.saturating_sub(commit_len) as u64;
                    stats.rollback_replay_tile_ticks += commit_len as u64;
                    // Charge DRAM checkpoint reload of TileState + LearnerState + offchip weight replay
                    stats.dram.rollback_bytes +=
                        (size_of::<TileState>() + size_of::<LearnerState>()) as u64;
                    // Charge off-chip weight streaming for the discarded speculative sensor runs too!
                    stats.dram.offchip_weight_stream_bytes +=
                        res.sensor_runs * self.config.extra_offchip_weight_bytes_per_learner;

                    let replayed = run_tile_sram_burst(
                        state.tiles[i],
                        state.learners[i],
                        start_tick,
                        commit_slice,
                        init_in_water[i],
                        init_in_signal[i],
                        params,
                        false,
                    );
                    final_results.push(replayed);
                }
            }

            match cut_reason {
                CutReason::CleanFull => {
                    stats.clean_full_windows += 1;
                }
                CutReason::UnresolvedExtDep => {
                    stats.aborted_for_ext_dep += 1;
                }
                CutReason::MandatoryFirstStop(_) => {
                    if tiles_rolled_back > 0 {
                        stats.aborted_for_first_stop += 1;
                    } else {
                        stats.clean_full_windows += 1;
                    }
                }
            }

            // Apply committed results to global state & charge window-exit DRAM stores!
            let mut window_sensor_runs = 0u64;
            for (i, res) in final_results.into_iter().enumerate() {
                state.tiles[i] = res.tile;
                state.learners[i] = res.learner;
                state.ledgers.cumulative_rain_in += res.rain_added;
                window_sensor_runs += res.sensor_runs;
                if let Some(pt) = res.earliest_plasticity_tick {
                    earliest_plasticity_tick = match earliest_plasticity_tick {
                        None => Some(pt),
                        Some(cur) => Some(cur.min(pt)),
                    };
                }
                emitted_valid.extend(res.emitted_packets);
            }

            // Window-exit DRAM stores (once per window, amortized across `commit_len` ticks!)
            stats.dram.tile_state_bytes += (n * size_of::<TileState>()) as u64;
            if window_sensor_runs > 0 {
                stats.dram.learner_state_bytes += (n * size_of::<LearnerState>()) as u64;
            }
            stats.dram.offchip_weight_stream_bytes +=
                window_sensor_runs * self.config.extra_offchip_weight_bytes_per_learner;
            stats.sensor_updates_executed += window_sensor_runs;
            stats.committed_tile_ticks += (n * commit_len) as u64;

            // Deterministically sort and enqueue all packets emitted during `[start_tick, start_tick + commit_len)`
            emitted_valid.sort();
            for pkt in emitted_valid {
                if earliest_cross_tile_event.is_none() || Some(pkt) < earliest_cross_tile_event {
                    earliest_cross_tile_event = Some(pkt);
                }
                record_packet_bytes(&pkt, &mut event_bytes);
                state.transit_queue.push(pkt);
                state.ledgers.total_cross_tile_packets_emitted += 1;
                stats.cross_tile_packets_emitted += 1;
                stats.dram.cross_tile_packet_bytes += size_of::<CrossTilePacket>() as u64;
            }
            state.transit_queue.sort();

            state.tick = start_tick + (commit_len as u64);
            committed_ticks += commit_len as u64;
            cursor += commit_len;

            if let CutReason::MandatoryFirstStop(stop_ev) = cut_reason {
                record_stop_bytes(&stop_ev, &mut event_bytes);
                first_stop = Some(stop_ev);
                break;
            }
        }

        stats.wall_time_us = t0.elapsed().as_micros().max(1) as u64;
        let state_hash = state.canonical_hash();
        let event_log_hash = fnv1a_64(&event_bytes);

        Ok(LoopRunOutput {
            final_state: state,
            committed_ticks,
            first_stop,
            earliest_cross_tile_event,
            earliest_plasticity_tick,
            event_log_hash,
            state_hash,
            stats,
        })
    }

    fn execute_tiles_burst(
        &self,
        tiles: &[TileState],
        learners: &[LearnerState],
        start_tick: u64,
        window_slice: &[TickForcing],
        init_in_water: &[i32],
        init_in_signal: &[i32],
        params: &LoopParams,
    ) -> Vec<TileBurstResult> {
        let n = tiles.len();
        let cap_on_local_emit = !self.config.inject_ignore_ext_dep_bug;
        if self.config.num_threads <= 1 || n <= 1 {
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(run_tile_sram_burst(
                    tiles[i],
                    learners[i],
                    start_tick,
                    window_slice,
                    init_in_water[i],
                    init_in_signal[i],
                    params,
                    cap_on_local_emit,
                ));
            }
            return out;
        }

        let threads = self.config.num_threads.min(n);
        let chunk = (n + threads - 1) / threads;
        let mut results: Vec<Option<TileBurstResult>> = (0..n).map(|_| None).collect();

        std::thread::scope(|s| {
            for (chunk_idx, out_chunk) in results.chunks_mut(chunk).enumerate() {
                let start_i = chunk_idx * chunk;
                s.spawn(move || {
                    for (local_i, slot) in out_chunk.iter_mut().enumerate() {
                        let i = start_i + local_i;
                        *slot = Some(run_tile_sram_burst(
                            tiles[i],
                            learners[i],
                            start_tick,
                            window_slice,
                            init_in_water[i],
                            init_in_signal[i],
                            params,
                            cap_on_local_emit,
                        ));
                    }
                });
            }
        });

        results.into_iter().map(|r| r.unwrap()).collect()
    }
}

#[inline]
fn window_contains_sensor_tick(start_tick: u64, len: usize, sensor_cadence: u64) -> bool {
    let c = sensor_cadence.max(1);
    if c == 1 || len == 0 {
        return len > 0;
    }
    let rem = start_tick % c;
    rem == 0 || (c - rem) < (len as u64)
}

pub(crate) fn record_packet_bytes(pkt: &CrossTilePacket, out: &mut Vec<u8>) {
    out.push(0xA1);
    out.extend_from_slice(&pkt.deliver_tick.to_le_bytes());
    out.extend_from_slice(&pkt.from_tile.to_le_bytes());
    out.extend_from_slice(&pkt.to_tile.to_le_bytes());
    out.extend_from_slice(&pkt.kind.to_le_bytes());
    out.extend_from_slice(&pkt.water_amount.to_le_bytes());
    out.extend_from_slice(&pkt.signal_value.to_le_bytes());
}

pub(crate) fn record_stop_bytes(ev: &FirstStopEvent, out: &mut Vec<u8>) {
    out.push(0xE5);
    out.extend_from_slice(&ev.tick.to_le_bytes());
    out.extend_from_slice(&ev.tile_id.to_le_bytes());
    out.push(ev.kind as u8);
}

/// First real limiting bottleneck identified for a measured run against the R9 60 s century ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirstBottleneck {
    UnfusedSensoryPacketDram,
    OffChipWeightStreamingDram,
    ExternalForcingInputFloor,
    TileAndLearnerStateDram,
    RollbackAmplifiedOverhead,
    SerialBarrierLatency,
    WithinBwAndBarrierFloorComputeBound,
}

impl fmt::Display for FirstBottleneck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnfusedSensoryPacketDram => write!(f, "UNFUSED_SENSORY_PACKET_DRAM"),
            Self::OffChipWeightStreamingDram => write!(f, "OFFCHIP_WEIGHT_STREAMING_DRAM"),
            Self::ExternalForcingInputFloor => write!(f, "EXTERNAL_FORCING_INPUT_FLOOR"),
            Self::TileAndLearnerStateDram => write!(f, "TILE_AND_LEARNER_STATE_DRAM"),
            Self::RollbackAmplifiedOverhead => write!(f, "ROLLBACK_AMPLIFIED_OVERHEAD"),
            Self::SerialBarrierLatency => write!(f, "SERIAL_BARRIER_LATENCY"),
            Self::WithinBwAndBarrierFloorComputeBound => {
                write!(f, "WITHIN_BW_AND_BARRIER_FLOOR_COMPUTE_BOUND")
            }
        }
    }
}

/// Analytical R9 ceiling projection derived strictly from measured bytes/tick and measured
/// global barrier frequency (never extrapolating host CPU wall-time as Blackwell time).
#[derive(Clone, Copy, Debug)]
pub struct R9BottleneckReport {
    pub effective_dram_bytes_per_tick: f64,
    pub sensory_write_only_bytes_per_tick: f64,
    pub r9_60s_bw_ratio: f64,
    pub bw_floor_seconds_century: f64,
    pub effective_mean_window: f64,
    pub barriers_per_tick: f64,
    pub barrier_floor_s_at_1us: f64,
    pub barrier_floor_s_at_10us: f64,
    pub barrier_floor_s_at_100us: f64,
    pub barrier_floor_s_at_1000us: f64,
    pub wasted_speculative_fraction: f64,
    pub meets_60s_bw_ceiling: bool,
    pub meets_60s_joint_at_1us_barrier: bool,
    pub meets_3600s_joint_at_10us_barrier: bool,
    pub first_bottleneck_at_1us_barrier: FirstBottleneck,
}

/// Classify the first real limiting bottleneck against the R9 60 s Blackwell ceiling (`1,597 GB/s`).
pub fn analyze_r9_bottleneck(
    run: &LoopRunOutput,
    barrier_latency_us: f64,
) -> R9BottleneckReport {
    let ticks = run.committed_ticks.max(1) as f64;
    let dram = run.stats.dram;
    let eff_bpt = (dram.total_dram_bytes() as f64) / ticks;
    let sensory_w_bpt = (dram.sensory_packet_write_only_bytes as f64) / ticks;
    let r9_ratio = eff_bpt / R9_60S_BUDGET_BYTES_PER_TICK;
    let bw_floor_s = (eff_bpt * (R9_CENTURY_TICKS as f64)) / R9_BLACKWELL_BW_BYTES_PER_SEC;
    let barriers_per_tick = (run.stats.window_barriers as f64) / ticks;
    let barrier_s = |d_us: f64| barriers_per_tick * (R9_CENTURY_TICKS as f64) * (d_us * 1e-6);

    let barrier_1 = barrier_s(1.0);
    let barrier_10 = barrier_s(10.0);
    let barrier_100 = barrier_s(100.0);
    let barrier_1000 = barrier_s(1000.0);
    let selected_barrier_s = barrier_s(barrier_latency_us);

    let wasted = run.stats.wasted_speculative_fraction();
    let meets_bw = eff_bpt < R9_60S_BUDGET_BYTES_PER_TICK;
    let meets_60_1us = bw_floor_s.max(barrier_1) < 60.0;
    let meets_3600_10us = bw_floor_s.max(barrier_10) < 3600.0;

    // Determine the FIRST real limiting bottleneck honestly:
    let first_bottleneck = if !meets_bw {
        // Identify which DRAM contributor already exceeds or dominates the 1,519 B/tick ceiling
        let sensory_rw_bpt = (dram.sensory_packet_rw_bytes as f64) / ticks;
        let weight_bpt = (dram.offchip_weight_stream_bytes as f64) / ticks;
        let forcing_bpt = (dram.external_forcing_bytes as f64) / ticks;
        let rollback_bpt = (dram.rollback_bytes as f64) / ticks;

        if sensory_rw_bpt >= R9_60S_BUDGET_BYTES_PER_TICK {
            FirstBottleneck::UnfusedSensoryPacketDram
        } else if weight_bpt >= R9_60S_BUDGET_BYTES_PER_TICK {
            FirstBottleneck::OffChipWeightStreamingDram
        } else if rollback_bpt > 0.0 && wasted >= 0.25 {
            FirstBottleneck::RollbackAmplifiedOverhead
        } else if forcing_bpt >= R9_60S_BUDGET_BYTES_PER_TICK {
            FirstBottleneck::ExternalForcingInputFloor
        } else {
            FirstBottleneck::TileAndLearnerStateDram
        }
    } else if wasted >= 0.25 {
        FirstBottleneck::RollbackAmplifiedOverhead
    } else if selected_barrier_s >= 60.0 {
        FirstBottleneck::SerialBarrierLatency
    } else {
        FirstBottleneck::WithinBwAndBarrierFloorComputeBound
    };

    R9BottleneckReport {
        effective_dram_bytes_per_tick: eff_bpt,
        sensory_write_only_bytes_per_tick: sensory_w_bpt,
        r9_60s_bw_ratio: r9_ratio,
        bw_floor_seconds_century: bw_floor_s,
        effective_mean_window: run.stats.effective_mean_window(run.committed_ticks),
        barriers_per_tick,
        barrier_floor_s_at_1us: barrier_1,
        barrier_floor_s_at_10us: barrier_10,
        barrier_floor_s_at_100us: barrier_100,
        barrier_floor_s_at_1000us: barrier_1000,
        wasted_speculative_fraction: wasted,
        meets_60s_bw_ceiling: meets_bw,
        meets_60s_joint_at_1us_barrier: meets_60_1us,
        meets_3600s_joint_at_10us_barrier: meets_3600_10us,
        first_bottleneck_at_1us_barrier: first_bottleneck,
    }
}

/// Deterministic changing-input generator for the 4 AC8 diagnostic regimes:
/// - `QuietChangingWeather`: continuously changing broadcast weather/solar inputs, zero spillover/stops.
/// - `CoupledWatershed`: changing inputs + periodic regional rain surges causing cross-tile spillover
///   and acoustic signaling across neighbors.
/// - `StormWithFirstStop`: chaotic storm surges + multi-tile `FirstStop` triggers mid-window.
/// - `DensePerTileForcing`: every tick streams unique 16-byte forcing to all 64 tiles (`1,024 B/tick`
///   compulsory input floor).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagnosticRegime {
    QuietChangingWeather,
    CoupledWatershed,
    StormWithFirstStop,
    DensePerTileForcing,
}

pub fn build_regime_forcings(
    regime: DiagnosticRegime,
    n_ticks: usize,
    num_tiles: usize,
    seed: u64,
) -> Vec<TickForcing> {
    let mut out = Vec::with_capacity(n_ticks);
    for t in 0..n_ticks {
        let h = splitmix64(seed ^ (t as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
        match regime {
            DiagnosticRegime::QuietChangingWeather => {
                // Changing input every tick, gentle rain/solar so canal stays well below spillover
                let rain = ((h & 0x3) as i32) + if t % 37 == 0 { 2 } else { 0 };
                let solar = 120 + (((h >> 8) & 0x3F) as i32);
                let thermal = (((h >> 16) & 0x3) as i32) - 1;
                out.push(TickForcing {
                    global: GlobalForcing16 {
                        rain_delta: rain,
                        solar_luma: solar,
                        thermal_shock: thermal,
                        ext_stop_flag: 0,
                    },
                    tile_overrides: Vec::new(),
                    dense_per_tile_forcing_stream: false,
                });
            }
            DiagnosticRegime::CoupledWatershed => {
                // Periodic regional storms push specific tiles past spillover & acoustic thresholds
                let rain = 4 + ((h & 0x7) as i32);
                let solar = 100 + (((h >> 8) & 0x7F) as i32);
                let mut overrides = Vec::new();
                if t % 29 == 13 {
                    let target = ((h >> 24) as usize) % num_tiles;
                    overrides.push(TilePerturbation16 {
                        tile_id: target as u32,
                        rain_delta: 1_250,
                        thermal_delta: 160,
                        stop_flag: 0,
                    });
                }
                if t % 53 == 41 {
                    let target = ((h >> 32) as usize) % num_tiles;
                    overrides.push(TilePerturbation16 {
                        tile_id: target as u32,
                        rain_delta: 400,
                        thermal_delta: 280,
                        stop_flag: 0,
                    });
                }
                overrides.sort_by_key(|o| o.tile_id);
                out.push(TickForcing {
                    global: GlobalForcing16 {
                        rain_delta: rain,
                        solar_luma: solar,
                        thermal_shock: 1,
                        ext_stop_flag: 0,
                    },
                    tile_overrides: overrides,
                    dense_per_tile_forcing_stream: false,
                });
            }
            DiagnosticRegime::StormWithFirstStop => {
                // Active regional storm cloudbursts + adversarial staggered multi-tile FirstStop
                let rain = 4 + ((h & 0x7) as i32);
                let solar = 80 + (((h >> 8) & 0x3F) as i32);
                let mut overrides = Vec::new();
                if t % 19 == 7 {
                    let target = ((h >> 20) as usize) % num_tiles;
                    overrides.push(TilePerturbation16 {
                        tile_id: target as u32,
                        rain_delta: 1_400,
                        thermal_delta: 260,
                        stop_flag: 0,
                    });
                }
                // Deliberately trigger an earlier stop on tile 19 at tick `n_ticks / 2 + 11`
                // and a later stop on tile 3 at `n_ticks / 2 + 17` inside the same 64/256/1024 window!
                let stop_tick_early = (n_ticks / 2) + 11;
                let stop_tick_late = (n_ticks / 2) + 17;
                if t == stop_tick_early {
                    overrides.push(TilePerturbation16 {
                        tile_id: (19 % num_tiles) as u32,
                        rain_delta: 0,
                        thermal_delta: 2_500,
                        stop_flag: 0,
                    });
                }
                if t == stop_tick_late {
                    overrides.push(TilePerturbation16 {
                        tile_id: (3 % num_tiles) as u32,
                        rain_delta: 0,
                        thermal_delta: 0,
                        stop_flag: 1,
                    });
                }
                overrides.sort_by_key(|o| o.tile_id);
                out.push(TickForcing {
                    global: GlobalForcing16 {
                        rain_delta: rain,
                        solar_luma: solar,
                        thermal_shock: 2,
                        ext_stop_flag: 0,
                    },
                    tile_overrides: overrides,
                    dense_per_tile_forcing_stream: false,
                });
            }
            DiagnosticRegime::DensePerTileForcing => {
                let rain = (h & 0x3) as i32;
                let solar = 140 + (((h >> 8) & 0x3F) as i32);
                out.push(TickForcing {
                    global: GlobalForcing16 {
                        rain_delta: rain,
                        solar_luma: solar,
                        thermal_shock: 0,
                        ext_stop_flag: 0,
                    },
                    tile_overrides: Vec::new(),
                    dense_per_tile_forcing_stream: true,
                });
            }
        }
    }
    out
}

/// Summary histogram entry for R9 §4 local trace diagnostics.
pub fn certified_window_summary(outputs: &[(usize, LoopRunOutput)]) -> BTreeMap<usize, (f64, u64, u64)> {
    let mut map = BTreeMap::new();
    for (w, out) in outputs {
        map.insert(
            *w,
            (
                out.stats.dram.effective_bytes_per_tick(out.committed_ticks),
                out.stats.aborted_for_ext_dep + out.stats.aborted_for_first_stop,
                out.stats.wall_time_us,
            ),
        );
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r9_struct_sizes_and_sram_budget_exact() {
        assert_eq!(size_of::<SensoryPacket48>(), 48);
        assert_eq!(size_of::<TileState>(), 64);
        assert_eq!(size_of::<LearnerState>(), 192);
        assert_eq!(size_of::<ActuatorCommand>(), 16);
        assert_eq!(size_of::<CrossTilePacket>(), 24);
        assert_eq!(64 * size_of::<SensoryPacket48>(), 3_072);
        assert!((R9_60S_BUDGET_BYTES_PER_TICK - 1_519.216_133_9).abs() < 1e-4);
        assert!(PER_TILE_FUSED_SRAM_BYTES <= TILE_SRAM_BUDGET_BYTES);
    }

    #[test]
    fn fused_window_exact_parity_and_conservation_under_coupling_and_first_stop() {
        let params = LoopParams::default();
        let init = SystemState::new(params.num_tiles, 0xAC80_0001);
        let forcings = build_regime_forcings(
            DiagnosticRegime::StormWithFirstStop,
            320,
            params.num_tiles,
            0x5104_9999,
        );
        let serial = run_serial_unfused(&init, &forcings, &params, 0);
        assert_eq!(serial.final_state.conservation_drifts(), (0, 0, 0));
        assert!(serial.first_stop.is_some());

        for &w in &[1usize, 4, 16, 64, 256] {
            let exec = FusedWindowExecutor::new(FusedWindowConfig {
                window_len: w,
                num_threads: 2,
                ..Default::default()
            })
            .unwrap();
            let fused = exec.run(&init, &forcings, &params).unwrap();
            assert_eq!(fused.final_state, serial.final_state, "state mismatch W={w}");
            assert_eq!(fused.committed_ticks, serial.committed_ticks, "ticks mismatch W={w}");
            assert_eq!(fused.first_stop, serial.first_stop, "FirstStop mismatch W={w}");
            assert_eq!(
                fused.earliest_cross_tile_event, serial.earliest_cross_tile_event,
                "earliest cross-tile event mismatch W={w}"
            );
            assert_eq!(fused.event_log_hash, serial.event_log_hash, "event log hash W={w}");
            assert_eq!(fused.final_state.conservation_drifts(), (0, 0, 0));
        }
    }

    #[test]
    fn negative_controls_catch_missing_ext_dep_or_first_stop_rollback() {
        let params = LoopParams::default();
        let init = SystemState::new(params.num_tiles, 0xAC80_0002);
        let forcings = build_regime_forcings(
            DiagnosticRegime::StormWithFirstStop,
            320,
            params.num_tiles,
            0x5104_9999,
        );
        let serial = run_serial_unfused(&init, &forcings, &params, 0);

        // 1. Ignoring mid-window cross-tile dependencies MUST diverge from serial!
        let bad_dep = FusedWindowExecutor::new(FusedWindowConfig {
            window_len: 64,
            num_threads: 1,
            inject_ignore_ext_dep_bug: true,
            ..Default::default()
        })
        .unwrap()
        .run(&init, &forcings, &params)
        .unwrap();
        assert_ne!(
            bad_dep.final_state, serial.final_state,
            "negative control failed: ignoring cross-tile deps did not diverge!"
        );

        // 2. Skipping FirstStop rollback MUST overshoot committed_ticks and diverge!
        let bad_stop = FusedWindowExecutor::new(FusedWindowConfig {
            window_len: 64,
            num_threads: 1,
            inject_skip_first_stop_rollback_bug: true,
            ..Default::default()
        })
        .unwrap()
        .run(&init, &forcings, &params)
        .unwrap();
        assert!(
            bad_stop.committed_ticks > serial.committed_ticks
                && bad_stop.final_state != serial.final_state,
            "negative control failed: skipping FirstStop rollback did not overshoot!"
        );
    }
}
