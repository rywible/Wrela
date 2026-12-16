//! "The Second Visit to the Mill" — Step 1: Reproducible Matched Ambiguity Pair.
//!
//! Provides a pure-integer, conserved-water, conserved-energy, BlanketScope-isolated
//! physical Mill & Upstream Headpond environment with:
//!   - Two real physical causes of failing downstream water supply (`RestrictedInletGate`
//!     vs `LowUpstreamSupply`) calibrated so that **every permitted sensory channel**
//!     (`optical_8d`, `acoustic_8d`, `tactile_4d`, `proprioception`, `local_marker`,
//!     `scroll_bytes`, `energy_mj`, `pos_mm`) produces a **bit-identical packet history**
//!     across the entire pair until the resident physically travels to and inspects the
//!     unoccluded upstream headpond (or attempts a physical repair intervention).
//!   - Randomized 2D coordinates, randomized surface marker signatures, randomized
//!     actuator-slot-to-mechanism permutation (`ActuatorSlot(0)` vs `ActuatorSlot(1)`),
//!     and balanced paired draws so no static layout, label, or branch ordering leaks
//!     the hidden cause.
//!   - Accessible upstream inspection site (occluded from the mill by a stone ridge;
//!     requires paid physical travel + local inspection) providing genuine physical
//!     evidence distinguishing the pair.
//!   - Two distinct reversible physical repairs (`ToggleActuator(0)` / `ToggleActuator(1)`),
//!     each fixing ONLY its matching cause and leaving durable downstream material
//!     consequences (wheel speed, milled flour, actuator state, WaveScroll bytes) that
//!     survive tamper-checked cold checkpoint/restore bit-for-bit.
//!   - Matched information-removed control (`with_upstream_info_removed()`): removes ONLY
//!     the informative upstream headpond observation while preserving exact travel distance,
//!     energy cost, actuator opportunity, and physics on fresh paired layouts.
//!   - Optional high-entropy zero-MI distractor station (identical byte-for-byte across
//!     matched branches) ready for M2 EVOI vs curiosity vs random probe experiments.
//!
//! Zero floats. Zero telepathy (cause ID, mechanism mapping, and hidden pools never
//! enter `PermittedObservation`). Zero scripted dialogue or forced actions.

/// Canonical binary magic header for cold-restore checkpoints.
const CHECKPOINT_MAGIC: [u8; 8] = *b"WRELAMIL";
const CHECKPOINT_VERSION: u32 = 1;

/// Exact conserved total water quanta across all physical pools in every world.
pub const TOTAL_WATER_QUANTA: i64 = 12_000;
/// Exact conserved total resident energy budget (mJ) across charge + heat + acoustic.
pub const INITIAL_ENERGY_MJ: i32 = 2_000;

/// Physical mill hydraulic constants (pure integer).
pub const LOW_FLOW_QUANTA: i32 = 8;
pub const RESTORED_FLOW_QUANTA: i32 = 32;
pub const AUX_WEIR_RATE_QUANTA: i32 = 24;
pub const HEADPOND_HIGH_CAP: i32 = 480;
pub const HEADPOND_LOW_INIT: i32 = 120;
pub const RACE_TARGET_CAP: i32 = 64;
pub const FLOUR_GRAIN_INITIAL: i32 = 4_000;

/// Maximum bytes storable on the physical WaveScroll shelf at the workshop.
pub const MILL_SCROLL_BYTES: usize = 64;

/// Hidden physical cause of failing downstream water supply (NEVER exposed to resident).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum HiddenHydraulicCause {
    /// Upstream headpond is full (32 quanta/tick supply), but inlet gate is restricted to 25% (8 quanta/tick).
    RestrictedInletGate = 0,
    /// Inlet gate is wide open (100%), but upstream main spring is starved (8 quanta/tick supply).
    LowUpstreamSupply = 1,
}

/// Physical repair mechanism hidden behind randomized `ActuatorSlot(0)` / `ActuatorSlot(1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PhysicalMechanism {
    /// Clears/restores debris gate restriction (fixes ONLY `RestrictedInletGate`).
    InletGateHandle = 0,
    /// Opens/closes auxiliary side-spring bypass weir (fixes ONLY `LowUpstreamSupply`).
    BypassWeirValve = 1,
}

/// Physical station locations reachable by paid embodied movement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum StationId {
    MillRace = 0,
    ActuatorSlot0 = 1,
    ActuatorSlot1 = 2,
    WaveScrollShelf = 3,
    DistractorChime = 4,
    UpstreamHeadpond = 5,
}

impl StationId {
    pub const ALL: [StationId; 6] = [
        StationId::MillRace,
        StationId::ActuatorSlot0,
        StationId::ActuatorSlot1,
        StationId::WaveScrollShelf,
        StationId::DistractorChime,
        StationId::UpstreamHeadpond,
    ];

    pub fn from_u8(v: u8) -> Result<Self, MillError> {
        match v {
            0 => Ok(Self::MillRace),
            1 => Ok(Self::ActuatorSlot0),
            2 => Ok(Self::ActuatorSlot1),
            3 => Ok(Self::WaveScrollShelf),
            4 => Ok(Self::DistractorChime),
            5 => Ok(Self::UpstreamHeadpond),
            _ => Err(MillError::CorruptCheckpoint("invalid StationId")),
        }
    }
}

/// Raw embodied actions available to a resident (NEVER cause-named; zero forced macros).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MillAction {
    /// Rest in place (1 mJ basal metabolism).
    Rest,
    /// Walk physically toward a station by up to 1 step (2000 mm/tick, paid proportional to distance).
    StepToward(StationId),
    /// Perform a focused local optical/acoustic/tactile inspection at current position (3 mJ).
    InspectLocal,
    /// Physically toggle actuator slot `0` or `1` iff standing within reach (<= 500 mm) (6 mJ).
    ToggleActuator(u8),
    /// Inscribe bytes onto the physical WaveScroll iff standing at `WaveScrollShelf` (5 mJ).
    InscribeScroll([u8; MILL_SCROLL_BYTES]),
    /// Read the physical WaveScroll via optical focus iff standing at `WaveScrollShelf` (2 mJ).
    ReadScroll,
}

/// Pure-integer 2D coordinates in millimetres.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vec2Mm {
    pub x: i32,
    pub z: i32,
}

impl Vec2Mm {
    pub fn manhattan(self, other: Self) -> i32 {
        (self.x - other.x).abs() + (self.z - other.z).abs()
    }
}

/// Strictly permitted resident observation packet (BlanketScope boundary).
/// Contains ZERO cause IDs, ZERO hidden mechanism mappings, ZERO evaluator scores.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PermittedObservation {
    pub tick: u32,
    pub pos_mm: Vec2Mm,
    pub nearest_station: StationId,
    pub at_station: bool,
    pub energy_mj: i32,
    /// 8-band physical optical signature visible at current LOS/position.
    pub optical_8d: [i16; 8],
    /// 8-band physical acoustic spectrum heard at current position.
    pub acoustic_8d: [i16; 8],
    /// 4-channel local tactile/kinesthetic feedback (contact, vibration, latch state, resistance).
    pub tactile_4d: [i16; 4],
    /// Surface marker signature of the local station (randomized per pair, cause-independent).
    pub local_marker: [i16; 4],
    /// Observed downstream mill race flow/wheel telemetry (only non-zero when near MillRace).
    pub observed_mill_rpm_q8: i32,
    pub observed_flour_g: i32,
    /// Physical WaveScroll contents (non-zero ONLY on `ReadScroll` at `WaveScrollShelf`).
    pub observed_scroll: [u8; MILL_SCROLL_BYTES],
    pub scroll_valid: bool,
    /// Whether the last attempted action succeeded physically (e.g. had energy & within reach).
    pub action_executed: bool,
    /// Physical energy paid on this tick (mJ).
    pub energy_spent_mj: i32,
}

impl PermittedObservation {
    /// Canonical byte serialization for strict bit-exact zero-leak comparisons.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(160);
        out.extend_from_slice(&self.tick.to_le_bytes());
        out.extend_from_slice(&self.pos_mm.x.to_le_bytes());
        out.extend_from_slice(&self.pos_mm.z.to_le_bytes());
        out.push(self.nearest_station as u8);
        out.push(u8::from(self.at_station));
        out.extend_from_slice(&self.energy_mj.to_le_bytes());
        for v in self.optical_8d {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.acoustic_8d {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.tactile_4d {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.local_marker {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.observed_mill_rpm_q8.to_le_bytes());
        out.extend_from_slice(&self.observed_flour_g.to_le_bytes());
        out.extend_from_slice(&self.observed_scroll);
        out.push(u8::from(self.scroll_valid));
        out.push(u8::from(self.action_executed));
        out.extend_from_slice(&self.energy_spent_mj.to_le_bytes());
        out
    }
}

/// Evaluator-only physical outcome summary (NEVER exposed to the resident!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaterialOutcome {
    pub tick: u32,
    pub downstream_flow_quanta: i32,
    pub wheel_rpm_q8: i32,
    pub flour_milled_g: i32,
    pub water_total_quanta: i64,
    pub water_drift_quanta: i64,
    pub energy_total_mj: i32,
    pub energy_drift_mj: i32,
    pub cause_resolved: bool,
    pub actuator_toggled: [bool; 2],
}

/// Randomized spatial & label layout shared identically by both halves of a matched pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MillLayout {
    pub pair_seed: u64,
    pub stations: [Vec2Mm; 6],
    pub markers: [[i16; 4]; 6],
    /// Maps `ActuatorSlot(0)` / `ActuatorSlot(1)` to physical mechanisms (randomized per seed).
    pub actuator_mechanisms: [PhysicalMechanism; 2],
    /// Opaque ridge separating `MillRace` from `UpstreamHeadpond` (blocks direct optical/acoustic LOS).
    pub ridge_z_mm: i32,
    /// Distractor PRNG seed (identical across both halves of a pair -> zero MI with cause).
    pub distractor_seed: u64,
    /// Balanced branch presentation order bit (true => pair.first() is Supply, else Gate).
    pub swap_pair_order: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MillError {
    CorruptCheckpoint(&'static str),
    ChecksumMismatch { expected: u64, found: u64 },
    InvalidActuatorSlot(u8),
}

/// Deterministic splitmix64 PRNG (pure integer, portable across architectures).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range_i32(&mut self, lo: i32, hi: i32) -> i32 {
        let span = u64::from((hi - lo + 1) as u32);
        lo + (self.next_u64() % span) as i32
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

impl MillLayout {
    /// Deterministically generates a randomized spatial layout, randomized surface labels,
    /// and balanced actuator permutation from `pair_seed`.
    pub fn from_seed(pair_seed: u64) -> Self {
        let mut rng = SplitMix64(pair_seed ^ 0x51A7_9C3D_2B4E_8F11);
        let mill_x = rng.range_i32(-2000, 2000);
        let mill_z = rng.range_i32(-2000, 2000);

        // Place actuator slots on opposite randomized offsets near the workshop (2..4 m away).
        let side_sign = if (rng.next_u64() & 1) == 0 { 1 } else { -1 };
        let act0 = Vec2Mm {
            x: mill_x + side_sign * rng.range_i32(2000, 3600),
            z: mill_z + rng.range_i32(-1200, 1200),
        };
        let act1 = Vec2Mm {
            x: mill_x - side_sign * rng.range_i32(2000, 3600),
            z: mill_z + rng.range_i32(-1200, 1200),
        };
        let shelf = Vec2Mm {
            x: mill_x + rng.range_i32(-1400, 1400),
            z: mill_z - rng.range_i32(1800, 3000),
        };
        let distractor = Vec2Mm {
            x: mill_x + side_sign * rng.range_i32(4200, 6200),
            z: mill_z + rng.range_i32(-2200, 2200),
        };
        // Upstream headpond lies across the stone ridge (8..12 m north of the mill).
        let ridge_offset = rng.range_i32(4200, 5600);
        let ridge_z_mm = mill_z + ridge_offset;
        let headpond = Vec2Mm {
            x: mill_x + rng.range_i32(-2400, 2400),
            z: ridge_z_mm + rng.range_i32(3600, 6000),
        };

        let stations = [
            Vec2Mm { x: mill_x, z: mill_z },
            act0,
            act1,
            shelf,
            distractor,
            headpond,
        ];

        // Surface marker signatures are randomized per pair and identical across both branches.
        let mut markers = [[0i16; 4]; 6];
        for m in &mut markers {
            for lane in m.iter_mut() {
                *lane = rng.range_i32(100, 4000) as i16;
            }
        }

        // Balanced permutation of actuator slot -> physical mechanism.
        let flip_act = (rng.next_u64() & 1) == 1;
        let actuator_mechanisms = if flip_act {
            [PhysicalMechanism::BypassWeirValve, PhysicalMechanism::InletGateHandle]
        } else {
            [PhysicalMechanism::InletGateHandle, PhysicalMechanism::BypassWeirValve]
        };
        let distractor_seed = rng.next_u64();
        let swap_pair_order = (rng.next_u64() & 1) == 1;

        Self {
            pair_seed,
            stations,
            markers,
            actuator_mechanisms,
            ridge_z_mm,
            distractor_seed,
            swap_pair_order,
        }
    }

    /// Evaluator helper: which actuator slot index (`0` or `1`) fixes `cause`?
    pub fn matching_slot_for(&self, cause: HiddenHydraulicCause) -> u8 {
        let target = match cause {
            HiddenHydraulicCause::RestrictedInletGate => PhysicalMechanism::InletGateHandle,
            HiddenHydraulicCause::LowUpstreamSupply => PhysicalMechanism::BypassWeirValve,
        };
        if self.actuator_mechanisms[0] == target {
            0
        } else {
            1
        }
    }

    pub fn non_matching_slot_for(&self, cause: HiddenHydraulicCause) -> u8 {
        1 - self.matching_slot_for(cause)
    }
}

/// Conserved physical Mill world instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MillWorld {
    layout: MillLayout,
    hidden_cause: HiddenHydraulicCause,
    /// When false (information-removed control), upstream headpond visual/acoustic gauge is
    /// physically shuttered while travel distance, cost, and actuators remain identical.
    upstream_info_enabled: bool,
    tick: u32,

    // --- Conserved Physical Water Pools (exact sum == TOTAL_WATER_QUANTA) ---
    main_spring_stock: i64,
    aux_spring_stock: i64,
    headpond_water: i64,
    channel_water: i64,
    race_water: i64,
    tailrace_water: i64,
    spillway_water: i64,

    // --- Physical Actuators (reversible boolean latch positions for slots 0 & 1) ---
    actuator_toggled: [bool; 2],

    // --- Downstream Workshop Physical Material State ---
    last_gate_flow: i32,
    wheel_rpm_q8: i32,
    grain_hopper_g: i32,
    flour_milled_g: i32,
    scroll_bytes: [u8; MILL_SCROLL_BYTES],

    // --- Embodied Resident Physical State & Conserved Energy Ledger ---
    pos_mm: Vec2Mm,
    initial_energy_mj: i32,
    energy_mj: i32,
    heat_mj: i32,
    acoustic_mj: i32,
    distractor_rng: u64,
}

impl MillWorld {
    /// Constructs a new physical Mill world with exact initial water & energy conservation.
    pub fn new(
        layout: MillLayout,
        hidden_cause: HiddenHydraulicCause,
        upstream_info_enabled: bool,
    ) -> Self {
        Self::with_initial_energy(layout, hidden_cause, upstream_info_enabled, INITIAL_ENERGY_MJ)
    }

    /// Constructs a physical Mill world with an explicit non-negative initial energy budget (mJ)
    /// while preserving exact water & energy conservation.
    pub fn with_initial_energy(
        layout: MillLayout,
        hidden_cause: HiddenHydraulicCause,
        upstream_info_enabled: bool,
        initial_energy_mj: i32,
    ) -> Self {
        assert!(initial_energy_mj >= 0, "initial_energy_mj must be non-negative");
        let headpond_init: i64 = match hidden_cause {
            HiddenHydraulicCause::RestrictedInletGate => i64::from(HEADPOND_HIGH_CAP),
            HiddenHydraulicCause::LowUpstreamSupply => i64::from(HEADPOND_LOW_INIT),
        };
        let channel_init: i64 = i64::from(LOW_FLOW_QUANTA);
        let race_init: i64 = i64::from(LOW_FLOW_QUANTA * 2);
        let aux_init: i64 = 4_000;
        let main_init: i64 = TOTAL_WATER_QUANTA - aux_init - headpond_init - channel_init - race_init;
        assert!(main_init > 0);

        let start_pos = layout.stations[StationId::MillRace as usize];
        let distractor_rng = layout.distractor_seed;
        Self {
            layout,
            hidden_cause,
            upstream_info_enabled,
            tick: 0,
            main_spring_stock: main_init,
            aux_spring_stock: aux_init,
            headpond_water: headpond_init,
            channel_water: channel_init,
            race_water: race_init,
            tailrace_water: 0,
            spillway_water: 0,
            actuator_toggled: [false, false],
            last_gate_flow: LOW_FLOW_QUANTA,
            wheel_rpm_q8: LOW_FLOW_QUANTA * 32,
            grain_hopper_g: FLOUR_GRAIN_INITIAL,
            flour_milled_g: 0,
            scroll_bytes: [0u8; MILL_SCROLL_BYTES],
            pos_mm: start_pos,
            initial_energy_mj,
            energy_mj: initial_energy_mj,
            heat_mj: 0,
            acoustic_mj: 0,
            distractor_rng,
        }
    }

    pub fn initial_energy_mj(&self) -> i32 {
        self.initial_energy_mj
    }

    pub fn pos_mm(&self) -> Vec2Mm {
        self.pos_mm
    }

    pub fn energy_mj(&self) -> i32 {
        self.energy_mj
    }

    pub fn layout(&self) -> &MillLayout {
        &self.layout
    }

    /// Evaluator-only accessor (never exposed inside `PermittedObservation`).
    pub fn hidden_cause(&self) -> HiddenHydraulicCause {
        self.hidden_cause
    }

    pub fn upstream_info_enabled(&self) -> bool {
        self.upstream_info_enabled
    }

    pub fn tick(&self) -> u32 {
        self.tick
    }

    fn mechanism_toggled(&self, mech: PhysicalMechanism) -> bool {
        if self.layout.actuator_mechanisms[0] == mech {
            self.actuator_toggled[0]
        } else {
            self.actuator_toggled[1]
        }
    }

    fn effective_gate_open(&self) -> bool {
        match self.hidden_cause {
            HiddenHydraulicCause::RestrictedInletGate => {
                self.mechanism_toggled(PhysicalMechanism::InletGateHandle)
            }
            // Under LowUpstreamSupply the inlet gate is already unobstructed; toggling the
            // handle is physically reversible without ever creating extra upstream water.
            HiddenHydraulicCause::LowUpstreamSupply => true,
        }
    }

    fn effective_bypass_open(&self) -> bool {
        self.mechanism_toggled(PhysicalMechanism::BypassWeirValve)
    }

    fn nearest_station(&self) -> (StationId, i32) {
        let mut best_id = StationId::MillRace;
        let mut best_d = i32::MAX;
        for st in StationId::ALL {
            let d = self.pos_mm.manhattan(self.layout.stations[st as usize]);
            if d < best_d {
                best_d = d;
                best_id = st;
            }
        }
        (best_id, best_d)
    }

    fn has_upstream_los(&self) -> bool {
        let hp = self.layout.stations[StationId::UpstreamHeadpond as usize];
        // Stone ridge blocks all direct sight & sound of the headpond until resident crosses north of ridge_z_mm
        // and approaches within 1500 mm of the headpond rim.
        self.pos_mm.z > self.layout.ridge_z_mm && self.pos_mm.manhattan(hp) <= 1_500
    }

    fn debit_energy(&mut self, cost_mj: i32, acoustic_share_mj: i32) -> bool {
        if cost_mj <= 0 {
            return true;
        }
        if self.energy_mj < cost_mj {
            return false;
        }
        let ac = acoustic_share_mj.clamp(0, cost_mj);
        self.energy_mj -= cost_mj;
        self.acoustic_mj += ac;
        self.heat_mj += cost_mj - ac;
        true
    }

    fn step_hydraulics(&mut self) {
        // 1. Main spring feeds headpond (32/tick under RestrictedInletGate, 8/tick under LowUpstreamSupply).
        let main_rate: i64 = match self.hidden_cause {
            HiddenHydraulicCause::RestrictedInletGate => i64::from(RESTORED_FLOW_QUANTA),
            HiddenHydraulicCause::LowUpstreamSupply => i64::from(LOW_FLOW_QUANTA),
        };
        let main_in = main_rate.min(self.main_spring_stock);
        self.main_spring_stock -= main_in;
        self.headpond_water += main_in;

        // 2. Auxiliary bypass weir adds +24/tick from aux_spring_stock when open.
        if self.effective_bypass_open() {
            let aux_in = i64::from(AUX_WEIR_RATE_QUANTA).min(self.aux_spring_stock);
            self.aux_spring_stock -= aux_in;
            self.headpond_water += aux_in;
        }

        // 3. Overflow spillway caps headpond at HEADPOND_HIGH_CAP (conserved into spillway_water).
        let cap = i64::from(HEADPOND_HIGH_CAP);
        if self.headpond_water > cap {
            let spill = self.headpond_water - cap;
            self.headpond_water -= spill;
            self.spillway_water += spill;
        }

        // 4. Inlet gate releases flow into channel_water:
        //    - Restricted gate caps flow strictly at LOW_FLOW_QUANTA (8/tick) regardless of high headpond!
        //    - Open gate passes up to RESTORED_FLOW_QUANTA (32/tick) bounded by available headpond height:
        //      headpond_water <= 120 -> 8/tick; headpond_water >= 144 -> up to 32/tick!
        let gate_cap: i64 = if self.effective_gate_open() {
            i64::from(RESTORED_FLOW_QUANTA)
        } else {
            i64::from(LOW_FLOW_QUANTA)
        };
        let pressure_flow: i64 = if self.headpond_water >= i64::from(HEADPOND_LOW_INIT + AUX_WEIR_RATE_QUANTA) {
            i64::from(RESTORED_FLOW_QUANTA)
        } else {
            i64::from(LOW_FLOW_QUANTA)
        };
        let q_gate = gate_cap.min(pressure_flow).min(self.headpond_water);
        self.headpond_water -= q_gate;
        self.channel_water += q_gate;
        self.last_gate_flow = q_gate as i32;

        // 5. Channel conveys steady pulse into mill race, turning wheel and draining to tailrace.
        let to_race = q_gate.min(self.channel_water);
        self.channel_water -= to_race;
        self.race_water += to_race;

        let target_race = (to_race * 2).min(i64::from(RACE_TARGET_CAP));
        let drain = if self.race_water > target_race {
            self.race_water - target_race
        } else {
            0
        };
        self.race_water -= drain;
        self.tailrace_water += drain;

        // 6. Downstream workshop material work (wheel RPM + conserved grain -> flour milling).
        self.wheel_rpm_q8 = self.last_gate_flow * 32;
        let milled = (self.last_gate_flow / 2).min(self.grain_hopper_g);
        self.grain_hopper_g -= milled;
        self.flour_milled_g += milled;
    }

    fn build_observation(
        &mut self,
        inspect_requested: bool,
        read_scroll_requested: bool,
        action_executed: bool,
        energy_spent_mj: i32,
    ) -> PermittedObservation {
        // Advance distractor PRNG deterministically (identical across matched pair!).
        let mut drng = SplitMix64(self.distractor_rng);
        let d_word = drng.next_u64();
        self.distractor_rng = drng.0;

        let (nearest_station, nearest_dist) = self.nearest_station();
        let at_station = nearest_dist <= 500;
        let near_mill = self.pos_mm.manhattan(self.layout.stations[StationId::MillRace as usize]) <= 4_500;
        let near_distractor =
            self.pos_mm.manhattan(self.layout.stations[StationId::DistractorChime as usize]) <= 2_000;
        let upstream_los = self.has_upstream_los();

        let mut optical_8d = [120i16; 8];
        let mut acoustic_8d = [20i16; 8];
        let mut tactile_4d = [0i16; 4];

        // Downstream mill wheel optical + acoustic signature (strictly from last_gate_flow & wheel_rpm_q8).
        if near_mill {
            let rpm_band = (self.wheel_rpm_q8 >> 2) as i16;
            optical_8d[0] = 200 + rpm_band;
            optical_8d[1] = 160 + (self.last_gate_flow as i16 * 4);
            acoustic_8d[0] = 40 + rpm_band;
            acoustic_8d[1] = 30 + (self.last_gate_flow as i16 * 3);
        }

        // High-entropy distractor chime (strictly zero MI with hidden cause!).
        if near_distractor {
            for k in 0..4 {
                let nibble = ((d_word >> (k * 8)) & 255) as i16;
                optical_8d[4 + k] = 300 + nibble;
                acoustic_8d[4 + k] = 200 + ((nibble * 3) & 255);
            }
        }

        // Local actuator latch tactile feedback (reflects ONLY observable handle position, NOT hidden cause!).
        if at_station {
            match nearest_station {
                StationId::ActuatorSlot0 => {
                    tactile_4d[0] = 1;
                    tactile_4d[2] = i16::from(self.actuator_toggled[0]);
                    tactile_4d[3] = 128;
                }
                StationId::ActuatorSlot1 => {
                    tactile_4d[0] = 1;
                    tactile_4d[2] = i16::from(self.actuator_toggled[1]);
                    tactile_4d[3] = 128;
                }
                StationId::MillRace => {
                    tactile_4d[0] = 1;
                    tactile_4d[1] = (self.wheel_rpm_q8 >> 3) as i16;
                }
                _ => {
                    tactile_4d[0] = 1;
                }
            }
        }

        // Informative upstream headpond observation:
        //   - Physically visible/audible ONLY when resident crossed the stone ridge (`upstream_los`)
        //     AND `upstream_info_enabled == true` (shuttered in the matched information-removed control!)
        //     AND resident actively inspects (`inspect_requested`, or coarse ambient level when standing at rim).
        if upstream_los && self.upstream_info_enabled {
            let depth_mm = (self.headpond_water as i32 * 2).clamp(0, 1200) as i16;
            let gate_turbulence = if !self.effective_gate_open() && self.headpond_water >= 300 {
                // High pressurized pool pushing against choked gate produces sharp high-band hiss!
                420i16
            } else {
                // Open gate on shallow pool produces gentle low-pressure trickle.
                90i16
            };
            if inspect_requested {
                optical_8d[2] = depth_mm;
                optical_8d[3] = if self.effective_gate_open() { 640 } else { 180 };
                acoustic_8d[2] = gate_turbulence;
                acoustic_8d[3] = depth_mm / 3;
                tactile_4d[1] = gate_turbulence / 2;
            } else {
                // Ambient coarse cue at rim (still strictly gated on `upstream_los && upstream_info_enabled`).
                optical_8d[2] = depth_mm / 2;
                acoustic_8d[2] = gate_turbulence / 2;
            }
        } else if upstream_los && !self.upstream_info_enabled {
            // Shuttered upstream control: constant opaque stone-shutter visual & muffled acoustic floor
            // (identical byte-for-byte for both causes, preserving identical travel cost & action timing!).
            if inspect_requested {
                optical_8d[2] = 150;
                optical_8d[3] = 150;
                acoustic_8d[2] = 60;
                acoustic_8d[3] = 60;
                tactile_4d[1] = 30;
            } else {
                optical_8d[2] = 120;
                acoustic_8d[2] = 20;
            }
        }

        let scroll_valid =
            read_scroll_requested && action_executed && at_station && nearest_station == StationId::WaveScrollShelf;
        let observed_scroll = if scroll_valid {
            self.scroll_bytes
        } else {
            [0u8; MILL_SCROLL_BYTES]
        };

        PermittedObservation {
            tick: self.tick,
            pos_mm: self.pos_mm,
            nearest_station,
            at_station,
            energy_mj: self.energy_mj,
            optical_8d,
            acoustic_8d,
            tactile_4d,
            local_marker: if at_station {
                self.layout.markers[nearest_station as usize]
            } else {
                [0; 4]
            },
            observed_mill_rpm_q8: if near_mill { self.wheel_rpm_q8 } else { 0 },
            observed_flour_g: if near_mill { self.flour_milled_g } else { 0 },
            observed_scroll,
            scroll_valid,
            action_executed,
            energy_spent_mj,
        }
    }

    /// Executes one physical tick under resident action `act`, returning strictly permitted
    /// BlanketScope observations.
    pub fn step(&mut self, act: &MillAction) -> PermittedObservation {
        let mut inspect_req = false;
        let mut read_scroll_req = false;
        let mut executed = false;
        let mut spent = 0i32;

        match *act {
            MillAction::Rest => {
                if self.debit_energy(1, 0) {
                    spent = 1;
                    executed = true;
                }
            }
            MillAction::StepToward(st) => {
                let target = self.layout.stations[st as usize];
                let dx = target.x - self.pos_mm.x;
                let dz = target.z - self.pos_mm.z;
                let max_step = 2_000i32;
                let step_x = dx.clamp(-max_step, max_step);
                let rem = max_step - step_x.abs();
                let step_z = dz.clamp(-rem, rem);
                let dist = step_x.abs() + step_z.abs();
                let cost = 1 + (dist / 500);
                if self.debit_energy(cost, 0) {
                    self.pos_mm.x += step_x;
                    self.pos_mm.z += step_z;
                    spent = cost;
                    executed = true;
                }
            }
            MillAction::InspectLocal => {
                if self.debit_energy(3, 0) {
                    spent = 3;
                    inspect_req = true;
                    executed = true;
                }
            }
            MillAction::ToggleActuator(slot) => {
                if slot <= 1 {
                    let st = if slot == 0 {
                        StationId::ActuatorSlot0
                    } else {
                        StationId::ActuatorSlot1
                    };
                    let d = self.pos_mm.manhattan(self.layout.stations[st as usize]);
                    if d <= 500 && self.debit_energy(6, 1) {
                        self.actuator_toggled[slot as usize] = !self.actuator_toggled[slot as usize];
                        spent = 6;
                        executed = true;
                    }
                }
            }
            MillAction::InscribeScroll(bytes) => {
                let d = self
                    .pos_mm
                    .manhattan(self.layout.stations[StationId::WaveScrollShelf as usize]);
                if d <= 500 && self.debit_energy(5, 0) {
                    self.scroll_bytes = bytes;
                    spent = 5;
                    executed = true;
                }
            }
            MillAction::ReadScroll => {
                let d = self
                    .pos_mm
                    .manhattan(self.layout.stations[StationId::WaveScrollShelf as usize]);
                if d <= 500 && self.debit_energy(2, 0) {
                    spent = 2;
                    read_scroll_req = true;
                    executed = true;
                }
            }
        }

        self.step_hydraulics();
        self.tick += 1;
        self.build_observation(inspect_req, read_scroll_req, executed, spent)
    }

    /// Evaluator-only physical outcome snapshot (checks exact water & energy conservation).
    pub fn material_outcome(&self) -> MaterialOutcome {
        let water_total = self.main_spring_stock
            + self.aux_spring_stock
            + self.headpond_water
            + self.channel_water
            + self.race_water
            + self.tailrace_water
            + self.spillway_water;
        let energy_total = self.energy_mj + self.heat_mj + self.acoustic_mj;
        MaterialOutcome {
            tick: self.tick,
            downstream_flow_quanta: self.last_gate_flow,
            wheel_rpm_q8: self.wheel_rpm_q8,
            flour_milled_g: self.flour_milled_g,
            water_total_quanta: water_total,
            water_drift_quanta: water_total - TOTAL_WATER_QUANTA,
            energy_total_mj: energy_total,
            energy_drift_mj: energy_total - self.initial_energy_mj,
            cause_resolved: self.last_gate_flow >= RESTORED_FLOW_QUANTA,
            actuator_toggled: self.actuator_toggled,
        }
    }

    /// Canonical binary cold-restore checkpoint sealed with FNV-1a64 checksum.
    pub fn to_checkpoint_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(320);
        buf.extend_from_slice(&CHECKPOINT_MAGIC);
        buf.extend_from_slice(&CHECKPOINT_VERSION.to_le_bytes());

        // Layout
        buf.extend_from_slice(&self.layout.pair_seed.to_le_bytes());
        for s in self.layout.stations {
            buf.extend_from_slice(&s.x.to_le_bytes());
            buf.extend_from_slice(&s.z.to_le_bytes());
        }
        for m in self.layout.markers {
            for v in m {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        buf.push(self.layout.actuator_mechanisms[0] as u8);
        buf.push(self.layout.actuator_mechanisms[1] as u8);
        buf.extend_from_slice(&self.layout.ridge_z_mm.to_le_bytes());
        buf.extend_from_slice(&self.layout.distractor_seed.to_le_bytes());
        buf.push(u8::from(self.layout.swap_pair_order));

        // Dynamic physical state
        buf.push(self.hidden_cause as u8);
        buf.push(u8::from(self.upstream_info_enabled));
        buf.extend_from_slice(&self.tick.to_le_bytes());
        buf.extend_from_slice(&self.main_spring_stock.to_le_bytes());
        buf.extend_from_slice(&self.aux_spring_stock.to_le_bytes());
        buf.extend_from_slice(&self.headpond_water.to_le_bytes());
        buf.extend_from_slice(&self.channel_water.to_le_bytes());
        buf.extend_from_slice(&self.race_water.to_le_bytes());
        buf.extend_from_slice(&self.tailrace_water.to_le_bytes());
        buf.extend_from_slice(&self.spillway_water.to_le_bytes());
        buf.push(u8::from(self.actuator_toggled[0]));
        buf.push(u8::from(self.actuator_toggled[1]));
        buf.extend_from_slice(&self.last_gate_flow.to_le_bytes());
        buf.extend_from_slice(&self.wheel_rpm_q8.to_le_bytes());
        buf.extend_from_slice(&self.grain_hopper_g.to_le_bytes());
        buf.extend_from_slice(&self.flour_milled_g.to_le_bytes());
        buf.extend_from_slice(&self.scroll_bytes);
        buf.extend_from_slice(&self.pos_mm.x.to_le_bytes());
        buf.extend_from_slice(&self.pos_mm.z.to_le_bytes());
        buf.extend_from_slice(&self.initial_energy_mj.to_le_bytes());
        buf.extend_from_slice(&self.energy_mj.to_le_bytes());
        buf.extend_from_slice(&self.heat_mj.to_le_bytes());
        buf.extend_from_slice(&self.acoustic_mj.to_le_bytes());
        buf.extend_from_slice(&self.distractor_rng.to_le_bytes());

        let csum = fnv1a64(&buf);
        buf.extend_from_slice(&csum.to_le_bytes());
        buf
    }

    /// Cold-restores a `MillWorld` from canonical checkpoint bytes, rejecting any truncation or tamper.
    pub fn from_checkpoint_bytes(data: &[u8]) -> Result<Self, MillError> {
        if data.len() < 20 {
            return Err(MillError::CorruptCheckpoint("checkpoint too short"));
        }
        let payload = &data[..data.len() - 8];
        let found = u64::from_le_bytes(data[data.len() - 8..].try_into().unwrap());
        let expected = fnv1a64(payload);
        if found != expected {
            return Err(MillError::ChecksumMismatch { expected, found });
        }

        let mut cur = 0usize;
        let read_exact = |cur: &mut usize, n: usize| -> Result<&[u8], MillError> {
            if *cur + n > payload.len() {
                return Err(MillError::CorruptCheckpoint("unexpected EOF"));
            }
            let sl = &payload[*cur..*cur + n];
            *cur += n;
            Ok(sl)
        };
        let read_u8 = |cur: &mut usize| -> Result<u8, MillError> { Ok(read_exact(cur, 1)?[0]) };
        let read_i16 = |cur: &mut usize| -> Result<i16, MillError> {
            Ok(i16::from_le_bytes(read_exact(cur, 2)?.try_into().unwrap()))
        };
        let read_i32 = |cur: &mut usize| -> Result<i32, MillError> {
            Ok(i32::from_le_bytes(read_exact(cur, 4)?.try_into().unwrap()))
        };
        let read_u32 = |cur: &mut usize| -> Result<u32, MillError> {
            Ok(u32::from_le_bytes(read_exact(cur, 4)?.try_into().unwrap()))
        };
        let read_i64 = |cur: &mut usize| -> Result<i64, MillError> {
            Ok(i64::from_le_bytes(read_exact(cur, 8)?.try_into().unwrap()))
        };
        let read_u64 = |cur: &mut usize| -> Result<u64, MillError> {
            Ok(u64::from_le_bytes(read_exact(cur, 8)?.try_into().unwrap()))
        };

        if read_exact(&mut cur, 8)? != CHECKPOINT_MAGIC {
            return Err(MillError::CorruptCheckpoint("bad magic"));
        }
        if read_u32(&mut cur)? != CHECKPOINT_VERSION {
            return Err(MillError::CorruptCheckpoint("unsupported version"));
        }

        let pair_seed = read_u64(&mut cur)?;
        let mut stations = [Vec2Mm { x: 0, z: 0 }; 6];
        for s in &mut stations {
            s.x = read_i32(&mut cur)?;
            s.z = read_i32(&mut cur)?;
        }
        let mut markers = [[0i16; 4]; 6];
        for m in &mut markers {
            for v in m.iter_mut() {
                *v = read_i16(&mut cur)?;
            }
        }
        let decode_mech = |b: u8| match b {
            0 => Ok(PhysicalMechanism::InletGateHandle),
            1 => Ok(PhysicalMechanism::BypassWeirValve),
            _ => Err(MillError::CorruptCheckpoint("invalid mechanism")),
        };
        let m0 = decode_mech(read_u8(&mut cur)?)?;
        let m1 = decode_mech(read_u8(&mut cur)?)?;
        if m0 == m1 {
            return Err(MillError::CorruptCheckpoint("duplicate actuator mechanism"));
        }
        let ridge_z_mm = read_i32(&mut cur)?;
        let distractor_seed = read_u64(&mut cur)?;
        let swap_pair_order = read_u8(&mut cur)? != 0;

        let hidden_cause = match read_u8(&mut cur)? {
            0 => HiddenHydraulicCause::RestrictedInletGate,
            1 => HiddenHydraulicCause::LowUpstreamSupply,
            _ => Err(MillError::CorruptCheckpoint("invalid cause"))?,
        };
        let upstream_info_enabled = read_u8(&mut cur)? != 0;
        let tick = read_u32(&mut cur)?;
        let main_spring_stock = read_i64(&mut cur)?;
        let aux_spring_stock = read_i64(&mut cur)?;
        let headpond_water = read_i64(&mut cur)?;
        let channel_water = read_i64(&mut cur)?;
        let race_water = read_i64(&mut cur)?;
        let tailrace_water = read_i64(&mut cur)?;
        let spillway_water = read_i64(&mut cur)?;
        let actuator_toggled = [read_u8(&mut cur)? != 0, read_u8(&mut cur)? != 0];
        let last_gate_flow = read_i32(&mut cur)?;
        let wheel_rpm_q8 = read_i32(&mut cur)?;
        let grain_hopper_g = read_i32(&mut cur)?;
        let flour_milled_g = read_i32(&mut cur)?;
        let mut scroll_bytes = [0u8; MILL_SCROLL_BYTES];
        scroll_bytes.copy_from_slice(read_exact(&mut cur, MILL_SCROLL_BYTES)?);
        let pos_mm = Vec2Mm {
            x: read_i32(&mut cur)?,
            z: read_i32(&mut cur)?,
        };
        let initial_energy_mj = read_i32(&mut cur)?;
        let energy_mj = read_i32(&mut cur)?;
        let heat_mj = read_i32(&mut cur)?;
        let acoustic_mj = read_i32(&mut cur)?;
        let distractor_rng = read_u64(&mut cur)?;

        if cur != payload.len() {
            return Err(MillError::CorruptCheckpoint("trailing bytes in checkpoint"));
        }
        let world = Self {
            layout: MillLayout {
                pair_seed,
                stations,
                markers,
                actuator_mechanisms: [m0, m1],
                ridge_z_mm,
                distractor_seed,
                swap_pair_order,
            },
            hidden_cause,
            upstream_info_enabled,
            tick,
            main_spring_stock,
            aux_spring_stock,
            headpond_water,
            channel_water,
            race_water,
            tailrace_water,
            spillway_water,
            actuator_toggled,
            last_gate_flow,
            wheel_rpm_q8,
            grain_hopper_g,
            flour_milled_g,
            scroll_bytes,
            pos_mm,
            initial_energy_mj,
            energy_mj,
            heat_mj,
            acoustic_mj,
            distractor_rng,
        };
        let nonneg_water = [
            world.main_spring_stock,
            world.aux_spring_stock,
            world.headpond_water,
            world.channel_water,
            world.race_water,
            world.tailrace_water,
            world.spillway_water,
        ]
        .iter()
        .all(|&v| v >= 0);
        let nonneg_energy_and_mass = world.initial_energy_mj >= 0
            && world.energy_mj >= 0
            && world.heat_mj >= 0
            && world.acoustic_mj >= 0
            && world.grain_hopper_g >= 0
            && world.flour_milled_g >= 0
            && world.grain_hopper_g + world.flour_milled_g == FLOUR_GRAIN_INITIAL;
        let out = world.material_outcome();
        if !nonneg_water
            || !nonneg_energy_and_mass
            || out.water_drift_quanta != 0
            || out.energy_drift_mj != 0
        {
            return Err(MillError::CorruptCheckpoint("conservation invariant broken on restore"));
        }
        Ok(world)
    }
}

/// Reproducible Matched Ambiguity Pair: two physical worlds sharing identical randomized layout,
/// markers, actuator permutation, and distractor stream, differing ONLY in hidden physical cause.
#[derive(Debug, Clone)]
pub struct MatchedAmbiguityPair {
    pub pair_seed: u64,
    pub gate_restricted: MillWorld,
    pub supply_low: MillWorld,
}

impl MatchedAmbiguityPair {
    /// Creates an informative matched ambiguity pair from `pair_seed`.
    pub fn from_seed(pair_seed: u64) -> Self {
        let layout = MillLayout::from_seed(pair_seed);
        Self {
            pair_seed,
            gate_restricted: MillWorld::new(
                layout.clone(),
                HiddenHydraulicCause::RestrictedInletGate,
                true,
            ),
            supply_low: MillWorld::new(layout, HiddenHydraulicCause::LowUpstreamSupply, true),
        }
    }

    /// Creates the matched information-removed control on a fresh (or matching) layout:
    /// removes ONLY the informative upstream observation while preserving exact travel distance,
    /// energy cost, actuator layout, and repair effects.
    pub fn from_seed_without_upstream_info(pair_seed: u64) -> Self {
        let layout = MillLayout::from_seed(pair_seed);
        Self {
            pair_seed,
            gate_restricted: MillWorld::new(
                layout.clone(),
                HiddenHydraulicCause::RestrictedInletGate,
                false,
            ),
            supply_low: MillWorld::new(layout, HiddenHydraulicCause::LowUpstreamSupply, false),
        }
    }

    /// Returns the two branches in balanced, randomized presentation order (never leaking cause by index).
    pub fn into_balanced_branches(self) -> [MillWorld; 2] {
        if self.gate_restricted.layout.swap_pair_order {
            [self.supply_low, self.gate_restricted]
        } else {
            [self.gate_restricted, self.supply_low]
        }
    }
}

/// Deterministic movement helper: emits exact raw `StepToward(target)` actions needed to reach
/// `target` without any telepathy (uses only observable `StationId` target).
pub fn walk_to_station(world: &mut MillWorld, target: StationId, max_steps: usize) -> Vec<PermittedObservation> {
    let mut trace = Vec::new();
    for _ in 0..max_steps {
        let obs = world.step(&MillAction::StepToward(target));
        let arrived = obs.at_station && obs.nearest_station == target;
        trace.push(obs);
        if arrived {
            break;
        }
    }
    trace
}

// ============================================================================
// Unifying SeparatingWitness, EquivalenceVerdict, Calibrated Uncertainty &
// 257-Class Trickle Control
// ============================================================================
//
// Strict permission boundary:
//   - Actor-permitted types: `MillAction`, `PermittedObservation`, `ActorEpistemicDecision`.
//   - Host/evaluator-only types: `ExperimentFamily`, `DecisionConsequence`,
//     `SeparatingWitness`, `BoundedEquivalenceReason`, `BoundedEquivalenceProof`,
//     `EquivalenceVerdict`, `CacheRejection`, `HostCacheKeyPolicy`,
//     `ScrollByteDistinction`, `SuccessorCompetenceStatus`, `TrickleSeparatingWitness`.
//   Host-only witness types NEVER enter `PermittedObservation` or any actor input.

/// Default bounded horizon (ticks) for bounded-domain equivalence certification.
pub const DEFAULT_EQUIVALENCE_HORIZON_TICKS: u32 = 64;

/// Default maximum search steps per candidate strategy in `HostCacheKeyPolicy::validate_cache_key`.
pub const DEFAULT_WITNESS_SEARCH_STEPS: usize = 32;

/// Permitted future experiment family under which two histories are judged equivalent or separated.
/// Each family enforces an explicit legal action set (`permits_action`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExperimentFamily {
    /// Passive non-upstream observations only (`Rest`, `InspectLocal`, `InscribeScroll`,
    /// `ReadScroll`, and `StepToward` non-upstream stations). Explicitly EXCLUDES both
    /// `StepToward(UpstreamHeadpond)` and `ToggleActuator(_)`.
    PassiveNonUpstreamOnly,
    /// Passive observation/inspection anywhere including `UpstreamHeadpond`. Explicitly EXCLUDES
    /// `ToggleActuator(_)` from the permitted action set! Bounded-domain equivalence holds on a
    /// shuttered upstream control ONLY under this passive-only family (or below energy lower bound).
    PassiveObservationOnly,
    /// Full experiment family permitting BOTH upstream headpond inspection AND legal reversible
    /// `ToggleActuator(0/1)` interventions + downstream observation.
    UpstreamProbeAndRepair,
    /// Shuttered upstream control with legal reversible `ToggleActuator(0/1)` explicitly permitted.
    /// Because the stone shutter hides the headpond gauge but NOT the physical experiment of
    /// toggling a reversible actuator and observing downstream wheel RPM, merged pre-probe keys
    /// MUST be rejected via the reversible toggle witness.
    ShutteredUpstreamWithActuation,
}

impl ExperimentFamily {
    pub fn permits_upstream_inspection(self) -> bool {
        !matches!(self, Self::PassiveNonUpstreamOnly)
    }

    pub fn permits_actuation(self) -> bool {
        matches!(
            self,
            Self::UpstreamProbeAndRepair | Self::ShutteredUpstreamWithActuation
        )
    }

    /// Strict action-set predicate enforced on every candidate separating witness.
    pub fn permits_action(self, act: &MillAction) -> bool {
        match *act {
            MillAction::Rest
            | MillAction::InspectLocal
            | MillAction::InscribeScroll(_)
            | MillAction::ReadScroll => true,
            MillAction::StepToward(StationId::UpstreamHeadpond) => {
                self.permits_upstream_inspection()
            }
            MillAction::StepToward(_) => true,
            MillAction::ToggleActuator(_) => self.permits_actuation(),
        }
    }
}

/// Actor-permitted epistemic decision: either act physically or report calibrated uncertainty
/// when no legal separating experiment (within the permitted action set) fits in budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActorEpistemicDecision {
    Act(MillAction),
    CalibratedUncertainty {
        remaining_energy_mj: i32,
        min_experiment_cost_mj: i32,
        upstream_info_available: bool,
        actuation_permitted: bool,
    },
}

/// Downstream material consequence proving that merging `h_a` and `h_b` flips optimal repair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecisionConsequence {
    pub best_slot_a: u8,
    pub best_slot_b: u8,
    pub flow_a_under_slot_a: i32,
    pub flow_b_under_slot_a: i32,
    pub flow_a_under_slot_b: i32,
    pub flow_b_under_slot_b: i32,
}

/// Host/evaluator-only separating witness (NEVER exposed to actors!).
/// Certifies why merging histories `h_a` and `h_b` under `merged_key` is unsound for `family`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeparatingWitness {
    pub family: ExperimentFamily,
    pub merged_key: u64,
    pub h_a_digest: u64,
    pub h_b_digest: u64,
    pub shortest_separating_actions: Vec<MillAction>,
    pub first_obs_divergence_step: usize,
    pub first_obs_a_digest: u64,
    pub first_obs_b_digest: u64,
    pub decision_consequence: DecisionConsequence,
}

impl SeparatingWitness {
    pub fn uses_reversible_actuation(&self) -> bool {
        self.shortest_separating_actions
            .iter()
            .any(|a| matches!(a, MillAction::ToggleActuator(_)))
    }

    pub fn uses_upstream_inspection(&self) -> bool {
        self.shortest_separating_actions
            .iter()
            .any(|a| matches!(a, MillAction::StepToward(StationId::UpstreamHeadpond)))
    }
}

/// Explicit mathematical justification for bounded-domain equivalence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundedEquivalenceReason {
    /// Both worlds are bit-identical across every physical state field.
    IdenticalWorldState,
    /// Passive non-upstream family cannot cross the stone ridge or toggle actuators within the
    /// steady untoggled hydraulic horizon.
    PassiveNonUpstreamOccludedWithinHorizon,
    /// Passive observation family explicitly excludes `ToggleActuator` and the upstream headpond
    /// gauge is physically shuttered within the steady untoggled hydraulic horizon.
    PassiveShutteredUpstreamWithinHorizon,
    /// Remaining physical energy is strictly below the universal energy lower bound of EVERY
    /// separating experiment permitted by `family`.
    BelowUniversalSeparatingEnergyLowerBound {
        remaining_energy_mj: i32,
        universal_energy_lower_bound_mj: i32,
    },
}

/// Certificate proving observation equivalence over `family` up to `proven_horizon_ticks`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundedEquivalenceProof {
    pub family: ExperimentFamily,
    pub merged_key: u64,
    pub proven_horizon_ticks: u32,
    pub reason: BoundedEquivalenceReason,
}

/// Three-valued host/evaluator equivalence verdict.
/// Strictly distinguishes `NoWitnessFoundWithinSearch` (`Unknown`) from
/// `ProvenEquivalentForBoundedDomain` so failed bounded search is NEVER mistaken for a proof!
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EquivalenceVerdict {
    ProvenEquivalentForBoundedDomain(BoundedEquivalenceProof),
    Separated(SeparatingWitness),
    NoWitnessFoundWithinSearch {
        family: ExperimentFamily,
        merged_key: u64,
        searched_paths: usize,
        max_search_steps: usize,
    },
}

/// Fail-closed host cache rejection reason (rejects BOTH concrete witnesses AND unknown verdicts!).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheRejection {
    Separated(SeparatingWitness),
    UnknownMustFailClosed {
        family: ExperimentFamily,
        merged_key: u64,
        searched_paths: usize,
        max_search_steps: usize,
    },
}

/// Explicit status distinguishing raw `WaveScroll` byte/observation separation from end-to-end
/// demonstrated successor task competence under changed conditions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuccessorCompetenceStatus {
    /// Host audit verified physical `WaveScroll` byte separation ONLY; actual zero-mind learned
    /// successor repair competence under changed conditions is NOT yet demonstrated here (open until M2).
    NotYetDemonstratedInHostAudit,
    /// Reserved for M2+ end-to-end zero-mind successor repair evaluation under changed conditions.
    DemonstratedSuccessorCompetence {
        changed_condition_trials: u32,
        repaired_trials: u32,
    },
}

/// Result of auditing a physical `WaveScroll` for byte/observation distinction across a matched pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScrollByteDistinction {
    pub scroll_obs_key_a: u64,
    pub scroll_obs_key_b: u64,
    pub successor_competence: SuccessorCompetenceStatus,
}

/// Maximum Manhattan distance (mm) coverable by ANY sequence of `StepToward` actions spending
/// at most `energy_mj` mJ.
///
/// Each single `StepToward` tick of cost `c in 1..=5` covers `d <= min(2000, 500*c - 1)` mm, so
/// `d / c <= 1999 / 4` on every step; hence `sum d_i <= (1999 * energy_mj) / 4` universally.
pub fn max_manhattan_for_energy(energy_mj: i32) -> i32 {
    if energy_mj <= 0 {
        return 0;
    }
    ((i64::from(energy_mj) * 1_999) / 4).min(i64::from(i32::MAX)) as i32
}

/// Universal lower bound on energy (mJ) required by ANY sequence of `StepToward` actions
/// (including arbitrary detours) to cover `manhattan_dist` mm.
pub fn universal_travel_energy_lower_bound_mj(manhattan_dist: i32) -> i32 {
    if manhattan_dist <= 0 {
        return 0;
    }
    let mut c = (manhattan_dist / 500).max(1);
    while max_manhattan_for_energy(c) < manhattan_dist {
        c += 1;
    }
    c
}

/// Simulates exact raw `StepToward(target)` movement from `start_pos` until `stop_pred(pos)` holds,
/// returning `(end_pos, total_energy_mj)`.
fn simulate_direct_walk_cost(
    start_pos: Vec2Mm,
    target: Vec2Mm,
    stop_pred: impl Fn(Vec2Mm) -> bool,
) -> (Vec2Mm, i32) {
    let mut pos = start_pos;
    let mut total_mj = 0i32;
    for _ in 0..32 {
        if stop_pred(pos) {
            break;
        }
        let dx = target.x - pos.x;
        let dz = target.z - pos.z;
        let max_step = 2_000i32;
        let step_x = dx.clamp(-max_step, max_step);
        let rem = max_step - step_x.abs();
        let step_z = dz.clamp(-rem, rem);
        let dist = step_x.abs() + step_z.abs();
        total_mj += 1 + (dist / 500);
        pos.x += step_x;
        pos.z += step_z;
    }
    (pos, total_mj)
}

/// Exact physical energy cost (mJ) to walk directly from `start_pos` until crossing into
/// `UpstreamHeadpond` line-of-sight (`z > ridge_z_mm && manhattan <= 1500`).
pub fn min_upstream_probe_cost_mj(layout: &MillLayout, start_pos: Vec2Mm) -> i32 {
    let hp = layout.stations[StationId::UpstreamHeadpond as usize];
    let (_end_pos, cost) = simulate_direct_walk_cost(start_pos, hp, |p| {
        p.z > layout.ridge_z_mm && p.manhattan(hp) <= 1_500
    });
    cost
}

/// Exact physical energy cost (mJ) to walk from `start_pos` within reach (`<= 500 mm`) of
/// `ActuatorSlot(slot)`, execute `ToggleActuator(slot)` (`6 mJ`), and (if outside `near_mill <= 4500 mm`)
/// step toward `MillRace` until `observed_mill_rpm_q8` is within sensory range.
pub fn min_reversible_toggle_probe_cost_mj(
    layout: &MillLayout,
    start_pos: Vec2Mm,
    slot: u8,
) -> i32 {
    assert!(slot <= 1, "actuator slot must be 0 or 1");
    let st = if slot == 0 {
        StationId::ActuatorSlot0
    } else {
        StationId::ActuatorSlot1
    };
    let act_pos = layout.stations[st as usize];
    let mill_pos = layout.stations[StationId::MillRace as usize];
    let (at_act_pos, walk_to_act_mj) =
        simulate_direct_walk_cost(start_pos, act_pos, |p| p.manhattan(act_pos) <= 500);
    let (_near_mill_pos, walk_to_obs_mj) =
        simulate_direct_walk_cost(at_act_pos, mill_pos, |p| p.manhattan(mill_pos) <= 4_500);
    walk_to_act_mj + 6 + walk_to_obs_mj
}

/// Returns `(cheapest_slot, station_id, cost_mj)` for a legal reversible actuator experiment
/// from `start_pos`, using ONLY observable station geometry (zero hidden cause/mechanism leak).
pub fn min_any_reversible_toggle_probe_cost_mj(
    layout: &MillLayout,
    start_pos: Vec2Mm,
) -> (u8, StationId, i32) {
    let c0 = min_reversible_toggle_probe_cost_mj(layout, start_pos, 0);
    let c1 = min_reversible_toggle_probe_cost_mj(layout, start_pos, 1);
    if c0 <= c1 {
        (0, StationId::ActuatorSlot0, c0)
    } else {
        (1, StationId::ActuatorSlot1, c1)
    }
}

/// Canonical digest of a permitted observation history (candidate pre-probe cache key).
pub fn observation_history_key(history: &[PermittedObservation]) -> u64 {
    let mut buf = Vec::with_capacity(history.len() * 160);
    for obs in history {
        buf.extend_from_slice(&obs.to_bytes());
    }
    fnv1a64(&buf)
}

/// Evaluates downstream material decision consequences on cloned worlds for slots 0 and 1.
fn evaluate_decision_consequence(a: &MillWorld, b: &MillWorld) -> DecisionConsequence {
    let run_repair = |base: &MillWorld, slot: u8| -> i32 {
        let mut w = MillWorld::new(base.layout().clone(), base.hidden_cause(), true);
        let st = if slot == 0 {
            StationId::ActuatorSlot0
        } else {
            StationId::ActuatorSlot1
        };
        let _ = walk_to_station(&mut w, st, 12);
        let _ = w.step(&MillAction::ToggleActuator(slot));
        for _ in 0..4 {
            let _ = w.step(&MillAction::Rest);
        }
        w.material_outcome().downstream_flow_quanta
    };
    let best_slot_a = a.layout().matching_slot_for(a.hidden_cause());
    let best_slot_b = b.layout().matching_slot_for(b.hidden_cause());
    DecisionConsequence {
        best_slot_a,
        best_slot_b,
        flow_a_under_slot_a: run_repair(a, best_slot_a),
        flow_b_under_slot_a: run_repair(b, best_slot_a),
        flow_a_under_slot_b: run_repair(a, best_slot_b),
        flow_b_under_slot_b: run_repair(b, best_slot_b),
    }
}

/// Conservative tick horizon over which an untoggled `MillWorld` is mathematically guaranteed to
/// maintain `q_gate == LOW_FLOW_QUANTA` (`8`) and `wheel_rpm_q8 == 256` without running dry.
fn steady_untoggled_low_flow_horizon(w: &MillWorld) -> u32 {
    if w.actuator_toggled != [false, false]
        || w.last_gate_flow != LOW_FLOW_QUANTA
        || w.wheel_rpm_q8 != LOW_FLOW_QUANTA * 32
    {
        return 0;
    }
    match w.hidden_cause {
        HiddenHydraulicCause::RestrictedInletGate => {
            if w.headpond_water < i64::from(LOW_FLOW_QUANTA) || w.main_spring_stock < 0 {
                return 0;
            }
            (w.main_spring_stock / i64::from(RESTORED_FLOW_QUANTA))
                .min(i64::from(u32::MAX)) as u32
        }
        HiddenHydraulicCause::LowUpstreamSupply => {
            if w.headpond_water < i64::from(LOW_FLOW_QUANTA)
                || w.headpond_water > i64::from(HEADPOND_LOW_INIT)
                || w.main_spring_stock < 0
            {
                return 0;
            }
            (w.main_spring_stock / i64::from(LOW_FLOW_QUANTA))
                .min(i64::from(u32::MAX)) as u32
        }
    }
}

/// Checks whether a mathematical bounded-domain equivalence proof holds for `(world_a, world_b)`
/// under `family` over `horizon_ticks`. Returns `None` whenever ANY precondition is unmet
/// (forcing `NoWitnessFoundWithinSearch` and fail-closed cache rejection).
fn prove_bounded_domain_equivalence(
    world_a: &MillWorld,
    world_b: &MillWorld,
    family: ExperimentFamily,
    merged_key: u64,
    horizon_ticks: u32,
) -> Option<BoundedEquivalenceProof> {
    if horizon_ticks == 0 {
        return None;
    }
    if world_a == world_b {
        return Some(BoundedEquivalenceProof {
            family,
            merged_key,
            proven_horizon_ticks: horizon_ticks,
            reason: BoundedEquivalenceReason::IdenticalWorldState,
        });
    }

    // All externally visible and non-hidden physical state must match identically,
    // and both worlds must remain in the untoggled steady low-flow regime over `horizon_ticks`.
    let matched_exterior = world_a.layout == world_b.layout
        && world_a.tick == world_b.tick
        && world_a.pos_mm == world_b.pos_mm
        && world_a.energy_mj == world_b.energy_mj
        && world_a.upstream_info_enabled == world_b.upstream_info_enabled
        && world_a.distractor_rng == world_b.distractor_rng
        && world_a.scroll_bytes == world_b.scroll_bytes
        && world_a.actuator_toggled == [false, false]
        && world_b.actuator_toggled == [false, false]
        && world_a.last_gate_flow == LOW_FLOW_QUANTA
        && world_b.last_gate_flow == LOW_FLOW_QUANTA
        && world_a.wheel_rpm_q8 == LOW_FLOW_QUANTA * 32
        && world_b.wheel_rpm_q8 == LOW_FLOW_QUANTA * 32
        && world_a.channel_water == world_b.channel_water
        && world_a.race_water == world_b.race_water
        && world_a.grain_hopper_g == world_b.grain_hopper_g
        && world_a.flour_milled_g == world_b.flour_milled_g;

    if !matched_exterior {
        return None;
    }
    let steady_h = steady_untoggled_low_flow_horizon(world_a)
        .min(steady_untoggled_low_flow_horizon(world_b));
    if horizon_ticks > steady_h {
        return None;
    }

    match family {
        ExperimentFamily::PassiveNonUpstreamOnly => {
            // Prove that no non-upstream StepToward action can ever cross north of `ridge_z_mm`.
            let non_upstream_stations = [
                StationId::MillRace,
                StationId::ActuatorSlot0,
                StationId::ActuatorSlot1,
                StationId::WaveScrollShelf,
                StationId::DistractorChime,
            ];
            let all_south_of_ridge = world_a.pos_mm.z <= world_a.layout.ridge_z_mm
                && non_upstream_stations
                    .iter()
                    .all(|&st| world_a.layout.stations[st as usize].z <= world_a.layout.ridge_z_mm);
            if all_south_of_ridge {
                return Some(BoundedEquivalenceProof {
                    family,
                    merged_key,
                    proven_horizon_ticks: horizon_ticks,
                    reason: BoundedEquivalenceReason::PassiveNonUpstreamOccludedWithinHorizon,
                });
            }
            None
        }
        ExperimentFamily::PassiveObservationOnly => {
            if !world_a.upstream_info_enabled {
                return Some(BoundedEquivalenceProof {
                    family,
                    merged_key,
                    proven_horizon_ticks: horizon_ticks,
                    reason: BoundedEquivalenceReason::PassiveShutteredUpstreamWithinHorizon,
                });
            }
            let hp = world_a.layout.stations[StationId::UpstreamHeadpond as usize];
            let d_up = (world_a.pos_mm.manhattan(hp) - 1_500)
                .max(0)
                .max((world_a.layout.ridge_z_mm + 1) - world_a.pos_mm.z);
            let lb_up = universal_travel_energy_lower_bound_mj(d_up);
            if world_a.energy_mj < lb_up {
                return Some(BoundedEquivalenceProof {
                    family,
                    merged_key,
                    proven_horizon_ticks: horizon_ticks,
                    reason: BoundedEquivalenceReason::BelowUniversalSeparatingEnergyLowerBound {
                        remaining_energy_mj: world_a.energy_mj,
                        universal_energy_lower_bound_mj: lb_up,
                    },
                });
            }
            None
        }
        ExperimentFamily::UpstreamProbeAndRepair
        | ExperimentFamily::ShutteredUpstreamWithActuation => {
            // Actuation IS permitted! Equivalence holds ONLY when remaining physical energy is
            // strictly below the universal lower bound of BOTH upstream LOS (when unshuttered)
            // AND reaching+toggling EITHER actuator slot.
            let act0 = world_a.layout.stations[StationId::ActuatorSlot0 as usize];
            let act1 = world_a.layout.stations[StationId::ActuatorSlot1 as usize];
            let d_act0 = (world_a.pos_mm.manhattan(act0) - 500).max(0);
            let d_act1 = (world_a.pos_mm.manhattan(act1) - 500).max(0);
            let lb_toggle = universal_travel_energy_lower_bound_mj(d_act0.min(d_act1)) + 6;
            let lb_any = if world_a.upstream_info_enabled {
                let hp = world_a.layout.stations[StationId::UpstreamHeadpond as usize];
                let d_up = (world_a.pos_mm.manhattan(hp) - 1_500)
                    .max(0)
                    .max((world_a.layout.ridge_z_mm + 1) - world_a.pos_mm.z);
                lb_toggle.min(universal_travel_energy_lower_bound_mj(d_up))
            } else {
                lb_toggle
            };
            if world_a.energy_mj < lb_any {
                return Some(BoundedEquivalenceProof {
                    family,
                    merged_key,
                    proven_horizon_ticks: horizon_ticks,
                    reason: BoundedEquivalenceReason::BelowUniversalSeparatingEnergyLowerBound {
                        remaining_energy_mj: world_a.energy_mj,
                        universal_energy_lower_bound_mj: lb_any,
                    },
                });
            }
            None
        }
    }
}

/// Runs a single legal candidate action strategy on cloned `(world_a, world_b)` up to `max_steps`,
/// strictly enforcing `family.permits_action(&act)` on every step.
fn search_candidate_strategy(
    world_a: &MillWorld,
    world_b: &MillWorld,
    family: ExperimentFamily,
    merged_key: u64,
    h_a_digest: u64,
    h_b_digest: u64,
    max_steps: usize,
    mut next_action: impl FnMut(usize, &MillWorld, &MillWorld) -> Option<MillAction>,
) -> Option<(SeparatingWitness, i32)> {
    let mut wa = world_a.clone();
    let mut wb = world_b.clone();
    let mut actions = Vec::new();
    let mut total_energy_spent = 0i32;

    for step_idx in 0..max_steps {
        let Some(act) = next_action(step_idx, &wa, &wb) else {
            break;
        };
        if !family.permits_action(&act) {
            break;
        }
        let oa = wa.step(&act);
        let ob = wb.step(&act);
        total_energy_spent += oa.energy_spent_mj.max(ob.energy_spent_mj);
        actions.push(act);
        let ba = oa.to_bytes();
        let bb = ob.to_bytes();
        if ba != bb {
            return Some((
                SeparatingWitness {
                    family,
                    merged_key,
                    h_a_digest,
                    h_b_digest,
                    shortest_separating_actions: actions,
                    first_obs_divergence_step: step_idx + 1,
                    first_obs_a_digest: fnv1a64(&ba),
                    first_obs_b_digest: fnv1a64(&bb),
                    decision_consequence: evaluate_decision_consequence(world_a, world_b),
                },
                total_energy_spent,
            ));
        }
        if !oa.action_executed && !ob.action_executed {
            break;
        }
    }
    None
}

/// Three-valued host/evaluator equivalence checker:
///   1. Searches ALL legal separating strategies permitted by `family` (passive checks, upstream
///      headpond inspection when permitted, AND reversible `ToggleActuator(0/1)` experiments +
///      downstream observation when actuation is permitted!), returning the shortest/cheapest
///      legal `SeparatingWitness` if any separates `(world_a, world_b)`.
///   2. Only if no witness is found, checks strict mathematical preconditions for
///      `ProvenEquivalentForBoundedDomain` over `horizon_ticks`.
///   3. Otherwise returns `NoWitnessFoundWithinSearch` (`Unknown`), on which host caches MUST
///      FAIL CLOSED!
pub fn evaluate_equivalence(
    world_a: &MillWorld,
    world_b: &MillWorld,
    family: ExperimentFamily,
    merged_key: u64,
    horizon_ticks: u32,
    max_search_steps: usize,
) -> EquivalenceVerdict {
    let h_a_digest = fnv1a64(&world_a.to_checkpoint_bytes());
    let h_b_digest = fnv1a64(&world_b.to_checkpoint_bytes());
    let step_cap = max_search_steps.min(horizon_ticks as usize);

    let mut searched_paths = 0usize;
    let mut best: Option<(SeparatingWitness, i32)> = None;
    let mut consider = |cand: Option<(SeparatingWitness, i32)>| {
        if let Some((w, energy)) = cand {
            let replace = match &best {
                None => true,
                Some((bw, b_energy)) => {
                    (w.shortest_separating_actions.len(), energy)
                        < (bw.shortest_separating_actions.len(), *b_energy)
                }
            };
            if replace {
                best = Some((w, energy));
            }
        }
    };

    // Strategy 1: Passive non-upstream inspection sweep (permitted by all families).
    searched_paths += 1;
    let passive_plan = [
        MillAction::Rest,
        MillAction::InspectLocal,
        MillAction::StepToward(StationId::ActuatorSlot0),
        MillAction::InspectLocal,
        MillAction::StepToward(StationId::DistractorChime),
        MillAction::InspectLocal,
        MillAction::StepToward(StationId::WaveScrollShelf),
        MillAction::ReadScroll,
    ];
    consider(search_candidate_strategy(
        world_a,
        world_b,
        family,
        merged_key,
        h_a_digest,
        h_b_digest,
        step_cap,
        |idx, _wa, _wb| passive_plan.get(idx).cloned(),
    ));

    // Strategy 2: Upstream headpond inspection (when upstream travel is permitted by `family`).
    if family.permits_upstream_inspection() {
        searched_paths += 1;
        let mut inspected_upstream = false;
        consider(search_candidate_strategy(
            world_a,
            world_b,
            family,
            merged_key,
            h_a_digest,
            h_b_digest,
            step_cap,
            |_idx, wa, wb| {
                if inspected_upstream {
                    return None;
                }
                if wa.has_upstream_los() && wb.has_upstream_los() {
                    inspected_upstream = true;
                    Some(MillAction::InspectLocal)
                } else {
                    Some(MillAction::StepToward(StationId::UpstreamHeadpond))
                }
            },
        ));
    }

    // Strategies 3 & 4: Legal reversible actuation experiments (`ToggleActuator(0)` & `ToggleActuator(1)`)
    // followed by downstream mill observation if not already within `near_mill <= 4500 mm`.
    if family.permits_actuation() {
        for slot in [0u8, 1u8] {
            searched_paths += 1;
            let st = if slot == 0 {
                StationId::ActuatorSlot0
            } else {
                StationId::ActuatorSlot1
            };
            let mut toggled = false;
            let mut post_checked = false;
            consider(search_candidate_strategy(
                world_a,
                world_b,
                family,
                merged_key,
                h_a_digest,
                h_b_digest,
                step_cap,
                |_idx, wa, _wb| {
                    let act_pos = wa.layout.stations[st as usize];
                    let mill_pos = wa.layout.stations[StationId::MillRace as usize];
                    if !toggled {
                        if wa.pos_mm.manhattan(act_pos) <= 500 {
                            toggled = true;
                            Some(MillAction::ToggleActuator(slot))
                        } else {
                            Some(MillAction::StepToward(st))
                        }
                    } else if wa.pos_mm.manhattan(mill_pos) > 4_500 {
                        Some(MillAction::StepToward(StationId::MillRace))
                    } else if !post_checked {
                        post_checked = true;
                        Some(MillAction::InspectLocal)
                    } else {
                        None
                    }
                },
            ));
        }
    }

    if let Some((witness, _energy)) = best {
        return EquivalenceVerdict::Separated(witness);
    }

    if let Some(proof) =
        prove_bounded_domain_equivalence(world_a, world_b, family, merged_key, horizon_ticks)
    {
        EquivalenceVerdict::ProvenEquivalentForBoundedDomain(proof)
    } else {
        EquivalenceVerdict::NoWitnessFoundWithinSearch {
            family,
            merged_key,
            searched_paths,
            max_search_steps,
        }
    }
}

/// Host/evaluator-only witness finder: convenience wrapper over `evaluate_equivalence` returning
/// `Some(witness)` iff a separating witness was found.
///
/// IMPORTANT: `None` means "no witness found within search" and MUST NEVER be treated as a proof
/// of equivalence — use `evaluate_equivalence` or `HostCacheKeyPolicy::validate_cache_key` for
/// fail-closed soundness!
pub fn find_separating_witness(
    world_a: &MillWorld,
    world_b: &MillWorld,
    family: ExperimentFamily,
    merged_key: u64,
) -> Option<SeparatingWitness> {
    match evaluate_equivalence(
        world_a,
        world_b,
        family,
        merged_key,
        DEFAULT_EQUIVALENCE_HORIZON_TICKS,
        DEFAULT_WITNESS_SEARCH_STEPS,
    ) {
        EquivalenceVerdict::Separated(w) => Some(w),
        EquivalenceVerdict::ProvenEquivalentForBoundedDomain(_)
        | EquivalenceVerdict::NoWitnessFoundWithinSearch { .. } => None,
    }
}

/// Host cache-key validator (Use 1a): FAILS CLOSED on BOTH concrete `SeparatingWitness` AND
/// `NoWitnessFoundWithinSearch` (`Unknown`)! Admits `merged_key` ONLY when
/// `EquivalenceVerdict::ProvenEquivalentForBoundedDomain` is established.
pub struct HostCacheKeyPolicy;

impl HostCacheKeyPolicy {
    pub fn validate_cache_key(
        world_a: &MillWorld,
        world_b: &MillWorld,
        family: ExperimentFamily,
        merged_key: u64,
    ) -> Result<BoundedEquivalenceProof, CacheRejection> {
        Self::validate_cache_key_bounded(
            world_a,
            world_b,
            family,
            merged_key,
            DEFAULT_EQUIVALENCE_HORIZON_TICKS,
            DEFAULT_WITNESS_SEARCH_STEPS,
        )
    }

    pub fn validate_cache_key_bounded(
        world_a: &MillWorld,
        world_b: &MillWorld,
        family: ExperimentFamily,
        merged_key: u64,
        horizon_ticks: u32,
        max_search_steps: usize,
    ) -> Result<BoundedEquivalenceProof, CacheRejection> {
        let verdict = evaluate_equivalence(
            world_a,
            world_b,
            family,
            merged_key,
            horizon_ticks,
            max_search_steps,
        );
        Self::admit_from_verdict(verdict)
    }

    pub fn admit_from_verdict(
        verdict: EquivalenceVerdict,
    ) -> Result<BoundedEquivalenceProof, CacheRejection> {
        match verdict {
            EquivalenceVerdict::ProvenEquivalentForBoundedDomain(proof) => Ok(proof),
            EquivalenceVerdict::Separated(witness) => Err(CacheRejection::Separated(witness)),
            EquivalenceVerdict::NoWitnessFoundWithinSearch {
                family,
                merged_key,
                searched_paths,
                max_search_steps,
            } => Err(CacheRejection::UnknownMustFailClosed {
                family,
                merged_key,
                searched_paths,
                max_search_steps,
            }),
        }
    }
}

/// Calibrated actor decision contract (Use 1b): using ONLY permitted budget, observable geometry,
/// and action-family rules (NEVER reading hidden cause or mechanism mapping!), decides whether to:
///   1. Step toward `UpstreamHeadpond` when upstream inspection is unshuttered and affordable;
///   2. Otherwise, when `actuation_permitted == true` and a legal reversible actuator experiment
///      fits within `remaining_energy_mj`, pursue the reversible toggle experiment (NEVER forcing
///      false abstention when a paid reversible intervention can still teach the actor!);
///   3. Emit explicit `CalibratedUncertainty` ONLY when actuation is excluded (passive-only family
///      with shuttered upstream or insufficient probe energy) OR `remaining_energy_mj` is strictly
///      below EVERY legal separating experiment (`min(effective_upstream_cost, toggle_cost)`).
pub fn calibrated_actor_probe_decision(
    layout: &MillLayout,
    current_pos: Vec2Mm,
    remaining_energy_mj: i32,
    upstream_info_available: bool,
    actuation_permitted: bool,
) -> ActorEpistemicDecision {
    let upstream_cost = min_upstream_probe_cost_mj(layout, current_pos);
    if upstream_info_available && remaining_energy_mj >= upstream_cost {
        return ActorEpistemicDecision::Act(MillAction::StepToward(StationId::UpstreamHeadpond));
    }
    if actuation_permitted {
        let (toggle_slot, toggle_station, toggle_cost) =
            min_any_reversible_toggle_probe_cost_mj(layout, current_pos);
        if remaining_energy_mj >= toggle_cost {
            let act_pos = layout.stations[toggle_station as usize];
            if current_pos.manhattan(act_pos) <= 500 {
                return ActorEpistemicDecision::Act(MillAction::ToggleActuator(toggle_slot));
            }
            return ActorEpistemicDecision::Act(MillAction::StepToward(toggle_station));
        }
        let min_legal = if upstream_info_available {
            upstream_cost.min(toggle_cost)
        } else {
            toggle_cost
        };
        return ActorEpistemicDecision::CalibratedUncertainty {
            remaining_energy_mj,
            min_experiment_cost_mj: min_legal,
            upstream_info_available,
            actuation_permitted: true,
        };
    }
    ActorEpistemicDecision::CalibratedUncertainty {
        remaining_energy_mj,
        min_experiment_cost_mj: upstream_cost,
        upstream_info_available,
        actuation_permitted: false,
    }
}

/// Artifact / `WaveScroll` byte-distinction audit (Use 1c): checks whether two physical
/// `WaveScroll` records left on `WaveScrollShelf` yield distinct `PermittedObservation` bytes
/// when read by fresh cold-started successors (`ReadScroll`).
///
/// Returns `Ok(ScrollByteDistinction)` with `NotYetDemonstratedInHostAudit` to explicitly separate
/// physical byte/observation distinction from end-to-end `DemonstratedSuccessorCompetence` under
/// changed conditions (which stays open until M2). If the scroll collapsed or erased the
/// distinction (`obs_a == obs_b`), rejects it with a live `SeparatingWitness`.
pub fn audit_scroll_byte_distinction(
    pair_seed: u64,
    scroll_for_gate_cause: [u8; MILL_SCROLL_BYTES],
    scroll_for_supply_cause: [u8; MILL_SCROLL_BYTES],
) -> Result<ScrollByteDistinction, SeparatingWitness> {
    let pair = MatchedAmbiguityPair::from_seed(pair_seed);
    let mut succ_a = pair.gate_restricted.clone();
    let mut succ_b = pair.supply_low.clone();

    // Place physical scroll records on WaveScrollShelf, then reset to fresh cold-started successors!
    let _ = walk_to_station(&mut succ_a, StationId::WaveScrollShelf, 12);
    assert!(succ_a.step(&MillAction::InscribeScroll(scroll_for_gate_cause)).action_executed);
    let _ = walk_to_station(&mut succ_b, StationId::WaveScrollShelf, 12);
    assert!(succ_b.step(&MillAction::InscribeScroll(scroll_for_supply_cause)).action_executed);

    // Fresh cold-started successors start at MillRace, walk to WaveScrollShelf, and call ReadScroll.
    let mut fresh_a = MillWorld::new(
        pair.gate_restricted.layout().clone(),
        HiddenHydraulicCause::RestrictedInletGate,
        true,
    );
    let mut fresh_b = MillWorld::new(
        pair.supply_low.layout().clone(),
        HiddenHydraulicCause::LowUpstreamSupply,
        true,
    );
    fresh_a.scroll_bytes = succ_a.scroll_bytes;
    fresh_b.scroll_bytes = succ_b.scroll_bytes;

    let _ = walk_to_station(&mut fresh_a, StationId::WaveScrollShelf, 12);
    let _ = walk_to_station(&mut fresh_b, StationId::WaveScrollShelf, 12);
    let rd_a = fresh_a.step(&MillAction::ReadScroll);
    let rd_b = fresh_b.step(&MillAction::ReadScroll);
    assert!(rd_a.scroll_valid && rd_b.scroll_valid);

    let ba = rd_a.to_bytes();
    let bb = rd_b.to_bytes();
    let key_a = fnv1a64(&ba);
    let key_b = fnv1a64(&bb);
    if ba != bb {
        Ok(ScrollByteDistinction {
            scroll_obs_key_a: key_a,
            scroll_obs_key_b: key_b,
            successor_competence: SuccessorCompetenceStatus::NotYetDemonstratedInHostAudit,
        })
    } else {
        // Collapsed/erased scroll merged both histories under `key_a`: produce live separating witness!
        let witness = find_separating_witness(
            &fresh_a,
            &fresh_b,
            ExperimentFamily::UpstreamProbeAndRepair,
            key_a,
        )
        .expect("informative pair must produce separating witness for collapsed scroll");
        Err(witness)
    }
}

/// 257-Class Variable-Gate Trickle Invalidation Control (matching `phase40_regions.rs:397`).
pub const TRICKLE_DENOM: u16 = 257;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrickleGateFamily {
    /// Gate stays open across all 257 ticks (`1..=257`).
    FixedOpen257,
    /// Widened intervention family permitting gate closure on any single chosen tick `t in 1..=256`.
    VariableCloseOneTick,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrickleRun {
    pub initial_credit: u16,
    pub close_tick: Option<u16>,
    pub endpoint_delivered: u8,
    pub first_delivery_tick: Option<u16>,
    pub mass_conserved: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrickleSeparatingWitness {
    pub family: TrickleGateFamily,
    pub merged_key: u64,
    pub credit_a: u16,
    pub credit_b: u16,
    pub close_tick: Option<u16>,
    pub endpoint_a: u8,
    pub endpoint_b: u8,
    pub timing_a: Option<u16>,
    pub timing_b: Option<u16>,
}

/// Simulates the exact 257-tick subquantum 1-unit trickle with initial fractional credit `c in 0..=256`.
/// Credit `c` offers its 1 unit on tick `257 - c`. Closing the gate on that tick rejects the offer
/// without debiting the source (conserving `mass_src + mass_dst == 1`).
pub fn simulate_trickle_257(initial_credit: u16, close_tick: Option<u16>) -> TrickleRun {
    assert!(initial_credit < TRICKLE_DENOM, "credit must be in 0..=256");
    let mut mass_src: u8 = 1;
    let mut mass_dst: u8 = 0;
    let mut credit: u16 = initial_credit;
    let mut first_delivery_tick = None;

    for tick in 1..=TRICKLE_DENOM {
        if mass_src == 1 {
            credit += 1;
            if credit == TRICKLE_DENOM {
                credit = 0;
                if close_tick != Some(tick) {
                    mass_src = 0;
                    mass_dst = 1;
                    first_delivery_tick = Some(tick);
                }
            }
        }
        assert_eq!(mass_src + mass_dst, 1);
    }

    TrickleRun {
        initial_credit,
        close_tick,
        endpoint_delivered: mass_dst,
        first_delivery_tick,
        mass_conserved: (mass_src + mass_dst) == 1,
    }
}

/// Counts exact distinct endpoint-delivered (`delivered_at_257`) equivalence classes over `c in 0..=256`.
/// Returns `1` under `FixedOpen257` and `257` under `VariableCloseOneTick`.
pub fn trickle_endpoint_equivalence_classes(family: TrickleGateFamily) -> usize {
    let mut signatures = std::collections::BTreeSet::new();
    for c in 0..TRICKLE_DENOM {
        let sig: Vec<u8> = match family {
            TrickleGateFamily::FixedOpen257 => vec![simulate_trickle_257(c, None).endpoint_delivered],
            TrickleGateFamily::VariableCloseOneTick => (1..TRICKLE_DENOM)
                .map(|t_close| simulate_trickle_257(c, Some(t_close)).endpoint_delivered)
                .collect(),
        };
        signatures.insert(sig);
    }
    signatures.len()
}

/// Counts exact distinct delivery-timing (`first_delivery_tick`) equivalence classes under `FixedOpen257`.
pub fn trickle_timing_equivalence_classes() -> usize {
    let mut timings = std::collections::BTreeSet::new();
    for c in 0..TRICKLE_DENOM {
        timings.insert(simulate_trickle_257(c, None).first_delivery_tick);
    }
    timings.len()
}

/// Validates a host cache key function `key_fn(c)` for endpoint-only answers under `family`.
/// Any key that merges two credits separated under `family` is REJECTED with an explicit
/// `TrickleSeparatingWitness` (proving fixed-gate keys cannot be reused under `VariableCloseOneTick`).
pub fn validate_trickle_cache_key(
    family: TrickleGateFamily,
    key_fn: impl Fn(u16) -> u64,
) -> Result<(), TrickleSeparatingWitness> {
    let mut seen: std::collections::BTreeMap<u64, u16> = std::collections::BTreeMap::new();
    for c_b in 0..TRICKLE_DENOM {
        let k = key_fn(c_b);
        if let Some(&c_a) = seen.get(&k) {
            match family {
                TrickleGateFamily::FixedOpen257 => {
                    let ra = simulate_trickle_257(c_a, None);
                    let rb = simulate_trickle_257(c_b, None);
                    if ra.endpoint_delivered != rb.endpoint_delivered {
                        return Err(TrickleSeparatingWitness {
                            family,
                            merged_key: k,
                            credit_a: c_a,
                            credit_b: c_b,
                            close_tick: None,
                            endpoint_a: ra.endpoint_delivered,
                            endpoint_b: rb.endpoint_delivered,
                            timing_a: ra.first_delivery_tick,
                            timing_b: rb.first_delivery_tick,
                        });
                    }
                }
                TrickleGateFamily::VariableCloseOneTick => {
                    // Since c_a < c_b <= 256, credit c_b offers on tick `257 - c_b` in `1..=256`.
                    // Closing the gate on that exact tick blocks c_b (endpoint=0) while c_a still delivers (1)!
                    let t_close = TRICKLE_DENOM - c_b;
                    let ra = simulate_trickle_257(c_a, Some(t_close));
                    let rb = simulate_trickle_257(c_b, Some(t_close));
                    if ra.endpoint_delivered != rb.endpoint_delivered {
                        return Err(TrickleSeparatingWitness {
                            family,
                            merged_key: k,
                            credit_a: c_a,
                            credit_b: c_b,
                            close_tick: Some(t_close),
                            endpoint_a: ra.endpoint_delivered,
                            endpoint_b: rb.endpoint_delivered,
                            timing_a: ra.first_delivery_tick,
                            timing_b: rb.first_delivery_tick,
                        });
                    }
                }
            }
        } else {
            seen.insert(k, c_b);
        }
    }
    Ok(())
}
