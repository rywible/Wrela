//! Real compositional utterance/symbol sequence channel routed strictly through
//! deterministic integer physical acoustics, 3D line-of-sight, 3D pointing
//! raycasts, and a zero-drift mJ energy conservation ledger.
//!
//! Architectural boundary (§1.3, §4.2, §4.6):
//! - Replaces any single-`i32` vocal tag with a variable-length compositional
//!   sequence (`UtteranceSequence`, up to `MAX_UTTERANCE_TOKENS = 64` tokens)
//!   carrying acoustic timing, prosodic pitch/intensity, speaker pose, and an
//!   optional 3D pointing ray `(origin_mm, dir_q14)`.
//! - Zero telepathy: every acoustic token undergoes exact integer inverse-square
//!   attenuation and opaque-wall transmission loss. Tokens falling below the
//!   physical hearing floor are never delivered to the listener.
//! - Zero referent leakage: pointing rays raycast against physical objects AND
//!   opaque walls; a listener perceives a pointed referent ONLY when it has
//!   unoccluded line of sight to BOTH the speaker's pointing gesture AND the
//!   pointed surface hit point, and receives only raw physical material
//!   signatures (never ground-truth object labels).
//! - Strictly metered mJ energy conservation: speaking debits `available_mj`
//!   into `thermal_heat_mj` + `acoustic_radiated_mj` with `0 mJ` drift. An
//!   under-powered speaker fails closed with zero tokens emitted and zero
//!   negative energy.
//! - Pluggable resident interface (`DialogueResident`): designed so `real-mind`'s
//!   full 1M–16M parameter learned integer `AgentMindV2` plugs straight in once
//!   merged. Includes `HebbianSequenceResident` as a compact, tabula-rasa,
//!   zero-template adaptive reference resident for integration and falsification
//!   controls.

use std::collections::BTreeMap;
use std::fmt;

/// Maximum tokens/phonemes/morphemes permitted in a single compositional utterance.
pub const MAX_UTTERANCE_TOKENS: usize = 64;
/// Fixed-point direction unit scale (`1.0 == 16_384`).
pub const DIR_Q14_ONE: i32 = 16_384;
/// Reference acoustic distance in millimeters (`1.0 m`).
pub const ACOUSTIC_REF_DIST_MM: i64 = 1_000;
/// Minimum acoustic intensity (mJ) required to radiate a single token.
pub const MIN_TOKEN_INTENSITY_MJ: u32 = 1;
/// Default acoustic intensity (mJ) radiated per spoken token.
pub const DEFAULT_TOKEN_INTENSITY_MJ: u32 = 4;
/// Local thermal articulation heat (mJ) dissipated per spoken token.
pub const TOKEN_ARTICULATION_HEAT_MJ: u64 = 2;
/// Base articulatory initiation heat (mJ) paid once per non-empty utterance.
pub const UTTERANCE_INIT_HEAT_MJ: u64 = 2;
/// Physical hearing threshold in microjoules (µJ) at the listener's ear.
/// With `DEFAULT_TOKEN_INTENSITY_MJ = 4` (4,000 µJ at 1 m), inverse-square
/// attenuation (`4000 / d_m^2 >= 40`) yields an exact 10.0 m open-air horizon.
pub const HEARING_THRESHOLD_UJ: u64 = 40;
/// Maximum 3D pointing raycast distance in millimeters (`20.0 m`).
pub const MAX_POINTING_RANGE_MM: i64 = 20_000;
/// Maximum visual line-of-sight range in millimeters (`25.0 m`).
pub const MAX_VISUAL_RANGE_MM: i64 = 25_000;
/// Maximum single-turn physical displacement stride for a resident (`1.5 m`).
pub const MAX_RESIDENT_STRIDE_MM: i32 = 1_500;

/// Deterministic 3D position or displacement in integer millimeters (`1000 == 1 m`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Vec3Mm {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl Vec3Mm {
    #[inline]
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn to_array(self) -> [i32; 3] {
        [self.x, self.y, self.z]
    }

    #[inline]
    pub const fn from_array(v: [i32; 3]) -> Self {
        Self {
            x: v[0],
            y: v[1],
            z: v[2],
        }
    }

    #[inline]
    pub fn sub(self, other: Self) -> [i64; 3] {
        [
            (self.x as i64) - (other.x as i64),
            (self.y as i64) - (other.y as i64),
            (self.z as i64) - (other.z as i64),
        ]
    }

    #[inline]
    pub fn add_clamped(self, delta: Self) -> Self {
        Self {
            x: self.x.saturating_add(delta.x),
            y: self.y.saturating_add(delta.y),
            z: self.z.saturating_add(delta.z),
        }
    }

    #[inline]
    pub fn distance_sq_mm(self, other: Self) -> u128 {
        let d = self.sub(other);
        let dx = d[0].unsigned_abs() as u128;
        let dy = d[1].unsigned_abs() as u128;
        let dz = d[2].unsigned_abs() as u128;
        dx * dx + dy * dy + dz * dz
    }

    #[inline]
    pub fn distance_mm(self, other: Self) -> i64 {
        isqrt_u128(self.distance_sq_mm(other)) as i64
    }
}

/// Deterministic unit direction vector scaled by `DIR_Q14_ONE = 16_384`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Dir3Q14 {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl Default for Dir3Q14 {
    fn default() -> Self {
        Self {
            x: DIR_Q14_ONE,
            y: 0,
            z: 0,
        }
    }
}

impl Dir3Q14 {
    /// Normalize an arbitrary non-zero integer vector into Q14 fixed-point.
    pub fn from_delta(dx: i64, dy: i64, dz: i64) -> Option<Self> {
        let len_sq = (dx.unsigned_abs() as u128).pow(2)
            + (dy.unsigned_abs() as u128).pow(2)
            + (dz.unsigned_abs() as u128).pow(2);
        if len_sq == 0 {
            return None;
        }
        let len = isqrt_u128(len_sq) as i128;
        if len == 0 {
            return None;
        }
        let scale = DIR_Q14_ONE as i128;
        let nx = ((dx as i128) * scale) / len;
        let ny = ((dy as i128) * scale) / len;
        let nz = ((dz as i128) * scale) / len;
        Some(Self {
            x: nx.clamp(-DIR_Q14_ONE as i128, DIR_Q14_ONE as i128) as i32,
            y: ny.clamp(-DIR_Q14_ONE as i128, DIR_Q14_ONE as i128) as i32,
            z: nz.clamp(-DIR_Q14_ONE as i128, DIR_Q14_ONE as i128) as i32,
        })
    }

    #[inline]
    pub fn from_points(origin: Vec3Mm, target: Vec3Mm) -> Option<Self> {
        let d = target.sub(origin);
        Self::from_delta(d[0], d[1], d[2])
    }

    #[inline]
    pub const fn to_array(self) -> [i32; 3] {
        [self.x, self.y, self.z]
    }
}

/// Deterministic integer floor square root for `u128`.
#[inline]
pub fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros() + 1) / 2);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Deterministic FNV-1a-32 token hash (maps acoustic/morpheme symbols to stable IDs
/// without any hardcoded vocabulary dictionary).
#[inline]
pub fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Axis-aligned 3D bounding box in integer millimeters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aabb3Mm {
    pub min: Vec3Mm,
    pub max: Vec3Mm,
}

impl Aabb3Mm {
    pub const fn new(min: Vec3Mm, max: Vec3Mm) -> Self {
        Self { min, max }
    }

    #[inline]
    pub const fn center(&self) -> Vec3Mm {
        Vec3Mm {
            x: self.min.x + (self.max.x - self.min.x) / 2,
            y: self.min.y + (self.max.y - self.min.y) / 2,
            z: self.min.z + (self.max.z - self.min.z) / 2,
        }
    }

    #[inline]
    pub const fn contains_point(&self, p: Vec3Mm) -> bool {
        p.x >= self.min.x
            && p.x <= self.max.x
            && p.y >= self.min.y
            && p.y <= self.max.y
            && p.z >= self.min.z
            && p.z <= self.max.z
    }
}

/// Exact integer slab ray-AABB intersection.
/// Returns `Some(t_mm)` for the nearest non-negative intersection within
/// `[0, max_dist_mm]` along `origin + (t_mm * dir) / DIR_Q14_ONE`.
pub fn ray_intersect_aabb(
    origin: Vec3Mm,
    dir: Dir3Q14,
    max_dist_mm: i64,
    aabb: &Aabb3Mm,
) -> Option<i64> {
    if max_dist_mm < 0 {
        return None;
    }
    // Maintain rational interval [t_min_num / t_min_den, t_max_num / t_max_den]
    // using positive denominators via cross-multiplication in i128.
    let mut t_min_num: i128 = 0;
    let mut t_min_den: i128 = 1;
    let mut t_max_num: i128 = max_dist_mm as i128;
    let mut t_max_den: i128 = 1;

    let origins = [origin.x as i128, origin.y as i128, origin.z as i128];
    let dirs = [dir.x as i128, dir.y as i128, dir.z as i128];
    let mins = [aabb.min.x as i128, aabb.min.y as i128, aabb.min.z as i128];
    let maxs = [aabb.max.x as i128, aabb.max.y as i128, aabb.max.z as i128];
    let scale = DIR_Q14_ONE as i128;

    for axis in 0..3 {
        let o = origins[axis];
        let d = dirs[axis];
        let lo = mins[axis];
        let hi = maxs[axis];
        if d == 0 {
            if o < lo || o > hi {
                return None;
            }
            continue;
        }
        let (n0, n1, den) = if d > 0 {
            ((lo - o) * scale, (hi - o) * scale, d)
        } else {
            ((o - hi) * scale, (o - lo) * scale, -d)
        };
        // t_min = max(t_min, n0 / den)
        if n0 * t_min_den > t_min_num * den {
            t_min_num = n0;
            t_min_den = den;
        }
        // t_max = min(t_max, n1 / den)
        if n1 * t_max_den < t_max_num * den {
            t_max_num = n1;
            t_max_den = den;
        }
        if t_min_num * t_max_den > t_max_num * t_min_den {
            return None;
        }
    }

    if t_max_num < 0 {
        return None;
    }
    let hit_mm = if t_min_num <= 0 {
        0
    } else {
        (t_min_num / t_min_den) as i64
    };
    if hit_mm <= max_dist_mm {
        Some(hit_mm)
    } else {
        None
    }
}

/// Exact integer segment-AABB intersection test for open-interior or closed
/// occlusion checks along the segment `a -> b`.
pub fn segment_intersects_aabb(a: Vec3Mm, b: Vec3Mm, aabb: &Aabb3Mm) -> bool {
    let delta = b.sub(a);
    let mut t_min_num: i128 = 0;
    let mut t_min_den: i128 = 1;
    let mut t_max_num: i128 = 1;
    let mut t_max_den: i128 = 1;

    let origins = [a.x as i128, a.y as i128, a.z as i128];
    let deltas = [delta[0] as i128, delta[1] as i128, delta[2] as i128];
    let mins = [aabb.min.x as i128, aabb.min.y as i128, aabb.min.z as i128];
    let maxs = [aabb.max.x as i128, aabb.max.y as i128, aabb.max.z as i128];

    for axis in 0..3 {
        let o = origins[axis];
        let d = deltas[axis];
        let lo = mins[axis];
        let hi = maxs[axis];
        if d == 0 {
            if o < lo || o > hi {
                return false;
            }
            continue;
        }
        let (n0, n1, den) = if d > 0 {
            (lo - o, hi - o, d)
        } else {
            (o - hi, o - lo, -d)
        };
        if n0 * t_min_den > t_min_num * den {
            t_min_num = n0;
            t_min_den = den;
        }
        if n1 * t_max_den < t_max_num * den {
            t_max_num = n1;
            t_max_den = den;
        }
        if t_min_num * t_max_den > t_max_num * t_min_den {
            return false;
        }
    }
    true
}

/// Speaker 3D position and gaze orientation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeakerPose {
    pub position_mm: Vec3Mm,
    pub look_dir: Dir3Q14,
}

/// 3D physical pointing ray emitted by a speaker or resident.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointingRay {
    pub origin_mm: Vec3Mm,
    pub dir: Dir3Q14,
}

impl PointingRay {
    pub fn point_at_distance(&self, dist_mm: i64) -> Vec3Mm {
        let scale = DIR_Q14_ONE as i64;
        Vec3Mm {
            x: self.origin_mm.x.saturating_add(((dist_mm * self.dir.x as i64) / scale) as i32),
            y: self.origin_mm.y.saturating_add(((dist_mm * self.dir.y as i64) / scale) as i32),
            z: self.origin_mm.z.saturating_add(((dist_mm * self.dir.z as i64) / scale) as i32),
        }
    }
}

/// A single compositional token/phoneme/morpheme element in an utterance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhonemeToken {
    pub token_id: u32,
    pub symbol: String,
    pub duration_ms: u16,
    pub pitch_q8: i16,
    pub intensity_mj: u32,
}

impl PhonemeToken {
    pub fn from_symbol(symbol: impl Into<String>, intensity_mj: u32, pitch_q8: i16) -> Self {
        let sym = symbol.into();
        let norm = sym.trim().to_ascii_lowercase();
        let token_id = fnv1a_32(norm.as_bytes());
        let duration_ms = ((norm.len().clamp(1, 16) as u16) * 45).saturating_add(90);
        Self {
            token_id,
            symbol: norm,
            duration_ms,
            pitch_q8,
            intensity_mj: intensity_mj.max(MIN_TOKEN_INTENSITY_MJ),
        }
    }
}

/// Variable-length compositional utterance sequence replacing single-`i32` vocal tags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UtteranceSequence {
    pub tokens: Vec<PhonemeToken>,
    pub onset_tick: u64,
    pub base_pitch_hz: u16,
    pub prosody_energy_mj: u64,
    pub speaker_pose: SpeakerPose,
    pub pointing_ray: Option<PointingRay>,
}

impl UtteranceSequence {
    /// Build a validated compositional utterance from raw text (tokenized on
    /// whitespace/punctuation, capped at `MAX_UTTERANCE_TOKENS = 64`).
    pub fn from_text(
        text: &str,
        speaker_pose: SpeakerPose,
        pointing_ray: Option<PointingRay>,
        onset_tick: u64,
        intensity_per_token_mj: u32,
    ) -> Result<Self, EmissionError> {
        let raw_tokens: Vec<String> = text
            .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase())
            .collect();
        if raw_tokens.len() > MAX_UTTERANCE_TOKENS {
            return Err(EmissionError::SequenceTooLong {
                len: raw_tokens.len(),
                max: MAX_UTTERANCE_TOKENS,
            });
        }
        let intensity = intensity_per_token_mj.max(MIN_TOKEN_INTENSITY_MJ);
        let tokens: Vec<PhonemeToken> = raw_tokens
            .into_iter()
            .enumerate()
            .map(|(i, sym)| {
                // Mild deterministic prosodic contour across phrase position.
                let pitch_q8 = ((i as i16 % 5) - 2) * 32;
                PhonemeToken::from_symbol(sym, intensity, pitch_q8)
            })
            .collect();
        Self::from_tokens(tokens, speaker_pose, pointing_ray, onset_tick, 220)
    }

    pub fn from_tokens(
        tokens: Vec<PhonemeToken>,
        speaker_pose: SpeakerPose,
        pointing_ray: Option<PointingRay>,
        onset_tick: u64,
        base_pitch_hz: u16,
    ) -> Result<Self, EmissionError> {
        if tokens.len() > MAX_UTTERANCE_TOKENS {
            return Err(EmissionError::SequenceTooLong {
                len: tokens.len(),
                max: MAX_UTTERANCE_TOKENS,
            });
        }
        let prosody_energy_mj = Self::compute_energy_cost(&tokens).total_mj();
        Ok(Self {
            tokens,
            onset_tick,
            base_pitch_hz,
            prosody_energy_mj,
            speaker_pose,
            pointing_ray,
        })
    }

    /// Exact physical energy breakdown for emitting `tokens`.
    pub fn compute_energy_cost(tokens: &[PhonemeToken]) -> UtteranceEnergyCost {
        if tokens.is_empty() {
            return UtteranceEnergyCost {
                thermal_heat_mj: 0,
                acoustic_radiated_mj: 0,
            };
        }
        let mut heat = UTTERANCE_INIT_HEAT_MJ;
        let mut acoustic = 0u64;
        for tok in tokens {
            heat = heat.saturating_add(TOKEN_ARTICULATION_HEAT_MJ);
            acoustic = acoustic.saturating_add(tok.intensity_mj.max(MIN_TOKEN_INTENSITY_MJ) as u64);
        }
        UtteranceEnergyCost {
            thermal_heat_mj: heat,
            acoustic_radiated_mj: acoustic,
        }
    }

    pub fn transcript(&self) -> String {
        self.tokens
            .iter()
            .map(|t| t.symbol.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Breakdown of exact mJ energy expended to speak an utterance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UtteranceEnergyCost {
    pub thermal_heat_mj: u64,
    pub acoustic_radiated_mj: u64,
}

impl UtteranceEnergyCost {
    #[inline]
    pub const fn total_mj(self) -> u64 {
        self.thermal_heat_mj + self.acoustic_radiated_mj
    }
}

/// Strictly conserved integer mJ energy ledger (`0 mJ` drift invariant).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnergyLedger {
    pub initial_total_mj: u64,
    pub available_mj: u64,
    pub thermal_heat_mj: u64,
    pub acoustic_radiated_mj: u64,
}

impl EnergyLedger {
    pub const fn new(initial_mj: u64) -> Self {
        Self {
            initial_total_mj: initial_mj,
            available_mj: initial_mj,
            thermal_heat_mj: 0,
            acoustic_radiated_mj: 0,
        }
    }

    #[inline]
    pub const fn total_spent_mj(&self) -> u64 {
        self.thermal_heat_mj + self.acoustic_radiated_mj
    }

    /// Signed conservation error in mJ. Must ALWAYS equal `0`.
    #[inline]
    pub const fn drift_mj(&self) -> i64 {
        (self.available_mj + self.thermal_heat_mj + self.acoustic_radiated_mj) as i64
            - self.initial_total_mj as i64
    }

    /// Debit `cost` strictly fail-closed: if `available_mj < cost.total_mj()`,
    /// performs ZERO state mutation and returns `InsufficientEnergy`.
    pub fn debit_utterance(&mut self, cost: UtteranceEnergyCost) -> Result<(), EmissionError> {
        let required = cost.total_mj();
        if self.available_mj < required {
            return Err(EmissionError::InsufficientEnergy {
                required_mj: required,
                available_mj: self.available_mj,
            });
        }
        self.available_mj -= required;
        self.thermal_heat_mj += cost.thermal_heat_mj;
        self.acoustic_radiated_mj += cost.acoustic_radiated_mj;
        debug_assert_eq!(self.drift_mj(), 0);
        Ok(())
    }

    /// Debit local mechanical/locomotion thermal work strictly fail-closed.
    pub fn debit_mechanical_heat(&mut self, heat_mj: u64) -> Result<(), EmissionError> {
        if self.available_mj < heat_mj {
            return Err(EmissionError::InsufficientEnergy {
                required_mj: heat_mj,
                available_mj: self.available_mj,
            });
        }
        self.available_mj -= heat_mj;
        self.thermal_heat_mj += heat_mj;
        debug_assert_eq!(self.drift_mj(), 0);
        Ok(())
    }
}

/// Emission failure reasons (all fail closed with zero emitted tokens).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmissionError {
    InsufficientEnergy { required_mj: u64, available_mj: u64 },
    SequenceTooLong { len: usize, max: usize },
    EmptyUtterance,
}

impl fmt::Display for EmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InsufficientEnergy {
                required_mj,
                available_mj,
            } => write!(
                f,
                "insufficient speaker energy: required {required_mj} mJ, available {available_mj} mJ"
            ),
            Self::SequenceTooLong { len, max } => {
                write!(f, "utterance length {len} exceeds maximum {max} tokens")
            }
            Self::EmptyUtterance => write!(f, "utterance contains zero tokens"),
        }
    }
}

impl std::error::Error for EmissionError {}

/// Physical object in the 3D world.
/// Note: `label` is ground-truth metadata for human/evaluator verification ONLY;
/// residents NEVER receive `label` directly—only `material_signature` when in LOS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorldObject {
    pub id: u32,
    pub label: String,
    pub bounds: Aabb3Mm,
    /// Observable 8-lane physical sensory signature (reflectance/albedo/thermal/roughness).
    pub material_signature: [i16; 8],
    pub opaque: bool,
}

/// Opaque physical wall / barrier that blocks visual LOS and attenuates/blocks acoustics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpaqueWall {
    pub id: u32,
    pub name: String,
    pub bounds: Aabb3Mm,
    /// Acoustic attenuation in permille (`1000` = total stone-wall acoustic block).
    pub acoustic_attenuation_permille: u32,
}

impl OpaqueWall {
    pub fn stone_wall(id: u32, name: impl Into<String>, bounds: Aabb3Mm) -> Self {
        Self {
            id,
            name: name.into(),
            bounds,
            acoustic_attenuation_permille: 1_000,
        }
    }
}

/// Result of a physical 3D pointing raycast against objects and walls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PointingRaycastHit {
    Object {
        object_id: u32,
        hit_point_mm: Vec3Mm,
        distance_mm: i64,
    },
    Wall {
        wall_id: u32,
        hit_point_mm: Vec3Mm,
        distance_mm: i64,
    },
    None,
}

/// Result of verifying a specific listener's dual line-of-sight to a speaker's
/// pointing gesture and the pointed-to physical referent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListenerPointingLos {
    pub listener_id: u32,
    pub raycast_hit: PointingRaycastHit,
    pub sees_speaker_gesture: bool,
    pub sees_referent: bool,
    pub dual_los_clear: bool,
}

/// Strictly physical pointing observation delivered to a resident ONLY when
/// `dual_los_clear == true`. Contains raw physical sensory signature + relative
/// 3D displacement, never privileged object labels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PerceivedPointing {
    pub target_signature: [i16; 8],
    pub target_relative_mm: Vec3Mm,
    pub speaker_to_target_mm: i64,
}

/// Non-privileged observable representation of a visible world object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PerceivedObject {
    pub signature: [i16; 8],
    pub relative_mm: Vec3Mm,
}

/// A single token that physically survived acoustic propagation to a listener.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReceivedAcousticToken {
    pub token: PhonemeToken,
    pub received_energy_uj: u64,
    pub snr_q12: u16,
}

/// Result of propagating an `UtteranceSequence` through physical acoustics to one listener.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcousticArrival {
    pub distance_mm: i64,
    pub inv_square_gain_q16: u32,
    pub wall_transmission_permille: u32,
    pub occluded_by_wall: bool,
    pub out_of_range: bool,
    pub received_tokens: Vec<ReceivedAcousticToken>,
}

impl AcousticArrival {
    pub fn silent(distance_mm: i64, occluded_by_wall: bool, out_of_range: bool) -> Self {
        Self {
            distance_mm,
            inv_square_gain_q16: 0,
            wall_transmission_permille: if occluded_by_wall { 0 } else { 1_000 },
            occluded_by_wall,
            out_of_range,
            received_tokens: Vec::new(),
        }
    }

    pub fn received_transcript(&self) -> String {
        self.received_tokens
            .iter()
            .map(|t| t.token.symbol.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Physical sensory turn delivered to a resident (`DialogueResident::observe_and_respond`).
/// Enforces the anti-telepathy boundary: ONLY physically propagated acoustics,
/// dual-LOS verified pointing signatures, unoccluded visible object signatures,
/// and own body proprioception appear here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhysicalSensoryTurn {
    pub tick: u64,
    pub self_pose: SpeakerPose,
    pub self_available_mj: u64,
    pub acoustic_arrival: AcousticArrival,
    pub perceived_pointing: Option<PerceivedPointing>,
    pub visible_objects: Vec<PerceivedObject>,
}

/// Observable physical actions requested by a resident in response to a sensory turn.
/// Note: requested utterances still pass through the world's `EnergyLedger` and
/// acoustic propagation before anyone else can hear them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResidentResponse {
    pub utterance_tokens: Vec<PhonemeToken>,
    pub point_dir: Option<Dir3Q14>,
    pub move_delta_mm: Vec3Mm,
    pub look_dir: Option<Dir3Q14>,
}

/// Observable summary of an offline sleep consolidation pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SleepConsolidationReport {
    pub resident_id: u32,
    pub sleep_ticks: u32,
    pub episodes_replayed: usize,
    pub associations_consolidated: usize,
    pub prototype_clusters: usize,
}

/// Strictly non-privileged aggregate telemetry for public inspection
/// (never exposes private mind weights or internal beliefs to other actors).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResidentObservableTelemetry {
    pub sleep_cycles: u64,
    pub episodes_consolidated: usize,
    pub learned_associations_count: usize,
}

/// Minimal, pluggable resident trait.
///
/// The full 1M–16M parameter learned integer `AgentMindV2` (developed in
/// `real-mind`) plugs directly into `DialogueWorld` and `DialogueSessionServer`
/// by implementing this trait.
pub trait DialogueResident: Send {
    fn resident_id(&self) -> u32;
    fn observe_and_respond(&mut self, sensory_turn: &PhysicalSensoryTurn) -> ResidentResponse;
    fn sleep_consolidate(&mut self, ticks: u32) -> SleepConsolidationReport {
        SleepConsolidationReport {
            resident_id: self.resident_id(),
            sleep_ticks: ticks,
            episodes_replayed: 0,
            associations_consolidated: 0,
            prototype_clusters: 0,
        }
    }
    fn observable_telemetry(&self) -> ResidentObservableTelemetry {
        ResidentObservableTelemetry::default()
    }
}

/// Compact, strictly tabula-rasa, zero-template adaptive sequence resident.
///
/// NOTE: This is an honest adaptive reference harness for integration and
/// falsification testing (zero hardcoded English words, zero reply templates,
/// zero ground-truth label access). Once merged, the full 1M–16M parameter
/// learned integer `AgentMindV2` from `real-mind` plugs into the exact same
/// `DialogueResident` trait.
#[derive(Clone, Debug)]
pub struct HebbianSequenceResident {
    id: u32,
    /// Learned mapping from quantized physical material signature -> token `(assoc_weight, onset_weight)`.
    perceptual_lexicon: Vec<([i16; 8], BTreeMap<u32, (i32, i32)>)>,
    /// Observed acoustic symbol surface forms indexed by token_id (learned strictly from heard waves).
    heard_symbols: BTreeMap<u32, String>,
    /// Learned compositional bigram transitions: `prev_token_id -> (next_token_id -> weight)`.
    bigrams: BTreeMap<u32, BTreeMap<u32, i32>>,
    /// Episodic ring buffer of unoccluded sensory-acoustic co-occurrences for sleep replay.
    episodic_buffer: Vec<(Option<[i16; 8]>, Vec<u32>)>,
    sleep_cycles: u64,
    episodes_consolidated: usize,
}

impl HebbianSequenceResident {
    pub fn new(id: u32) -> Self {
        Self {
            id,
            perceptual_lexicon: Vec::new(),
            heard_symbols: BTreeMap::new(),
            bigrams: BTreeMap::new(),
            episodic_buffer: Vec::new(),
            sleep_cycles: 0,
            episodes_consolidated: 0,
        }
    }

    fn signature_l1_distance(a: &[i16; 8], b: &[i16; 8]) -> i32 {
        let mut sum = 0i32;
        for i in 0..8 {
            sum += (a[i] as i32 - b[i] as i32).abs();
        }
        sum
    }

    fn find_or_insert_prototype(&mut self, sig: [i16; 8]) -> usize {
        if let Some((idx, _)) = self
            .perceptual_lexicon
            .iter()
            .enumerate()
            .min_by_key(|(_, (s, _))| Self::signature_l1_distance(s, &sig))
            .filter(|(_, (s, _))| Self::signature_l1_distance(s, &sig) <= 64)
        {
            idx
        } else {
            self.perceptual_lexicon.push((sig, BTreeMap::new()));
            self.perceptual_lexicon.len() - 1
        }
    }

    fn reinforce_episode(&mut self, sig: Option<[i16; 8]>, token_ids: &[u32], delta: i32) {
        if let Some(s) = sig {
            let idx = self.find_or_insert_prototype(s);
            let weights = &mut self.perceptual_lexicon[idx].1;
            for (pos, &tid) in token_ids.iter().enumerate() {
                let entry = weights.entry(tid).or_insert((0, 0));
                entry.0 += delta;
                if pos == 0 {
                    entry.1 += delta;
                }
            }
        }
        for pair in token_ids.windows(2) {
            *self
                .bigrams
                .entry(pair[0])
                .or_default()
                .entry(pair[1])
                .or_insert(0) += delta;
        }
    }

    fn recall_for_signature(&self, sig: &[i16; 8], max_tokens: usize) -> Vec<PhonemeToken> {
        let Some((_, weights)) = self
            .perceptual_lexicon
            .iter()
            .min_by_key(|(s, _)| Self::signature_l1_distance(s, sig))
            .filter(|(s, _)| Self::signature_l1_distance(s, sig) <= 128)
        else {
            return Vec::new();
        };
        if weights.is_empty() || max_tokens == 0 {
            return Vec::new();
        }
        // Pick strongest grounded onset token (highest association weight, then highest onset weight, then lowest token_id).
        let Some((&seed_id, _)) = weights.iter().max_by(|(ka, (wa, oa)), (kb, (wb, ob))| {
            wa.cmp(wb).then_with(|| oa.cmp(ob)).then_with(|| kb.cmp(ka))
        }) else {
            return Vec::new();
        };

        let mut seq_ids = vec![seed_id];
        let mut current = seed_id;
        while seq_ids.len() < max_tokens {
            let next_opt = self.bigrams.get(&current).and_then(|nexts| {
                nexts
                    .iter()
                    .filter(|(nid, _)| !seq_ids.contains(nid) && weights.contains_key(nid))
                    .max_by(|(ka, va), (kb, vb)| va.cmp(vb).then_with(|| kb.cmp(ka)))
                    .map(|(&nid, _)| nid)
            });
            match next_opt {
                Some(nid) => {
                    seq_ids.push(nid);
                    current = nid;
                }
                None => break,
            }
        }

        seq_ids
            .into_iter()
            .filter_map(|tid| {
                self.heard_symbols.get(&tid).map(|sym| {
                    PhonemeToken::from_symbol(sym.clone(), DEFAULT_TOKEN_INTENSITY_MJ, 0)
                })
            })
            .collect()
    }

    fn max_affordable_tokens(available_mj: u64) -> usize {
        if available_mj <= UTTERANCE_INIT_HEAT_MJ {
            return 0;
        }
        let per_tok = TOKEN_ARTICULATION_HEAT_MJ + DEFAULT_TOKEN_INTENSITY_MJ as u64;
        ((available_mj - UTTERANCE_INIT_HEAT_MJ) / per_tok).min(MAX_UTTERANCE_TOKENS as u64)
            as usize
    }
}

impl DialogueResident for HebbianSequenceResident {
    fn resident_id(&self) -> u32 {
        self.id
    }

    fn observe_and_respond(&mut self, sensory_turn: &PhysicalSensoryTurn) -> ResidentResponse {
        let heard = &sensory_turn.acoustic_arrival.received_tokens;
        let pointing = sensory_turn.perceived_pointing.as_ref();

        // If nothing physically arrived via acoustics or pointing, remain silent.
        if heard.is_empty() && pointing.is_none() {
            return ResidentResponse::default();
        }

        // Learn strictly from physically received acoustic symbols.
        let mut heard_ids = Vec::with_capacity(heard.len());
        for recv in heard {
            self.heard_symbols
                .entry(recv.token.token_id)
                .or_insert_with(|| recv.token.symbol.clone());
            heard_ids.push(recv.token.token_id);
        }

        let target_sig = pointing.map(|p| p.target_signature);
        if !heard_ids.is_empty() {
            self.reinforce_episode(target_sig, &heard_ids, 2);
            self.episodic_buffer.push((target_sig, heard_ids.clone()));
            if self.episodic_buffer.len() > 256 {
                self.episodic_buffer.remove(0);
            }
        }

        let budget_tokens = Self::max_affordable_tokens(sensory_turn.self_available_mj).min(8);
        let mut out_tokens = Vec::new();
        let mut point_dir = None;
        let mut look_dir = None;

        if let Some(p) = pointing {
            let dir = Dir3Q14::from_delta(
                p.target_relative_mm.x as i64,
                p.target_relative_mm.y as i64,
                p.target_relative_mm.z as i64,
            );
            point_dir = dir;
            look_dir = dir;
            if budget_tokens > 0 {
                out_tokens = self.recall_for_signature(&p.target_signature, budget_tokens);
            }
        } else if !heard_ids.is_empty() && budget_tokens > 0 {
            // Heard speech without pointing: follow learned bigram continuation from last heard token
            // (strictly from heard vocabulary; never fabricates unlearned words).
            let seed = *heard_ids.last().unwrap();
            let mut seq = vec![seed];
            let mut cur = seed;
            while seq.len() < budget_tokens.min(4) {
                if let Some((&next_id, _)) = self.bigrams.get(&cur).and_then(|m| {
                    m.iter()
                        .filter(|(k, _)| !seq.contains(k))
                        .max_by(|(ka, va), (kb, vb)| va.cmp(vb).then_with(|| kb.cmp(ka)))
                }) {
                    seq.push(next_id);
                    cur = next_id;
                } else {
                    break;
                }
            }
            out_tokens = seq
                .into_iter()
                .filter_map(|tid| {
                    self.heard_symbols.get(&tid).map(|sym| {
                        PhonemeToken::from_symbol(sym.clone(), DEFAULT_TOKEN_INTENSITY_MJ, 0)
                    })
                })
                .collect();
        }

        ResidentResponse {
            utterance_tokens: out_tokens,
            point_dir,
            move_delta_mm: Vec3Mm::default(),
            look_dir,
        }
    }

    fn sleep_consolidate(&mut self, ticks: u32) -> SleepConsolidationReport {
        let ticks = ticks.max(1);
        let episodes = self.episodic_buffer.clone();
        let mut replayed = 0usize;
        for _ in 0..ticks {
            for (sig, toks) in &episodes {
                self.reinforce_episode(*sig, toks, 1);
                replayed += 1;
            }
        }
        self.sleep_cycles += 1;
        self.episodes_consolidated += replayed;
        let associations: usize = self
            .perceptual_lexicon
            .iter()
            .map(|(_, m)| m.len())
            .sum();
        SleepConsolidationReport {
            resident_id: self.id,
            sleep_ticks: ticks,
            episodes_replayed: replayed,
            associations_consolidated: associations,
            prototype_clusters: self.perceptual_lexicon.len(),
        }
    }

    fn observable_telemetry(&self) -> ResidentObservableTelemetry {
        let associations: usize = self
            .perceptual_lexicon
            .iter()
            .map(|(_, m)| m.len())
            .sum();
        ResidentObservableTelemetry {
            sleep_cycles: self.sleep_cycles,
            episodes_consolidated: self.episodes_consolidated,
            learned_associations_count: associations,
        }
    }
}

/// Physical slot for an embodied resident in `DialogueWorld`.
pub struct ResidentActor<R: DialogueResident> {
    pub name: String,
    pub pose: SpeakerPose,
    pub energy: EnergyLedger,
    pub resident: R,
    pub last_emitted_utterance: Option<UtteranceSequence>,
    pub last_pointing_dir: Option<Dir3Q14>,
    pub last_heard_token_count: usize,
    pub last_saw_pointing: bool,
}

/// Outcome for one resident on a physical dialogue turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentTurnOutcome {
    pub resident_id: u32,
    pub resident_name: String,
    pub acoustic_arrival: AcousticArrival,
    pub pointing_los: Option<ListenerPointingLos>,
    pub response_utterance: Option<UtteranceSequence>,
    pub response_energy_cost: UtteranceEnergyCost,
    pub response_energy_rejected: bool,
    pub response_pointing_hit: Option<PointingRaycastHit>,
    pub resident_energy_after: EnergyLedger,
}

/// Complete physical outcome of a human (or speaker) talk/point turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DialogueTurnResult {
    pub tick: u64,
    pub speaker_utterance: UtteranceSequence,
    pub speaker_energy_cost: UtteranceEnergyCost,
    pub speaker_energy_after: EnergyLedger,
    pub pointing_hit: PointingRaycastHit,
    pub resident_outcomes: Vec<ResidentTurnOutcome>,
}

/// Physical world hosting a human participant, 3D objects, opaque walls, and
/// one or more `DialogueResident`s communicating exclusively via physical
/// acoustics, 3D line-of-sight, and 3D pointing rays.
pub struct DialogueWorld<R: DialogueResident> {
    pub tick: u64,
    pub human_pose: SpeakerPose,
    pub human_energy: EnergyLedger,
    pub human_last_point: Option<PointingRay>,
    pub objects: Vec<WorldObject>,
    pub walls: Vec<OpaqueWall>,
    pub residents: Vec<ResidentActor<R>>,
}

impl<R: DialogueResident> DialogueWorld<R> {
    pub fn new(human_pose: SpeakerPose, human_initial_mj: u64) -> Self {
        Self {
            tick: 0,
            human_pose,
            human_energy: EnergyLedger::new(human_initial_mj),
            human_last_point: None,
            objects: Vec::new(),
            walls: Vec::new(),
            residents: Vec::new(),
        }
    }

    pub fn add_object(&mut self, obj: WorldObject) {
        self.objects.push(obj);
    }

    pub fn add_wall(&mut self, wall: OpaqueWall) {
        self.walls.push(wall);
    }

    pub fn add_resident(
        &mut self,
        name: impl Into<String>,
        pose: SpeakerPose,
        initial_mj: u64,
        resident: R,
    ) {
        self.residents.push(ResidentActor {
            name: name.into(),
            pose,
            energy: EnergyLedger::new(initial_mj),
            resident,
            last_emitted_utterance: None,
            last_pointing_dir: None,
            last_heard_token_count: 0,
            last_saw_pointing: false,
        });
    }

    /// Move human in 3D space (rejects positions inside an opaque wall).
    pub fn move_human(&mut self, new_pos: Vec3Mm) -> Result<SpeakerPose, String> {
        for wall in &self.walls {
            if wall.bounds.contains_point(new_pos) {
                return Err(format!("position collides with opaque wall '{}'", wall.name));
            }
        }
        self.tick += 1;
        self.human_pose.position_mm = new_pos;
        Ok(self.human_pose)
    }

    /// Update human gaze direction.
    pub fn look_human(&mut self, dir: Dir3Q14) -> SpeakerPose {
        self.tick += 1;
        self.human_pose.look_dir = dir;
        self.human_pose
    }

    /// Raycast a 3D pointing ray against ALL objects and opaque walls.
    /// Nearest hit wins—rays never penetrate opaque walls!
    pub fn raycast_pointing(&self, ray: PointingRay) -> PointingRaycastHit {
        let mut best_dist = MAX_POINTING_RANGE_MM + 1;
        let mut best = PointingRaycastHit::None;

        for wall in &self.walls {
            if let Some(d) = ray_intersect_aabb(ray.origin_mm, ray.dir, MAX_POINTING_RANGE_MM, &wall.bounds) {
                if d < best_dist {
                    best_dist = d;
                    best = PointingRaycastHit::Wall {
                        wall_id: wall.id,
                        hit_point_mm: ray.point_at_distance(d),
                        distance_mm: d,
                    };
                }
            }
        }

        for obj in &self.objects {
            if let Some(d) = ray_intersect_aabb(ray.origin_mm, ray.dir, MAX_POINTING_RANGE_MM, &obj.bounds) {
                if d < best_dist {
                    best_dist = d;
                    best = PointingRaycastHit::Object {
                        object_id: obj.id,
                        hit_point_mm: ray.point_at_distance(d),
                        distance_mm: d,
                    };
                }
            }
        }

        best
    }

    /// Check whether a visual line of sight between `a` and `b` is completely
    /// unoccluded by any `OpaqueWall` and within `MAX_VISUAL_RANGE_MM`.
    pub fn has_visual_los(&self, a: Vec3Mm, b: Vec3Mm) -> bool {
        if a.distance_mm(b) > MAX_VISUAL_RANGE_MM {
            return false;
        }
        for wall in &self.walls {
            if segment_intersects_aabb(a, b, &wall.bounds) {
                return false;
            }
        }
        true
    }

    /// Compute exact physical acoustic propagation from `speaker_pos` to `listener_pos`.
    pub fn propagate_acoustics(
        &self,
        utterance: &UtteranceSequence,
        listener_pos: Vec3Mm,
    ) -> AcousticArrival {
        let distance_mm = utterance.speaker_pose.position_mm.distance_mm(listener_pos);
        let d_eff = distance_mm.max(ACOUSTIC_REF_DIST_MM) as u128;
        let inv_square_gain_q16 =
            ((ACOUSTIC_REF_DIST_MM as u128) * (ACOUSTIC_REF_DIST_MM as u128) * 65_536u128
                / (d_eff * d_eff))
                .min(65_536) as u32;

        // Accumulate opaque wall transmission loss along the physical propagation path.
        let mut transmission_permille: u64 = 1_000;
        let mut occluded_by_wall = false;
        for wall in &self.walls {
            if segment_intersects_aabb(
                utterance.speaker_pose.position_mm,
                listener_pos,
                &wall.bounds,
            ) {
                occluded_by_wall = true;
                let pass = 1_000u64.saturating_sub(wall.acoustic_attenuation_permille as u64);
                transmission_permille = (transmission_permille * pass) / 1_000;
            }
        }

        let mut received_tokens = Vec::new();
        for tok in &utterance.tokens {
            let emitted_uj = (tok.intensity_mj as u64) * 1_000;
            let after_dist = (emitted_uj as u128 * inv_square_gain_q16 as u128) / 65_536u128;
            let received_uj = ((after_dist * transmission_permille as u128) / 1_000u128) as u64;
            if received_uj >= HEARING_THRESHOLD_UJ {
                let snr_q12 = ((received_uj * 4_096) / HEARING_THRESHOLD_UJ).min(65_535) as u16;
                received_tokens.push(ReceivedAcousticToken {
                    token: tok.clone(),
                    received_energy_uj: received_uj,
                    snr_q12,
                });
            }
        }

        let out_of_range = !utterance.tokens.is_empty()
            && received_tokens.is_empty()
            && !occluded_by_wall;

        AcousticArrival {
            distance_mm,
            inv_square_gain_q16,
            wall_transmission_permille: transmission_permille as u32,
            occluded_by_wall,
            out_of_range,
            received_tokens,
        }
    }

    /// Resolve a pointing ray and verify per-resident dual-LOS.
    pub fn evaluate_pointing(
        &self,
        ray: PointingRay,
        speaker_pos: Vec3Mm,
    ) -> (PointingRaycastHit, Vec<ListenerPointingLos>) {
        let hit = self.raycast_pointing(ray);
        let mut statuses = Vec::with_capacity(self.residents.len());
        for actor in &self.residents {
            let sees_speaker_gesture = self.has_visual_los(actor.pose.position_mm, speaker_pos);
            let sees_referent = match hit {
                PointingRaycastHit::Object { hit_point_mm, .. } => {
                    self.has_visual_los(actor.pose.position_mm, hit_point_mm)
                }
                _ => false,
            };
            let dual_los_clear = sees_speaker_gesture && sees_referent;
            statuses.push(ListenerPointingLos {
                listener_id: actor.resident.resident_id(),
                raycast_hit: hit.clone(),
                sees_speaker_gesture,
                sees_referent,
                dual_los_clear,
            });
        }
        (hit, statuses)
    }

    /// Execute a human pointing gesture without speech (e.g. `/api/point`).
    pub fn human_point(
        &mut self,
        ray: PointingRay,
    ) -> (PointingRaycastHit, Vec<ListenerPointingLos>) {
        self.tick += 1;
        self.human_last_point = Some(ray);
        self.evaluate_pointing(ray, self.human_pose.position_mm)
    }

    /// Execute a full physical human->resident dialogue turn:
    /// 1. Meter and debit human speaker energy fail-closed (0 mJ drift).
    /// 2. Raycast any pointing gesture and verify each resident's dual-LOS.
    /// 3. Propagate compositional acoustic sequence via inverse-square + wall occlusion.
    /// 4. Deliver strictly physical `PhysicalSensoryTurn` to each resident.
    /// 5. Meter and debit each resident's vocal response energy fail-closed (0 mJ drift).
    pub fn human_talk(
        &mut self,
        utterance: UtteranceSequence,
    ) -> Result<DialogueTurnResult, EmissionError> {
        if utterance.tokens.is_empty() && utterance.pointing_ray.is_none() {
            return Err(EmissionError::EmptyUtterance);
        }
        if utterance.tokens.len() > MAX_UTTERANCE_TOKENS {
            return Err(EmissionError::SequenceTooLong {
                len: utterance.tokens.len(),
                max: MAX_UTTERANCE_TOKENS,
            });
        }

        let speaker_cost = UtteranceSequence::compute_energy_cost(&utterance.tokens);
        // Fail-closed energy debit before advancing world or emitting anything!
        self.human_energy.debit_utterance(speaker_cost)?;
        self.tick += 1;
        if let Some(ray) = utterance.pointing_ray {
            self.human_last_point = Some(ray);
        }

        let (pointing_hit, pointing_los_list) = match utterance.pointing_ray {
            Some(ray) => {
                let (h, l) = self.evaluate_pointing(ray, utterance.speaker_pose.position_mm);
                (h, Some(l))
            }
            None => (PointingRaycastHit::None, None),
        };

        // Precompute physical sensory turns for every resident before mutating residents.
        let mut sensory_turns = Vec::with_capacity(self.residents.len());
        for (idx, actor) in self.residents.iter().enumerate() {
            let arrival = self.propagate_acoustics(&utterance, actor.pose.position_mm);
            let los = pointing_los_list.as_ref().map(|v| v[idx].clone());
            let perceived_pointing = los.as_ref().and_then(|l| {
                if !l.dual_los_clear {
                    return None;
                }
                match l.raycast_hit {
                    PointingRaycastHit::Object {
                        object_id,
                        hit_point_mm,
                        distance_mm,
                    } => self.objects.iter().find(|o| o.id == object_id).map(|obj| {
                        let rel = hit_point_mm.sub(actor.pose.position_mm);
                        PerceivedPointing {
                            target_signature: obj.material_signature,
                            target_relative_mm: Vec3Mm::new(
                                rel[0] as i32,
                                rel[1] as i32,
                                rel[2] as i32,
                            ),
                            speaker_to_target_mm: distance_mm,
                        }
                    }),
                    _ => None,
                }
            });

            let visible_objects = self
                .objects
                .iter()
                .filter(|obj| self.has_visual_los(actor.pose.position_mm, obj.bounds.center()))
                .map(|obj| {
                    let rel = obj.bounds.center().sub(actor.pose.position_mm);
                    PerceivedObject {
                        signature: obj.material_signature,
                        relative_mm: Vec3Mm::new(rel[0] as i32, rel[1] as i32, rel[2] as i32),
                    }
                })
                .collect();

            sensory_turns.push((
                PhysicalSensoryTurn {
                    tick: self.tick,
                    self_pose: actor.pose,
                    self_available_mj: actor.energy.available_mj,
                    acoustic_arrival: arrival,
                    perceived_pointing,
                    visible_objects,
                },
                los,
            ));
        }

        let mut resident_outcomes = Vec::with_capacity(self.residents.len());
        let current_tick = self.tick;
        let objects_snapshot = self.objects.clone();
        let walls_snapshot = self.walls.clone();

        for (actor, (turn, los)) in self.residents.iter_mut().zip(sensory_turns.into_iter()) {
            actor.last_heard_token_count = turn.acoustic_arrival.received_tokens.len();
            actor.last_saw_pointing = turn.perceived_pointing.is_some();

            let resp = actor.resident.observe_and_respond(&turn);

            // Apply bounded physical movement if unobstructed and affordable.
            let clamped_delta = Vec3Mm::new(
                resp.move_delta_mm
                    .x
                    .clamp(-MAX_RESIDENT_STRIDE_MM, MAX_RESIDENT_STRIDE_MM),
                resp.move_delta_mm
                    .y
                    .clamp(-MAX_RESIDENT_STRIDE_MM, MAX_RESIDENT_STRIDE_MM),
                resp.move_delta_mm
                    .z
                    .clamp(-MAX_RESIDENT_STRIDE_MM, MAX_RESIDENT_STRIDE_MM),
            );
            if clamped_delta != Vec3Mm::default() {
                let candidate = actor.pose.position_mm.add_clamped(clamped_delta);
                let hits_wall = walls_snapshot
                    .iter()
                    .any(|w| w.bounds.contains_point(candidate));
                if !hits_wall && actor.energy.debit_mechanical_heat(2).is_ok() {
                    actor.pose.position_mm = candidate;
                }
            }
            if let Some(dir) = resp.look_dir {
                actor.pose.look_dir = dir;
            }
            actor.last_pointing_dir = resp.point_dir;

            let response_pointing_hit = resp.point_dir.map(|dir| {
                let ray = PointingRay {
                    origin_mm: actor.pose.position_mm,
                    dir,
                };
                raycast_against(&objects_snapshot, &walls_snapshot, ray)
            });

            // Meter resident vocalization strictly fail-closed!
            let mut resp_utterance = None;
            let mut resp_cost = UtteranceEnergyCost::default();
            let mut resp_rejected = false;
            if !resp.utterance_tokens.is_empty() {
                let capped: Vec<PhonemeToken> = resp
                    .utterance_tokens
                    .into_iter()
                    .take(MAX_UTTERANCE_TOKENS)
                    .collect();
                let cost = UtteranceSequence::compute_energy_cost(&capped);
                match actor.energy.debit_utterance(cost) {
                    Ok(()) => {
                        let ptr_ray = resp.point_dir.map(|dir| PointingRay {
                            origin_mm: actor.pose.position_mm,
                            dir,
                        });
                        if let Ok(seq) = UtteranceSequence::from_tokens(
                            capped,
                            actor.pose,
                            ptr_ray,
                            current_tick,
                            240,
                        ) {
                            actor.last_emitted_utterance = Some(seq.clone());
                            resp_utterance = Some(seq);
                            resp_cost = cost;
                        }
                    }
                    Err(_) => {
                        resp_rejected = true;
                    }
                }
            } else {
                actor.last_emitted_utterance = None;
            }

            resident_outcomes.push(ResidentTurnOutcome {
                resident_id: actor.resident.resident_id(),
                resident_name: actor.name.clone(),
                acoustic_arrival: turn.acoustic_arrival,
                pointing_los: los,
                response_utterance: resp_utterance,
                response_energy_cost: resp_cost,
                response_energy_rejected: resp_rejected,
                response_pointing_hit,
                resident_energy_after: actor.energy,
            });
        }

        Ok(DialogueTurnResult {
            tick: self.tick,
            speaker_utterance: utterance,
            speaker_energy_cost: speaker_cost,
            speaker_energy_after: self.human_energy,
            pointing_hit,
            resident_outcomes,
        })
    }

    /// Trigger offline sleep consolidation on one resident (`Some(id)`) or all (`None`).
    pub fn sleep_consolidate(
        &mut self,
        resident_id: Option<u32>,
        ticks: u32,
    ) -> Vec<SleepConsolidationReport> {
        self.tick += 1;
        let mut reports = Vec::new();
        for actor in &mut self.residents {
            if resident_id.is_none() || resident_id == Some(actor.resident.resident_id()) {
                reports.push(actor.resident.sleep_consolidate(ticks));
            }
        }
        reports
    }
}

fn raycast_against(
    objects: &[WorldObject],
    walls: &[OpaqueWall],
    ray: PointingRay,
) -> PointingRaycastHit {
    let mut best_dist = MAX_POINTING_RANGE_MM + 1;
    let mut best = PointingRaycastHit::None;
    for wall in walls {
        if let Some(d) = ray_intersect_aabb(ray.origin_mm, ray.dir, MAX_POINTING_RANGE_MM, &wall.bounds) {
            if d < best_dist {
                best_dist = d;
                best = PointingRaycastHit::Wall {
                    wall_id: wall.id,
                    hit_point_mm: ray.point_at_distance(d),
                    distance_mm: d,
                };
            }
        }
    }
    for obj in objects {
        if let Some(d) = ray_intersect_aabb(ray.origin_mm, ray.dir, MAX_POINTING_RANGE_MM, &obj.bounds) {
            if d < best_dist {
                best_dist = d;
                best = PointingRaycastHit::Object {
                    object_id: obj.id,
                    hit_point_mm: ray.point_at_distance(d),
                    distance_mm: d,
                };
            }
        }
    }
    best
}

/// Build a canonical Fold Valley study room fixture with physical objects and
/// a tabula-rasa `HebbianSequenceResident` for interactive sessions & tests.
pub fn default_study_dialogue_world(
    human_initial_mj: u64,
    resident_initial_mj: u64,
) -> DialogueWorld<HebbianSequenceResident> {
    let mut world = DialogueWorld::new(
        SpeakerPose {
            position_mm: Vec3Mm::new(0, 1_600, 0),
            look_dir: Dir3Q14::default(),
        },
        human_initial_mj,
    );
    world.add_object(WorldObject {
        id: 1,
        label: "basalt_stone".to_string(),
        bounds: Aabb3Mm::new(Vec3Mm::new(3_000, 800, -300), Vec3Mm::new(3_600, 1_400, 300)),
        material_signature: [120, -40, 80, 15, 200, -10, 45, 90],
        opaque: true,
    });
    world.add_object(WorldObject {
        id: 2,
        label: "water_basin".to_string(),
        bounds: Aabb3Mm::new(Vec3Mm::new(2_800, 700, 1_800), Vec3Mm::new(3_500, 1_300, 2_500)),
        material_signature: [-90, 180, -30, 140, -20, 160, -15, 70],
        opaque: true,
    });
    world.add_object(WorldObject {
        id: 3,
        label: "scroll_shelf".to_string(),
        bounds: Aabb3Mm::new(Vec3Mm::new(2_600, 600, -2_600), Vec3Mm::new(3_400, 2_200, -1_800)),
        material_signature: [40, 60, 150, -50, 90, 30, 110, -20],
        opaque: true,
    });
    world.add_resident(
        "resident_alpha",
        SpeakerPose {
            position_mm: Vec3Mm::new(4_000, 1_600, 1_000),
            look_dir: Dir3Q14::from_delta(-1, 0, 0).unwrap(),
        },
        resident_initial_mj,
        HebbianSequenceResident::new(1),
    );
    world
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compositional_utterance_energy_conservation_and_grounding() {
        let mut world = default_study_dialogue_world(500, 500);
        // Move human close to basalt_stone (center 3300, 1100, 0) and resident (4000, 1600, 1000).
        world.move_human(Vec3Mm::new(2_000, 1_600, 0)).unwrap();
        let stone_center = world.objects[0].bounds.center();
        let point_dir = Dir3Q14::from_points(world.human_pose.position_mm, stone_center).unwrap();
        let ray = PointingRay {
            origin_mm: world.human_pose.position_mm,
            dir: point_dir,
        };
        let utt = UtteranceSequence::from_text(
            "warm basalt stone near river",
            world.human_pose,
            Some(ray),
            world.tick,
            DEFAULT_TOKEN_INTENSITY_MJ,
        )
        .unwrap();
        assert_eq!(utt.tokens.len(), 5);
        // Cost: 2 init + 5 * (2 heat + 4 acoustic) = 32 mJ
        assert_eq!(utt.prosody_energy_mj, 32);

        let res = world.human_talk(utt).unwrap();
        assert_eq!(res.speaker_energy_cost.total_mj(), 32);
        assert_eq!(res.speaker_energy_after.available_mj, 468);
        assert_eq!(res.speaker_energy_after.drift_mj(), 0);
        assert!(matches!(
            res.pointing_hit,
            PointingRaycastHit::Object { object_id: 1, .. }
        ));

        let alpha = &res.resident_outcomes[0];
        assert_eq!(alpha.acoustic_arrival.received_tokens.len(), 5);
        assert!(!alpha.acoustic_arrival.occluded_by_wall);
        assert!(alpha.pointing_los.as_ref().unwrap().dual_los_clear);
        let resp_seq = alpha.response_utterance.as_ref().expect("resident replies");
        assert!(!resp_seq.tokens.is_empty());
        assert_eq!(alpha.resident_energy_after.drift_mj(), 0);
        assert!(alpha.resident_energy_after.available_mj < 500);

        // Sleep consolidation and recall on silent pointing!
        let sleep_rep = world.sleep_consolidate(Some(1), 3);
        assert_eq!(sleep_rep[0].episodes_replayed, 3);
        assert!(sleep_rep[0].associations_consolidated >= 5);

        // Point silently (zero spoken words) -> resident recalls learned tokens for stone!
        let silent_point = UtteranceSequence::from_tokens(
            vec![],
            world.human_pose,
            Some(ray),
            world.tick,
            220,
        )
        .unwrap();
        let recall_res = world.human_talk(silent_point).unwrap();
        assert_eq!(recall_res.speaker_energy_cost.total_mj(), 0);
        let recalled = recall_res.resident_outcomes[0]
            .response_utterance
            .as_ref()
            .expect("resident recalls learned sequence for pointed stone");
        assert!(recalled.tokens.iter().any(|t| t.symbol == "warm" || t.symbol == "basalt" || t.symbol == "stone"));
    }

    #[test]
    fn negative_control_stone_wall_blocks_acoustics_and_dual_los() {
        let mut world = default_study_dialogue_world(500, 500);
        // Add a second resident behind an opaque stone wall at x = 6000..6500.
        world.add_wall(OpaqueWall::stone_wall(
            10,
            "granite_barrier",
            Aabb3Mm::new(Vec3Mm::new(5_500, 0, -4_000), Vec3Mm::new(6_000, 4_000, 4_000)),
        ));
        world.add_resident(
            "resident_occluded",
            SpeakerPose {
                position_mm: Vec3Mm::new(7_000, 1_600, 0),
                look_dir: Dir3Q14::from_delta(-1, 0, 0).unwrap(),
            },
            500,
            HebbianSequenceResident::new(2),
        );

        world.move_human(Vec3Mm::new(2_000, 1_600, 0)).unwrap();
        let stone_center = world.objects[0].bounds.center();
        let ray = PointingRay {
            origin_mm: world.human_pose.position_mm,
            dir: Dir3Q14::from_points(world.human_pose.position_mm, stone_center).unwrap(),
        };
        let utt = UtteranceSequence::from_text(
            "quartz crystal beacon",
            world.human_pose,
            Some(ray),
            world.tick,
            DEFAULT_TOKEN_INTENSITY_MJ,
        )
        .unwrap();
        let res = world.human_talk(utt).unwrap();

        // Unoccluded control hears & sees referent.
        assert_eq!(res.resident_outcomes[0].acoustic_arrival.received_tokens.len(), 3);
        assert!(res.resident_outcomes[0].pointing_los.as_ref().unwrap().dual_los_clear);

        // Stone-wall occluded resident receives ZERO tokens, ZERO pointing referent, spends 0 mJ.
        let occ = &res.resident_outcomes[1];
        assert!(occ.acoustic_arrival.occluded_by_wall);
        assert_eq!(occ.acoustic_arrival.wall_transmission_permille, 0);
        assert!(occ.acoustic_arrival.received_tokens.is_empty());
        let los = occ.pointing_los.as_ref().unwrap();
        assert!(!los.sees_speaker_gesture);
        assert!(!los.sees_referent);
        assert!(!los.dual_los_clear);
        assert!(occ.response_utterance.is_none());
        assert_eq!(occ.resident_energy_after.available_mj, 500);
        assert_eq!(occ.resident_energy_after.drift_mj(), 0);
    }

    #[test]
    fn negative_control_out_of_range_attenuates_below_hearing_floor() {
        let mut world = default_study_dialogue_world(500, 500);
        // Move human 15 meters away from resident (x = -11_000 vs resident x = 4_000 -> 15.03 m > 10.0 m).
        world.move_human(Vec3Mm::new(-11_000, 1_600, 1_000)).unwrap();
        let utt = UtteranceSequence::from_text(
            "distant acoustic pulse",
            world.human_pose,
            None,
            world.tick,
            DEFAULT_TOKEN_INTENSITY_MJ,
        )
        .unwrap();
        let res = world.human_talk(utt).unwrap();
        // Speaker still pays physical emission energy.
        assert!(res.speaker_energy_cost.total_mj() > 0);
        assert_eq!(res.speaker_energy_after.drift_mj(), 0);
        // Listener receives ZERO tokens due to inverse-square attenuation.
        let alpha = &res.resident_outcomes[0];
        assert!(!alpha.acoustic_arrival.occluded_by_wall);
        assert!(alpha.acoustic_arrival.out_of_range);
        assert!(alpha.acoustic_arrival.received_tokens.is_empty());
        assert!(alpha.response_utterance.is_none());
    }

    #[test]
    fn negative_control_zero_energy_fails_closed() {
        let mut world = default_study_dialogue_world(0, 500);
        let utt = UtteranceSequence::from_text(
            "unpowered voice test",
            world.human_pose,
            None,
            world.tick,
            DEFAULT_TOKEN_INTENSITY_MJ,
        )
        .unwrap();
        let err = world.human_talk(utt).unwrap_err();
        assert!(matches!(
            err,
            EmissionError::InsufficientEnergy {
                required_mj: 20,
                available_mj: 0
            }
        ));
        assert_eq!(world.human_energy.available_mj, 0);
        assert_eq!(world.human_energy.total_spent_mj(), 0);
        assert_eq!(world.human_energy.drift_mj(), 0);
        assert_eq!(world.tick, 0);
    }
}
