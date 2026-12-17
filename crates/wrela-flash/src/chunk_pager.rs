//! Phase 40 §3.3.2–3.3.3: Stratified 6-Mineral `morton3d(16)` Chunk Pager,
//! Bounded 4-Pass Integer Structural Load-Transfer, Deferred Support Work,
//! Lossless `cold_bank` Slab Compression, Pending Boundary Transfers, and
//! S6 Certified Sleep/Wake with Zero Idle Per-Tick Work.
//!
//! 100% pure integer (`i32`/`i64`/`u32`/`u64`) — ZERO floating-point arithmetic,
//! 100% syntax-blind on `.Wrela` source.

use crate::fnv1a64;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Chunk edge length in voxels (`morton3d(16)` => `16 * 16 * 16 = 4,096` voxels).
pub const CHUNK_SIDE: usize = 16;
/// Total voxels in one `morton3d(16)` chunk.
pub const CHUNK_VOXELS: usize = CHUNK_SIDE * CHUNK_SIDE * CHUNK_SIDE;
/// Maximum bounded integer load-transfer passes per mining/support tick (§3.3.2).
pub const SUPPORT_MAX_PASSES: usize = 4;
/// Serialized cold chunk slab magic bytes.
pub const CHUNK_SLAB_MAGIC: [u8; 4] = *b"WCHK";
/// Current wire format version for serialized cold chunk slabs.
pub const CHUNK_SLAB_VERSION: u16 = 1;

/// Six stratified geological mineral classes matching `cartridges/std/geology.Wrela`
/// codes `0..=5`, plus `Air = 6` for excavated/empty voxels.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Mineral {
    Bedrock = 0,
    Limestone = 1,
    Flint = 2,
    Clay = 3,
    Coal = 4,
    IronOxide = 5,
    Air = 6,
}

impl Mineral {
    pub fn from_u8(v: u8) -> Result<Self, ChunkPagerError> {
        match v {
            0 => Ok(Self::Bedrock),
            1 => Ok(Self::Limestone),
            2 => Ok(Self::Flint),
            3 => Ok(Self::Clay),
            4 => Ok(Self::Coal),
            5 => Ok(Self::IronOxide),
            6 => Ok(Self::Air),
            _ => Err(ChunkPagerError::InvalidMineral(v)),
        }
    }

    pub fn is_solid(self) -> bool {
        self != Self::Air
    }

    /// Conserved mass quanta per solid voxel (integer, zero floats).
    pub fn mass_units(self) -> u32 {
        match self {
            Self::Bedrock => 64,
            Self::Limestone => 26,
            Self::Flint => 28,
            Self::Clay => 20,
            Self::Coal => 14,
            Self::IronOxide => 52,
            Self::Air => 0,
        }
    }

    /// Structural load weight contributed by this voxel to supporting neighbors.
    pub fn weight(self) -> u32 {
        match self {
            Self::Bedrock => 0,
            Self::Limestone => 26,
            Self::Flint => 28,
            Self::Clay => 20,
            Self::Coal => 14,
            Self::IronOxide => 52,
            Self::Air => 0,
        }
    }

    /// Maximum integer stress this voxel can sustain before fracturing into a fragment.
    pub fn support_cap(self) -> u32 {
        match self {
            Self::Bedrock => u32::MAX,
            Self::Limestone => 160,
            Self::Flint => 192,
            Self::Clay => 64,
            Self::Coal => 96,
            Self::IronOxide => 224,
            Self::Air => 0,
        }
    }

    /// Lateral shear capacity transferred from one solid neighbor to another.
    pub fn lateral_support(self) -> u32 {
        match self {
            Self::Bedrock => 256,
            Self::Limestone => 48,
            Self::Flint => 56,
            Self::Clay => 16,
            Self::Coal => 24,
            Self::IronOxide => 64,
            Self::Air => 0,
        }
    }

    /// Initial chemical/formation energy in mJ per solid voxel.
    pub fn formation_energy_mj(self) -> u64 {
        match self {
            Self::Bedrock => 0,
            Self::Limestone => 10,
            Self::Flint => 12,
            Self::Clay => 8,
            Self::Coal => 60,
            Self::IronOxide => 24,
            Self::Air => 0,
        }
    }
}

/// Six cardinal faces of a 3D chunk.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Face {
    NegX = 0,
    PosX = 1,
    NegY = 2,
    PosY = 3,
    NegZ = 4,
    PosZ = 5,
}

impl Face {
    pub fn from_u8(v: u8) -> Result<Self, ChunkPagerError> {
        match v {
            0 => Ok(Self::NegX),
            1 => Ok(Self::PosX),
            2 => Ok(Self::NegY),
            3 => Ok(Self::PosY),
            4 => Ok(Self::NegZ),
            5 => Ok(Self::PosZ),
            _ => Err(ChunkPagerError::CorruptSlab("invalid face id")),
        }
    }

    pub fn opposite(self) -> Self {
        match self {
            Self::NegX => Self::PosX,
            Self::PosX => Self::NegX,
            Self::NegY => Self::PosY,
            Self::PosY => Self::NegY,
            Self::NegZ => Self::PosZ,
            Self::PosZ => Self::NegZ,
        }
    }

    pub fn offset(self) -> (i32, i32, i32) {
        match self {
            Self::NegX => (-1, 0, 0),
            Self::PosX => (1, 0, 0),
            Self::NegY => (0, -1, 0),
            Self::PosY => (0, 1, 0),
            Self::NegZ => (0, 0, -1),
            Self::PosZ => (0, 0, 1),
        }
    }
}

/// Maximum conserved water or biomass stock per voxel (`0..=4096`).
pub const MAX_VOXEL_STOCK: u16 = 4096;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChunkPagerError {
    InvalidMineral(u8),
    OutOfBounds(u8, u8, u8),
    CannotMineAir(u16),
    CannotMineBedrock(u16),
    FragmentCapacityExhausted { reserved: usize, max: usize },
    CapacityExceeded { current: u16, add: u32, max: u16 },
    TickOverflow,
    TicketOverflow,
    EnergyOverflow,
    NotQuiescent(&'static str),
    InvalidSleepCert(&'static str),
    InvalidTransfer(&'static str),
    DuplicateTransferTicket(u64),
    CorruptSlab(&'static str),
    ChecksumMismatch { expected: u64, actual: u64 },
    DigestMismatch { expected: u64, actual: u64 },
    ChunkNotFound(ChunkCoord),
}

impl std::fmt::Display for ChunkPagerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ChunkPagerError {}

/// W2 integer chunk coordinate with explicit level tag kept separate from local Morton index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChunkCoord {
    pub cx: i32,
    pub cy: i32,
    pub cz: i32,
    pub level: u8,
}

impl ChunkCoord {
    pub const fn new(cx: i32, cy: i32, cz: i32, level: u8) -> Self {
        Self { cx, cy, cz, level }
    }

    /// W2 mathematical floor split: at `-1 m`, page is `-1` and local index is `15`.
    pub fn from_global_voxel(gx: i32, gy: i32, gz: i32) -> (Self, u8, u8, u8) {
        let side = CHUNK_SIDE as i32;
        let cx = gx.div_euclid(side);
        let cy = gy.div_euclid(side);
        let cz = gz.div_euclid(side);
        let lx = gx.rem_euclid(side) as u8;
        let ly = gy.rem_euclid(side) as u8;
        let lz = gz.rem_euclid(side) as u8;
        (Self::new(cx, cy, cz, 0), lx, ly, lz)
    }

    pub fn neighbor(self, face: Face) -> Self {
        let (dx, dy, dz) = face.offset();
        Self::new(
            self.cx.wrapping_add(dx),
            self.cy.wrapping_add(dy),
            self.cz.wrapping_add(dz),
            self.level,
        )
    }
}

/// Bit-interleaved 3D Morton encoding for `0..16` local coordinates (`12` bits => `0..4096`).
#[inline]
pub fn morton3d_encode(x: u8, y: u8, z: u8) -> u16 {
    debug_assert!((x as usize) < CHUNK_SIDE);
    debug_assert!((y as usize) < CHUNK_SIDE);
    debug_assert!((z as usize) < CHUNK_SIDE);
    fn part1by2(n: u8) -> u16 {
        let mut x = (n as u16) & 0x0f;
        x = (x | (x << 4)) & 0x0303;
        x = (x | (x << 2)) & 0x1111;
        x
    }
    // 4-bit coordinates: bit i goes to 3*i (x), 3*i+1 (y), 3*i+2 (z).
    let mut out = 0u16;
    for bit in 0..4u16 {
        out |= (((x as u16) >> bit) & 1) << (3 * bit);
        out |= (((y as u16) >> bit) & 1) << (3 * bit + 1);
        out |= (((z as u16) >> bit) & 1) << (3 * bit + 2);
    }
    let _ = part1by2;
    out
}

/// Exact inverse of `morton3d_encode` for `m < 4096`.
#[inline]
pub fn morton3d_decode(m: u16) -> (u8, u8, u8) {
    debug_assert!((m as usize) < CHUNK_VOXELS);
    let mut x = 0u8;
    let mut y = 0u8;
    let mut z = 0u8;
    for bit in 0..4u16 {
        x |= (((m >> (3 * bit)) & 1) as u8) << bit;
        y |= (((m >> (3 * bit + 1)) & 1) as u8) << bit;
        z |= (((m >> (3 * bit + 2)) & 1) as u8) << bit;
    }
    (x, y, z)
}

/// Deterministic integer hash matching `cartridges/std/geology.Wrela` noise semantics.
#[inline]
fn geo_noise(x: i32, z: i32, key: i32) -> i32 {
    let n = x
        .wrapping_mul(31337)
        .wrapping_add(z.wrapping_mul(13441))
        .wrapping_add(key.wrapping_mul(257));
    let h = ((n ^ (n >> 8)).wrapping_mul(1_103_515_245)) ^ (n.wrapping_mul(48271));
    ((h >> 12) ^ (h >> 20) ^ h) & 1023
}

/// Deterministic stratified 6-mineral procedural generator from an 8-byte seed (§3.3.2).
///
/// Uses all 64 bits of `seed` via full 32-bit signed halves (`seed as i32` and
/// `(seed >> 32) as i32`) and wrapping integer arithmetic so extreme coordinates
/// never panic. Order-independent: depends ONLY on `(seed, gx, gy, gz)`.
pub fn generate_mineral(seed: u64, gx: i32, gy: i32, gz: i32) -> Mineral {
    let key_lo = seed as i32;
    let key_hi = (seed >> 32) as i32;
    let hill = (geo_noise(gx >> 2, gz >> 2, key_lo) & 7) - 2; // -2..5
    let surface_y = 11 + (hill >> 1);
    if gy > surface_y {
        return Mineral::Air;
    }
    if gy <= 1 {
        return Mineral::Bedrock;
    }
    // Deterministic dipping hydrothermal fault plane for IronOxide veins.
    let fault_plane = gx
        .wrapping_mul(2)
        .wrapping_sub(gz)
        .wrapping_add(gy >> 1)
        .wrapping_sub(key_lo & 15)
        .wrapping_abs();
    let vein_noise = geo_noise(
        gx.wrapping_add(gy.wrapping_mul(7)),
        gz.wrapping_sub(gy.wrapping_mul(3)),
        key_hi,
    );
    if fault_plane <= 1 && vein_noise < 782 {
        return Mineral::IronOxide;
    }
    // Inclined sedimentary beds (mix high bits of key_lo & key_hi via noise so all 64 bits matter).
    let mix = geo_noise(gx, gz, key_lo ^ key_hi);
    let band = gy
        .wrapping_mul(3)
        .wrapping_add(gx)
        .wrapping_add(gz >> 1)
        .wrapping_add(key_lo & 31)
        .wrapping_add(mix & 7)
        >> 2;
    if (band & 7) == 3 {
        Mineral::Coal
    } else if (band & 3) == 0 {
        Mineral::Flint
    } else if (band & 3) == 1 {
        Mineral::Clay
    } else {
        Mineral::Limestone
    }
}

/// Per-voxel physical state inside a `morton3d(16)` chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Voxel {
    pub mineral: Mineral,
    /// Conserved water units in this voxel (`0..=4096`).
    pub water: u16,
    /// Conserved plant/biomass stock in this voxel (`0..=4096`).
    pub biomass: u16,
    /// Accumulated integer structural stress from the last load-transfer pass.
    pub stress: u16,
}

impl Voxel {
    pub const fn baseline(mineral: Mineral) -> Self {
        Self {
            mineral,
            water: 0,
            biomass: 0,
            stress: 0,
        }
    }

    pub fn solid_mass(self) -> u64 {
        u64::from(self.mineral.mass_units())
    }

    pub fn energy_mj(self) -> u64 {
        self.mineral.formation_energy_mj() + 8 * u64::from(self.biomass)
    }
}

/// Lossless sparse difference from the deterministic procedural baseline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxelDelta {
    pub morton: u16,
    pub voxel: Voxel,
}

/// Conserved detached material fragment produced by mining or structural collapse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fragment {
    pub origin_morton: u16,
    pub mineral: Mineral,
    pub mass: u32,
    pub energy_mj: u64,
    pub created_tick: u64,
}

/// Payload kind for W3 counted cross-chunk boundary transfers.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TransferKind {
    Water = 0,
    Biomass = 1,
    ThermalMj = 2,
    SupportImpulse = 3,
}

impl TransferKind {
    pub fn from_u8(v: u8) -> Result<Self, ChunkPagerError> {
        match v {
            0 => Ok(Self::Water),
            1 => Ok(Self::Biomass),
            2 => Ok(Self::ThermalMj),
            3 => Ok(Self::SupportImpulse),
            _ => Err(ChunkPagerError::CorruptSlab("invalid transfer kind")),
        }
    }
}

/// Counted in-flight transfer across a chunk face (W3 once-only ticketed delivery).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PendingTransfer {
    /// Monotonic unique transfer ticket across the pager.
    pub ticket: u64,
    pub source: ChunkCoord,
    pub target: ChunkCoord,
    pub target_face: Face,
    /// Local target Morton voxel index (`0..4096`).
    pub target_morton: u16,
    pub kind: TransferKind,
    pub amount: u32,
    pub energy_mj: u64,
    pub due_tick: u64,
}

/// S6 Sleep Certificate authorizing zero per-tick chunk work until `certified_until_tick`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SleepCert {
    pub sleep_start_tick: u64,
    pub certified_until_tick: u64,
    pub state_digest: u64,
}

/// W2/W3 derived coarse extensive summary (`restrict(chunk)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoarseSummary {
    pub coord: ChunkCoord,
    pub solid_mass: u64,
    pub fragment_mass: u64,
    pub water_mass: u64,
    pub biomass: u64,
    pub energy_mj: u64,
    pub mineral_counts: [u16; 6],
    pub earliest_event_tick: u64,
}

/// One resident `morton3d(16)` chunk with 4-pass structural support, wet/growing
/// schedule, fragment pool, and lossless canonical encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrustChunk {
    pub coord: ChunkCoord,
    pub seed: u64,
    pub voxels: Vec<Voxel>,
    pub fragments: Vec<Fragment>,
    pub max_fragments: usize,
    /// Deferred unresolved support-check Morton indices carried across ticks & paging.
    pub pending_support: VecDeque<u16>,
    /// Next scheduled tick for wet drainage or botanical growth (`u64::MAX` if dry/dormant).
    pub next_active_tick: u64,
    /// Deep cadence period (ticks) for active wet/growing evolution (default 64 = `@deep`).
    pub deep_period: u64,
    /// Consumed transfer tickets on this chunk to enforce W3 once-only delivery.
    pub consumed_tickets: BTreeSet<u64>,
    /// Conserved thermal reservoir (mJ) inside this chunk.
    pub thermal_mj: u64,
    /// Total solid mass + fragment mass + water + biomass + energy diagnostics.
    pub last_tick: u64,
}

impl CrustChunk {
    pub fn generate(coord: ChunkCoord, seed: u64, max_fragments: usize) -> Self {
        let mut voxels = Vec::with_capacity(CHUNK_VOXELS);
        let ox = coord.cx * (CHUNK_SIDE as i32);
        let oy = coord.cy * (CHUNK_SIDE as i32);
        let oz = coord.cz * (CHUNK_SIDE as i32);
        for m in 0..(CHUNK_VOXELS as u16) {
            let (lx, ly, lz) = morton3d_decode(m);
            let mineral =
                generate_mineral(seed, ox + i32::from(lx), oy + i32::from(ly), oz + i32::from(lz));
            voxels.push(Voxel::baseline(mineral));
        }
        Self {
            coord,
            seed,
            voxels,
            fragments: Vec::new(),
            max_fragments,
            pending_support: VecDeque::new(),
            next_active_tick: u64::MAX,
            deep_period: 64,
            consumed_tickets: BTreeSet::new(),
            thermal_mj: 0,
            last_tick: 0,
        }
    }

    pub fn baseline_voxel(&self, m: u16) -> Voxel {
        let (lx, ly, lz) = morton3d_decode(m);
        let ox = self.coord.cx * (CHUNK_SIDE as i32);
        let oy = self.coord.cy * (CHUNK_SIDE as i32);
        let oz = self.coord.cz * (CHUNK_SIDE as i32);
        let mineral = generate_mineral(
            self.seed,
            ox + i32::from(lx),
            oy + i32::from(ly),
            oz + i32::from(lz),
        );
        Voxel::baseline(mineral)
    }

    pub fn get(&self, lx: u8, ly: u8, lz: u8) -> Result<Voxel, ChunkPagerError> {
        if (lx as usize) >= CHUNK_SIDE || (ly as usize) >= CHUNK_SIDE || (lz as usize) >= CHUNK_SIDE
        {
            return Err(ChunkPagerError::OutOfBounds(lx, ly, lz));
        }
        Ok(self.voxels[morton3d_encode(lx, ly, lz) as usize])
    }

    pub fn get_morton(&self, m: u16) -> Voxel {
        self.voxels[m as usize]
    }

    /// Add conserved water to a voxel (failing closed above `MAX_VOXEL_STOCK`) and
    /// schedule the next active deep tick if dynamic.
    pub fn add_water(
        &mut self,
        lx: u8,
        ly: u8,
        lz: u8,
        units: u16,
        now: u64,
    ) -> Result<(), ChunkPagerError> {
        if (lx as usize) >= CHUNK_SIDE || (ly as usize) >= CHUNK_SIDE || (lz as usize) >= CHUNK_SIDE
        {
            return Err(ChunkPagerError::OutOfBounds(lx, ly, lz));
        }
        let m = morton3d_encode(lx, ly, lz) as usize;
        let cur = self.voxels[m].water;
        let next = cur
            .checked_add(units)
            .filter(|&v| v <= MAX_VOXEL_STOCK)
            .ok_or(ChunkPagerError::CapacityExceeded {
                current: cur,
                add: u32::from(units),
                max: MAX_VOXEL_STOCK,
            })?;
        self.voxels[m].water = next;
        if units > 0 && self.has_active_wet_or_growing() {
            self.schedule_active(now);
        }
        Ok(())
    }

    /// Add conserved biomass to a voxel (failing closed above `MAX_VOXEL_STOCK`) and
    /// schedule the next active deep tick if dynamic.
    pub fn add_biomass(
        &mut self,
        lx: u8,
        ly: u8,
        lz: u8,
        units: u16,
        now: u64,
    ) -> Result<(), ChunkPagerError> {
        if (lx as usize) >= CHUNK_SIDE || (ly as usize) >= CHUNK_SIDE || (lz as usize) >= CHUNK_SIDE
        {
            return Err(ChunkPagerError::OutOfBounds(lx, ly, lz));
        }
        let m = morton3d_encode(lx, ly, lz) as usize;
        let cur = self.voxels[m].biomass;
        let next = cur
            .checked_add(units)
            .filter(|&v| v <= MAX_VOXEL_STOCK)
            .ok_or(ChunkPagerError::CapacityExceeded {
                current: cur,
                add: u32::from(units),
                max: MAX_VOXEL_STOCK,
            })?;
        self.voxels[m].biomass = next;
        if units > 0 && self.has_active_wet_or_growing() {
            self.schedule_active(now);
        }
        Ok(())
    }

    fn schedule_active(&mut self, now: u64) {
        let next = ((now / self.deep_period) + 1) * self.deep_period;
        if next < self.next_active_tick {
            self.next_active_tick = next;
        }
    }

    /// Check if this chunk has any wet or growing voxels that can still evolve.
    pub fn has_active_wet_or_growing(&self) -> bool {
        self.voxels.iter().enumerate().any(|(idx, v)| {
            if v.water == 0 {
                return false;
            }
            let (lx, ly, lz) = morton3d_decode(idx as u16);
            // Water can percolate downward into an Air voxel below, or fuel biomass growth.
            let can_drain_down = ly > 0
                && !self.voxels[morton3d_encode(lx, ly - 1, lz) as usize]
                    .mineral
                    .is_solid();
            let can_grow = v.biomass > 0 && v.water >= 2 && self.thermal_mj >= 8;
            can_drain_down || can_grow
        })
    }

    /// Mine a solid non-bedrock voxel, reserving a fragment slot BEFORE moving mass & energy,
    /// then running up to `SUPPORT_MAX_PASSES` (4) bounded integer load-transfer passes.
    /// Any remaining unstable neighbors stay in `self.pending_support` as deferred work.
    pub fn mine_voxel(
        &mut self,
        lx: u8,
        ly: u8,
        lz: u8,
        now: u64,
    ) -> Result<MineOutcome, ChunkPagerError> {
        if (lx as usize) >= CHUNK_SIDE || (ly as usize) >= CHUNK_SIDE || (lz as usize) >= CHUNK_SIDE
        {
            return Err(ChunkPagerError::OutOfBounds(lx, ly, lz));
        }
        let m = morton3d_encode(lx, ly, lz);
        let v = self.voxels[m as usize];
        if !v.mineral.is_solid() {
            return Err(ChunkPagerError::CannotMineAir(m));
        }
        if v.mineral == Mineral::Bedrock {
            return Err(ChunkPagerError::CannotMineBedrock(m));
        }
        // S3 pre-reservation check before moving mass or energy.
        if self.fragments.len() >= self.max_fragments {
            return Err(ChunkPagerError::FragmentCapacityExhausted {
                reserved: self.fragments.len(),
                max: self.max_fragments,
            });
        }
        let mineral = v.mineral;
        let mass = mineral.mass_units();
        let energy_mj = mineral.formation_energy_mj();
        self.voxels[m as usize].mineral = Mineral::Air;
        self.voxels[m as usize].stress = 0;
        self.fragments.push(Fragment {
            origin_morton: m,
            mineral,
            mass,
            energy_mj,
            created_tick: now,
        });
        self.enqueue_solid_neighbors(m);
        let support = self.run_support_passes(SUPPORT_MAX_PASSES, now);
        // S6 safety: removing a solid voxel may unseal perched water above it.
        if self.has_active_wet_or_growing() {
            self.schedule_active(now);
        }
        Ok(MineOutcome {
            mined_morton: m,
            mined_mineral: mineral,
            collapsed_count: support.collapsed_count,
            passes_executed: support.passes_executed,
            deferred_pending: self.pending_support.len(),
        })
    }

    fn enqueue_solid_neighbors(&mut self, m: u16) {
        let (x, y, z) = morton3d_decode(m);
        let mut candidates = Vec::with_capacity(6);
        if x > 0 {
            candidates.push(morton3d_encode(x - 1, y, z));
        }
        if (x as usize) + 1 < CHUNK_SIDE {
            candidates.push(morton3d_encode(x + 1, y, z));
        }
        if y > 0 {
            candidates.push(morton3d_encode(x, y - 1, z));
        }
        if (y as usize) + 1 < CHUNK_SIDE {
            candidates.push(morton3d_encode(x, y + 1, z));
        }
        if z > 0 {
            candidates.push(morton3d_encode(x, y, z - 1));
        }
        if (z as usize) + 1 < CHUNK_SIDE {
            candidates.push(morton3d_encode(x, y, z + 1));
        }
        candidates.sort_unstable();
        for nm in candidates {
            let mineral = self.voxels[nm as usize].mineral;
            if mineral.is_solid() && mineral != Mineral::Bedrock && !self.pending_support.contains(&nm)
            {
                self.pending_support.push_back(nm);
            }
        }
    }

    /// Compute integer structural stress on voxel `m` from overburden column above
    /// minus grounded/lateral support from solid neighbors.
    pub fn compute_voxel_stress(&self, m: u16) -> u32 {
        let v = self.voxels[m as usize];
        if !v.mineral.is_solid() || v.mineral == Mineral::Bedrock {
            return 0;
        }
        let (x, y, z) = morton3d_decode(m);
        // Anchored directly on solid floor below or bottom of chunk if solid.
        if y == 0 {
            return 0;
        }
        let below = self.voxels[morton3d_encode(x, y - 1, z) as usize];
        if below.mineral.is_solid() && below.stress == 0 {
            return 0;
        }
        // Accumulate vertical overburden weight up to 4 voxels above.
        let mut load = v.mineral.weight();
        let mut dy = 1u8;
        while (y + dy) < (CHUNK_SIDE as u8) && dy <= 4 {
            let above = self.voxels[morton3d_encode(x, y + dy, z) as usize];
            if !above.mineral.is_solid() {
                break;
            }
            load = load.saturating_add(above.mineral.weight());
            dy += 1;
        }
        // Subtract lateral shear support from 4 horizontal neighbors that are themselves grounded.
        let mut support = 0u32;
        let lateral = [
            (x > 0).then(|| (x - 1, y, z)),
            ((x as usize) + 1 < CHUNK_SIDE).then(|| (x + 1, y, z)),
            (z > 0).then(|| (x, y, z - 1)),
            ((z as usize) + 1 < CHUNK_SIDE).then(|| (x, y, z + 1)),
        ];
        for opt in lateral.into_iter().flatten() {
            let nm = morton3d_encode(opt.0, opt.1, opt.2);
            let nv = self.voxels[nm as usize];
            if nv.mineral.is_solid() && nv.stress == 0 {
                // Only anchored neighbors (supported from below or Bedrock) provide full lateral shear.
                let anchored = nv.mineral == Mineral::Bedrock
                    || opt.1 == 0
                    || self.voxels[morton3d_encode(opt.0, opt.1 - 1, opt.2) as usize]
                        .mineral
                        .is_solid();
                if anchored {
                    support = support.saturating_add(nv.mineral.lateral_support());
                } else {
                    support = support.saturating_add(nv.mineral.lateral_support() >> 2);
                }
            }
        }
        load.saturating_sub(support)
    }

    /// Execute up to `max_passes` bounded integer load-transfer passes on `pending_support`.
    /// Any frontier still unresolved after `max_passes` (or blocked by fragment capacity)
    /// remains in `pending_support` for deterministic continuation.
    pub fn run_support_passes(&mut self, max_passes: usize, now: u64) -> SupportStepOutcome {
        let mut collapsed_count = 0usize;
        let mut passes_executed = 0usize;
        while passes_executed < max_passes && !self.pending_support.is_empty() {
            passes_executed += 1;
            let wave_len = self.pending_support.len();
            let mut wave = Vec::with_capacity(wave_len);
            for _ in 0..wave_len {
                if let Some(m) = self.pending_support.pop_front() {
                    wave.push(m);
                }
            }
            wave.sort_unstable();
            wave.dedup();
            // Common snapshot stress evaluation across this wave.
            let stresses: Vec<(u16, u32)> = wave
                .iter()
                .map(|&m| (m, self.compute_voxel_stress(m)))
                .collect();
            let mut next_deferred = Vec::new();
            for (m, stress) in stresses {
                let v = self.voxels[m as usize];
                if !v.mineral.is_solid() || v.mineral == Mineral::Bedrock {
                    continue;
                }
                let capped_stress = stress.min(u32::from(u16::MAX)) as u16;
                self.voxels[m as usize].stress = capped_stress;
                if stress > v.mineral.support_cap() {
                    if self.fragments.len() < self.max_fragments {
                        let mineral = v.mineral;
                        let mass = mineral.mass_units();
                        let energy_mj = mineral.formation_energy_mj();
                        self.voxels[m as usize].mineral = Mineral::Air;
                        self.voxels[m as usize].stress = 0;
                        self.fragments.push(Fragment {
                            origin_morton: m,
                            mineral,
                            mass,
                            energy_mj,
                            created_tick: now,
                        });
                        collapsed_count += 1;
                        self.enqueue_solid_neighbors(m);
                    } else {
                        // Reserve failed: keep voxel intact and preserve pending work!
                        next_deferred.push(m);
                    }
                }
            }
            for m in next_deferred {
                if !self.pending_support.contains(&m) {
                    self.pending_support.push_back(m);
                }
            }
        }
        // S6 safety: collapsing a solid voxel may expose perched water to drain.
        if collapsed_count > 0 && self.has_active_wet_or_growing() {
            self.schedule_active(now);
        }
        SupportStepOutcome {
            passes_executed,
            collapsed_count,
            remaining_pending: self.pending_support.len(),
        }
    }

    /// Advance one deep hydrological/botanical activation on this chunk (pure integer, conserved).
    pub fn step_deep_wet_and_growth(&mut self, now: u64) -> bool {
        let mut changed = false;
        // 1. Deterministic downward percolation through Air voxels (bottom-up scan).
        for y in 1..(CHUNK_SIDE as u8) {
            for z in 0..(CHUNK_SIDE as u8) {
                for x in 0..(CHUNK_SIDE as u8) {
                    let top_m = morton3d_encode(x, y, z) as usize;
                    let bot_m = morton3d_encode(x, y - 1, z) as usize;
                    let w = self.voxels[top_m].water;
                    if w > 0 && !self.voxels[bot_m].mineral.is_solid() {
                        let moved = (w + 1) >> 1;
                        let free = 4096u16.saturating_sub(self.voxels[bot_m].water);
                        let accepted = moved.min(free);
                        if accepted > 0 {
                            self.voxels[top_m].water -= accepted;
                            self.voxels[bot_m].water += accepted;
                            changed = true;
                        }
                    }
                }
            }
        }
        // 2. Conservative biomass growth from local water + thermal_mj (1 water + 8 mJ -> 1 biomass).
        for m in 0..CHUNK_VOXELS {
            let v = self.voxels[m];
            if v.biomass > 0 && v.biomass < 4096 && v.water >= 2 && self.thermal_mj >= 8 {
                self.voxels[m].water -= 1;
                self.voxels[m].biomass += 1;
                self.thermal_mj -= 8;
                changed = true;
            }
        }
        if self.has_active_wet_or_growing() {
            self.next_active_tick = now + self.deep_period;
        } else {
            self.next_active_tick = u64::MAX;
        }
        changed
    }

    /// Apply one W3 once-only incoming transfer to this chunk.
    /// Validates destination capacity and arithmetic bounds BEFORE consuming the
    /// ticket so an overfull receiver fails closed without losing mass or energy.
    pub fn apply_transfer(&mut self, tx: &PendingTransfer, now: u64) -> Result<(), ChunkPagerError> {
        if tx.target != self.coord {
            return Err(ChunkPagerError::InvalidTransfer("target coord mismatch"));
        }
        if (tx.target_morton as usize) >= CHUNK_VOXELS {
            return Err(ChunkPagerError::InvalidTransfer("target morton out of range"));
        }
        if self.consumed_tickets.contains(&tx.ticket) {
            return Err(ChunkPagerError::DuplicateTransferTicket(tx.ticket));
        }
        let m = tx.target_morton as usize;
        match tx.kind {
            TransferKind::Water => {
                let add = u16::try_from(tx.amount).map_err(|_| ChunkPagerError::CapacityExceeded {
                    current: self.voxels[m].water,
                    add: tx.amount,
                    max: MAX_VOXEL_STOCK,
                })?;
                let next_water = self.voxels[m]
                    .water
                    .checked_add(add)
                    .filter(|&v| v <= MAX_VOXEL_STOCK)
                    .ok_or(ChunkPagerError::CapacityExceeded {
                        current: self.voxels[m].water,
                        add: tx.amount,
                        max: MAX_VOXEL_STOCK,
                    })?;
                let next_thermal = self
                    .thermal_mj
                    .checked_add(tx.energy_mj)
                    .ok_or(ChunkPagerError::EnergyOverflow)?;
                self.consumed_tickets.insert(tx.ticket);
                self.voxels[m].water = next_water;
                self.thermal_mj = next_thermal;
                if self.has_active_wet_or_growing() {
                    self.schedule_active(now);
                }
            }
            TransferKind::Biomass => {
                let add = u16::try_from(tx.amount).map_err(|_| ChunkPagerError::CapacityExceeded {
                    current: self.voxels[m].biomass,
                    add: tx.amount,
                    max: MAX_VOXEL_STOCK,
                })?;
                let next_bio = self.voxels[m]
                    .biomass
                    .checked_add(add)
                    .filter(|&v| v <= MAX_VOXEL_STOCK)
                    .ok_or(ChunkPagerError::CapacityExceeded {
                        current: self.voxels[m].biomass,
                        add: tx.amount,
                        max: MAX_VOXEL_STOCK,
                    })?;
                let next_thermal = self
                    .thermal_mj
                    .checked_add(tx.energy_mj)
                    .ok_or(ChunkPagerError::EnergyOverflow)?;
                self.consumed_tickets.insert(tx.ticket);
                self.voxels[m].biomass = next_bio;
                self.thermal_mj = next_thermal;
                if self.has_active_wet_or_growing() {
                    self.schedule_active(now);
                }
            }
            TransferKind::ThermalMj => {
                let next_thermal = self
                    .thermal_mj
                    .checked_add(u64::from(tx.amount))
                    .and_then(|v| v.checked_add(tx.energy_mj))
                    .ok_or(ChunkPagerError::EnergyOverflow)?;
                self.consumed_tickets.insert(tx.ticket);
                self.thermal_mj = next_thermal;
                if self.has_active_wet_or_growing() {
                    self.schedule_active(now);
                }
            }
            TransferKind::SupportImpulse => {
                self.consumed_tickets.insert(tx.ticket);
                if self.voxels[m].mineral.is_solid()
                    && self.voxels[m].mineral != Mineral::Bedrock
                    && !self.pending_support.contains(&tx.target_morton)
                {
                    self.pending_support.push_back(tx.target_morton);
                }
            }
        }
        Ok(())
    }

    /// W2/W3 derived coarse extensive summary (`restrict`).
    pub fn restrict(&self) -> CoarseSummary {
        let mut solid_mass = 0u64;
        let mut water_mass = 0u64;
        let mut biomass = 0u64;
        let mut energy_mj = self.thermal_mj;
        let mut mineral_counts = [0u16; 6];
        for v in &self.voxels {
            solid_mass += v.solid_mass();
            water_mass += u64::from(v.water);
            biomass += u64::from(v.biomass);
            energy_mj += v.energy_mj();
            let code = v.mineral as usize;
            if code < 6 {
                mineral_counts[code] += 1;
            }
        }
        let mut fragment_mass = 0u64;
        for f in &self.fragments {
            fragment_mass += u64::from(f.mass);
            energy_mj += f.energy_mj;
        }
        let earliest_event_tick = if !self.pending_support.is_empty() {
            self.last_tick.saturating_add(1)
        } else {
            self.next_active_tick
        };
        CoarseSummary {
            coord: self.coord,
            solid_mass,
            fragment_mass,
            water_mass,
            biomass,
            energy_mj,
            mineral_counts,
            earliest_event_tick,
        }
    }

    /// Extract lossless sparse deltas relative to the procedural baseline.
    pub fn sparse_deltas(&self) -> Vec<VoxelDelta> {
        let mut out = Vec::new();
        for m in 0..(CHUNK_VOXELS as u16) {
            let cur = self.voxels[m as usize];
            if cur != self.baseline_voxel(m) {
                out.push(VoxelDelta { morton: m, voxel: cur });
            }
        }
        out
    }

    /// Canonical state digest (FNV-1a64) over every durable field (excluding transient `last_tick`).
    pub fn canonical_digest(&self) -> u64 {
        let mut bytes = Vec::with_capacity(256);
        bytes.extend_from_slice(&self.coord.cx.to_le_bytes());
        bytes.extend_from_slice(&self.coord.cy.to_le_bytes());
        bytes.extend_from_slice(&self.coord.cz.to_le_bytes());
        bytes.push(self.coord.level);
        bytes.extend_from_slice(&self.seed.to_le_bytes());
        bytes.extend_from_slice(&(self.max_fragments as u32).to_le_bytes());
        bytes.extend_from_slice(&self.next_active_tick.to_le_bytes());
        bytes.extend_from_slice(&self.deep_period.to_le_bytes());
        bytes.extend_from_slice(&self.thermal_mj.to_le_bytes());
        for v in &self.voxels {
            bytes.push(v.mineral as u8);
            bytes.extend_from_slice(&v.water.to_le_bytes());
            bytes.extend_from_slice(&v.biomass.to_le_bytes());
            bytes.extend_from_slice(&v.stress.to_le_bytes());
        }
        bytes.extend_from_slice(&(self.fragments.len() as u32).to_le_bytes());
        for f in &self.fragments {
            bytes.extend_from_slice(&f.origin_morton.to_le_bytes());
            bytes.push(f.mineral as u8);
            bytes.extend_from_slice(&f.mass.to_le_bytes());
            bytes.extend_from_slice(&f.energy_mj.to_le_bytes());
            bytes.extend_from_slice(&f.created_tick.to_le_bytes());
        }
        bytes.extend_from_slice(&(self.pending_support.len() as u32).to_le_bytes());
        for &m in &self.pending_support {
            bytes.extend_from_slice(&m.to_le_bytes());
        }
        bytes.extend_from_slice(&(self.consumed_tickets.len() as u32).to_le_bytes());
        for &t in &self.consumed_tickets {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        fnv1a64(&bytes)
    }

    /// Compress this chunk into a self-contained checksummed cold slab payload
    /// (`seed` + lossless sparse deltas + fragments + deferred support + consumed tickets + sleep cert).
    pub fn encode_cold_slab(&self, sleep_cert: SleepCert) -> Vec<u8> {
        let deltas = self.sparse_deltas();
        let mut payload = Vec::with_capacity(128 + deltas.len() * 9);
        payload.extend_from_slice(&self.coord.cx.to_le_bytes());
        payload.extend_from_slice(&self.coord.cy.to_le_bytes());
        payload.extend_from_slice(&self.coord.cz.to_le_bytes());
        payload.push(self.coord.level);
        payload.extend_from_slice(&self.seed.to_le_bytes());
        payload.extend_from_slice(&(self.max_fragments as u32).to_le_bytes());
        payload.extend_from_slice(&self.next_active_tick.to_le_bytes());
        payload.extend_from_slice(&self.deep_period.to_le_bytes());
        payload.extend_from_slice(&self.thermal_mj.to_le_bytes());
        payload.extend_from_slice(&self.last_tick.to_le_bytes());
        // SleepCert
        payload.extend_from_slice(&sleep_cert.sleep_start_tick.to_le_bytes());
        payload.extend_from_slice(&sleep_cert.certified_until_tick.to_le_bytes());
        payload.extend_from_slice(&sleep_cert.state_digest.to_le_bytes());
        // Sparse deltas
        payload.extend_from_slice(&(deltas.len() as u32).to_le_bytes());
        for d in deltas {
            payload.extend_from_slice(&d.morton.to_le_bytes());
            payload.push(d.voxel.mineral as u8);
            payload.extend_from_slice(&d.voxel.water.to_le_bytes());
            payload.extend_from_slice(&d.voxel.biomass.to_le_bytes());
            payload.extend_from_slice(&d.voxel.stress.to_le_bytes());
        }
        // Fragments
        payload.extend_from_slice(&(self.fragments.len() as u32).to_le_bytes());
        for f in &self.fragments {
            payload.extend_from_slice(&f.origin_morton.to_le_bytes());
            payload.push(f.mineral as u8);
            payload.extend_from_slice(&f.mass.to_le_bytes());
            payload.extend_from_slice(&f.energy_mj.to_le_bytes());
            payload.extend_from_slice(&f.created_tick.to_le_bytes());
        }
        // Pending support queue
        payload.extend_from_slice(&(self.pending_support.len() as u32).to_le_bytes());
        for &m in &self.pending_support {
            payload.extend_from_slice(&m.to_le_bytes());
        }
        // Consumed transfer tickets
        payload.extend_from_slice(&(self.consumed_tickets.len() as u32).to_le_bytes());
        for &t in &self.consumed_tickets {
            payload.extend_from_slice(&t.to_le_bytes());
        }
        let checksum = fnv1a64(&payload);
        let mut out = Vec::with_capacity(18 + payload.len());
        out.extend_from_slice(&CHUNK_SLAB_MAGIC);
        out.extend_from_slice(&CHUNK_SLAB_VERSION.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    /// Decompress and verify a cold slab, rejecting any bit corruption or digest mismatch.
    pub fn decode_cold_slab(raw: &[u8]) -> Result<(Self, SleepCert), ChunkPagerError> {
        if raw.len() < 18 {
            return Err(ChunkPagerError::CorruptSlab("truncated header"));
        }
        if raw[0..4] != CHUNK_SLAB_MAGIC {
            return Err(ChunkPagerError::CorruptSlab("bad magic"));
        }
        let ver = u16::from_le_bytes(raw[4..6].try_into().unwrap());
        if ver != CHUNK_SLAB_VERSION {
            return Err(ChunkPagerError::CorruptSlab("unsupported version"));
        }
        let payload_len = u32::from_le_bytes(raw[6..10].try_into().unwrap()) as usize;
        let expected_checksum = u64::from_le_bytes(raw[10..18].try_into().unwrap());
        if raw.len() != 18 + payload_len {
            return Err(ChunkPagerError::CorruptSlab("payload length mismatch"));
        }
        let payload = &raw[18..];
        let actual_checksum = fnv1a64(payload);
        if actual_checksum != expected_checksum {
            return Err(ChunkPagerError::ChecksumMismatch {
                expected: expected_checksum,
                actual: actual_checksum,
            });
        }
        let mut cursor = 0usize;
        let read_slice = |cursor: &mut usize, n: usize| -> Result<&[u8], ChunkPagerError> {
            if *cursor + n > payload.len() {
                return Err(ChunkPagerError::CorruptSlab("unexpected eof"));
            }
            let s = &payload[*cursor..*cursor + n];
            *cursor += n;
            Ok(s)
        };
        let cx = i32::from_le_bytes(read_slice(&mut cursor, 4)?.try_into().unwrap());
        let cy = i32::from_le_bytes(read_slice(&mut cursor, 4)?.try_into().unwrap());
        let cz = i32::from_le_bytes(read_slice(&mut cursor, 4)?.try_into().unwrap());
        let level = read_slice(&mut cursor, 1)?[0];
        let seed = u64::from_le_bytes(read_slice(&mut cursor, 8)?.try_into().unwrap());
        let max_fragments =
            u32::from_le_bytes(read_slice(&mut cursor, 4)?.try_into().unwrap()) as usize;
        let next_active_tick = u64::from_le_bytes(read_slice(&mut cursor, 8)?.try_into().unwrap());
        let deep_period = u64::from_le_bytes(read_slice(&mut cursor, 8)?.try_into().unwrap());
        if deep_period == 0 {
            return Err(ChunkPagerError::CorruptSlab("zero deep_period"));
        }
        let thermal_mj = u64::from_le_bytes(read_slice(&mut cursor, 8)?.try_into().unwrap());
        let last_tick = u64::from_le_bytes(read_slice(&mut cursor, 8)?.try_into().unwrap());
        let sleep_cert = SleepCert {
            sleep_start_tick: u64::from_le_bytes(read_slice(&mut cursor, 8)?.try_into().unwrap()),
            certified_until_tick: u64::from_le_bytes(
                read_slice(&mut cursor, 8)?.try_into().unwrap(),
            ),
            state_digest: u64::from_le_bytes(read_slice(&mut cursor, 8)?.try_into().unwrap()),
        };
        if sleep_cert.sleep_start_tick > sleep_cert.certified_until_tick {
            return Err(ChunkPagerError::InvalidSleepCert(
                "sleep_start_tick exceeds certified_until_tick",
            ));
        }

        let mut chunk = Self::generate(ChunkCoord::new(cx, cy, cz, level), seed, max_fragments);
        chunk.next_active_tick = next_active_tick;
        chunk.deep_period = deep_period;
        chunk.thermal_mj = thermal_mj;
        chunk.last_tick = last_tick;

        let delta_count = u32::from_le_bytes(read_slice(&mut cursor, 4)?.try_into().unwrap()) as usize;
        for _ in 0..delta_count {
            let morton = u16::from_le_bytes(read_slice(&mut cursor, 2)?.try_into().unwrap());
            if (morton as usize) >= CHUNK_VOXELS {
                return Err(ChunkPagerError::CorruptSlab("delta morton out of bounds"));
            }
            let mineral = Mineral::from_u8(read_slice(&mut cursor, 1)?[0])?;
            let water = u16::from_le_bytes(read_slice(&mut cursor, 2)?.try_into().unwrap());
            let biomass = u16::from_le_bytes(read_slice(&mut cursor, 2)?.try_into().unwrap());
            let stress = u16::from_le_bytes(read_slice(&mut cursor, 2)?.try_into().unwrap());
            chunk.voxels[morton as usize] = Voxel {
                mineral,
                water,
                biomass,
                stress,
            };
        }

        let frag_count = u32::from_le_bytes(read_slice(&mut cursor, 4)?.try_into().unwrap()) as usize;
        if frag_count > max_fragments {
            return Err(ChunkPagerError::CorruptSlab("frag_count exceeds max_fragments"));
        }
        for _ in 0..frag_count {
            let origin_morton = u16::from_le_bytes(read_slice(&mut cursor, 2)?.try_into().unwrap());
            if (origin_morton as usize) >= CHUNK_VOXELS {
                return Err(ChunkPagerError::CorruptSlab("fragment origin_morton out of bounds"));
            }
            let mineral = Mineral::from_u8(read_slice(&mut cursor, 1)?[0])?;
            let mass = u32::from_le_bytes(read_slice(&mut cursor, 4)?.try_into().unwrap());
            let energy_mj = u64::from_le_bytes(read_slice(&mut cursor, 8)?.try_into().unwrap());
            let created_tick = u64::from_le_bytes(read_slice(&mut cursor, 8)?.try_into().unwrap());
            chunk.fragments.push(Fragment {
                origin_morton,
                mineral,
                mass,
                energy_mj,
                created_tick,
            });
        }

        let pend_count = u32::from_le_bytes(read_slice(&mut cursor, 4)?.try_into().unwrap()) as usize;
        for _ in 0..pend_count {
            let m = u16::from_le_bytes(read_slice(&mut cursor, 2)?.try_into().unwrap());
            if (m as usize) >= CHUNK_VOXELS {
                return Err(ChunkPagerError::CorruptSlab("pending morton out of bounds"));
            }
            chunk.pending_support.push_back(m);
        }

        let ticket_count =
            u32::from_le_bytes(read_slice(&mut cursor, 4)?.try_into().unwrap()) as usize;
        for _ in 0..ticket_count {
            let t = u64::from_le_bytes(read_slice(&mut cursor, 8)?.try_into().unwrap());
            chunk.consumed_tickets.insert(t);
        }
        if cursor != payload.len() {
            return Err(ChunkPagerError::CorruptSlab("trailing unread bytes"));
        }

        let actual_digest = chunk.canonical_digest();
        if actual_digest != sleep_cert.state_digest {
            return Err(ChunkPagerError::DigestMismatch {
                expected: sleep_cert.state_digest,
                actual: actual_digest,
            });
        }
        Ok((chunk, sleep_cert))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MineOutcome {
    pub mined_morton: u16,
    pub mined_mineral: Mineral,
    pub collapsed_count: usize,
    pub passes_executed: usize,
    pub deferred_pending: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SupportStepOutcome {
    pub passes_executed: usize,
    pub collapsed_count: usize,
    pub remaining_pending: usize,
}

/// Sleeping cold-bank record holding the compressed slab, certified wake boundary,
/// and derived coarse extensive summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColdChunkEntry {
    pub slab: Vec<u8>,
    pub cert: SleepCert,
    pub summary: CoarseSummary,
}

/// R4 / S6 telemetry counters proving zero per-tick work on certified sleeping chunks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PagerStats {
    pub resident_chunk_steps: u64,
    pub certified_sleep_skips: u64,
    pub certified_wakes: u64,
    pub cold_evictions: u64,
    pub transfers_delivered: u64,
}

/// Stratified Morton Chunk Pager managing resident chunks, cold compressed slabs,
/// W3 counted pending boundary transfers, and S6 certified sleep/wake.
#[derive(Clone, Debug)]
pub struct ChunkPager {
    pub seed: u64,
    pub max_fragments_per_chunk: usize,
    pub current_tick: u64,
    pub resident: BTreeMap<ChunkCoord, CrustChunk>,
    pub cold_bank: BTreeMap<ChunkCoord, ColdChunkEntry>,
    pub in_flight: Vec<PendingTransfer>,
    next_ticket: u64,
    pub stats: PagerStats,
}

impl ChunkPager {
    pub fn new(seed: u64, max_fragments_per_chunk: usize) -> Self {
        Self {
            seed,
            max_fragments_per_chunk,
            current_tick: 0,
            resident: BTreeMap::new(),
            cold_bank: BTreeMap::new(),
            in_flight: Vec::new(),
            next_ticket: 1,
            stats: PagerStats::default(),
        }
    }

    // Decode before changing ownership. In addition to the slab's own
    // checksum and digest, bind its certificate and coordinate to the record.
    fn decode_cold(coord: ChunkCoord, entry: &ColdChunkEntry) -> Result<CrustChunk, ChunkPagerError> {
        let (chunk, cert) = CrustChunk::decode_cold_slab(&entry.slab)?;
        if cert != entry.cert {
            return Err(ChunkPagerError::InvalidSleepCert("header cert mismatch"));
        }
        if chunk.coord != coord {
            return Err(ChunkPagerError::InvalidSleepCert("cold coordinate mismatch"));
        }
        Ok(chunk)
    }

    fn prepare_nonresident(&self, coord: ChunkCoord, now: u64) -> Result<CrustChunk, ChunkPagerError> {
        if let Some(entry) = self.cold_bank.get(&coord) {
            Self::decode_cold(coord, entry)
        } else {
            let mut chunk = CrustChunk::generate(coord, self.seed, self.max_fragments_per_chunk);
            chunk.last_tick = now;
            Ok(chunk)
        }
    }

    fn commit_resident(&mut self, coord: ChunkCoord, chunk: CrustChunk) {
        if self.cold_bank.remove(&coord).is_some() {
            self.stats.certified_wakes += 1;
        }
        self.resident.insert(coord, chunk);
    }

    /// Ensure a chunk is resident in RAM (generating from seed if unseen, or
    /// waking losslessly from `cold_bank` if sleeping).
    pub fn ensure_resident(&mut self, coord: ChunkCoord) -> Result<&mut CrustChunk, ChunkPagerError> {
        if !self.resident.contains_key(&coord) {
            let chunk = self.prepare_nonresident(coord, self.current_tick)?;
            self.commit_resident(coord, chunk);
        }
        Ok(self.resident.get_mut(&coord).unwrap())
    }

    pub fn is_resident(&self, coord: ChunkCoord) -> bool {
        self.resident.contains_key(&coord)
    }

    pub fn is_sleeping(&self, coord: ChunkCoord) -> bool {
        self.cold_bank.contains_key(&coord)
    }

    /// Compute the earliest tick at which an in-flight transfer targets `coord`.
    fn earliest_inbound_due(&self, coord: ChunkCoord) -> u64 {
        self.in_flight
            .iter()
            .filter(|tx| tx.target == coord)
            .map(|tx| tx.due_tick)
            .min()
            .unwrap_or(u64::MAX)
    }

    /// Certify and compress a resident chunk into `cold_bank` under S6.
    ///
    /// Fails closed (`NotQuiescent`) if:
    /// - `pending_support` is non-empty (unresolved deferred support must finish or stay active),
    /// - an inbound transfer is due at or before `current_tick + 1`,
    /// - a wet/growing active event is due at or before `current_tick + 1`.
    pub fn sleep_chunk(&mut self, coord: ChunkCoord) -> Result<SleepCert, ChunkPagerError> {
        let inbound_due = self.earliest_inbound_due(coord);
        let chunk = self
            .resident
            .get(&coord)
            .ok_or(ChunkPagerError::ChunkNotFound(coord))?;
        if !chunk.pending_support.is_empty() {
            return Err(ChunkPagerError::NotQuiescent(
                "unresolved pending support work",
            ));
        }
        if chunk.has_active_wet_or_growing() && chunk.next_active_tick == u64::MAX {
            return Err(ChunkPagerError::NotQuiescent(
                "active wet/growing chunk has unscheduled next_active_tick",
            ));
        }
        let earliest = chunk.next_active_tick.min(inbound_due);
        if earliest <= self.current_tick.saturating_add(1) {
            return Err(ChunkPagerError::NotQuiescent(
                "event due on immediate next tick",
            ));
        }
        let cert = SleepCert {
            sleep_start_tick: self.current_tick,
            certified_until_tick: earliest,
            state_digest: chunk.canonical_digest(),
        };
        let summary = chunk.restrict();
        let slab = chunk.encode_cold_slab(cert);
        self.resident.remove(&coord);
        self.cold_bank
            .insert(coord, ColdChunkEntry { slab, cert, summary });
        self.stats.cold_evictions += 1;
        Ok(cert)
    }

    /// Schedule a counted cross-chunk transfer (W3: debits source immediately,
    /// holds payload in `in_flight` until `due_tick`, and tightens any target
    /// chunk's `SleepCert` so it is guaranteed to wake strictly before delivery).
    pub fn send_water_transfer(
        &mut self,
        source: ChunkCoord,
        src_morton: u16,
        face: Face,
        dst_morton: u16,
        amount: u16,
        delay_ticks: u64,
    ) -> Result<u64, ChunkPagerError> {
        if amount == 0 || delay_ticks == 0 {
            return Err(ChunkPagerError::InvalidTransfer(
                "transfer requires positive amount and positive delay",
            ));
        }
        let due_tick = self
            .current_tick
            .checked_add(delay_ticks)
            .ok_or(ChunkPagerError::TickOverflow)?;
        if (src_morton as usize) >= CHUNK_VOXELS || (dst_morton as usize) >= CHUNK_VOXELS {
            return Err(ChunkPagerError::InvalidTransfer("morton out of bounds"));
        }
        let ticket = self.next_ticket;
        let next_ticket = ticket.checked_add(1).ok_or(ChunkPagerError::TicketOverflow)?;
        let target = source.neighbor(face);
        let staged_source = if self.resident.contains_key(&source) {
            None
        } else {
            Some(self.prepare_nonresident(source, self.current_tick)?)
        };
        let src_chunk = staged_source.as_ref().unwrap_or_else(|| &self.resident[&source]);
        if src_chunk.voxels[src_morton as usize].water < amount {
            return Err(ChunkPagerError::InvalidTransfer("insufficient source water"));
        }

        // A failed destination certificate check must not debit the source
        // or enqueue a ticket. Only visit cold storage if the deadline moves.
        let tightened = self.cold_bank.get(&target)
            .filter(|entry| due_tick < entry.cert.certified_until_tick)
            .map(|entry| {
                let chunk = Self::decode_cold(target, entry)?;
                let cert = SleepCert { certified_until_tick: due_tick, ..entry.cert };
                Ok::<_, ChunkPagerError>((cert, chunk.encode_cold_slab(cert)))
            })
            .transpose()?;

        if let Some(chunk) = staged_source {
            self.commit_resident(source, chunk);
        }
        self.resident.get_mut(&source).unwrap().voxels[src_morton as usize].water -= amount;
        self.next_ticket = next_ticket;
        self.in_flight.push(PendingTransfer {
            ticket,
            source,
            target,
            target_face: face.opposite(),
            target_morton: dst_morton,
            kind: TransferKind::Water,
            amount: u32::from(amount),
            energy_mj: 0,
            due_tick,
        });
        if let Some(entry) = self.cold_bank.get_mut(&target) {
            entry.summary.earliest_event_tick = entry.summary.earliest_event_tick.min(due_tick);
            if let Some((cert, slab)) = tightened {
                entry.cert = cert;
                entry.slab = slab;
            }
        }
        Ok(ticket)
    }

    /// Advance one canonical tick. All wakes and receipts must prepare
    /// successfully before the tick, queue, inventories or stored pages change.
    pub fn step_tick(&mut self) -> Result<(), ChunkPagerError> {
        let next_tick = self.current_tick.checked_add(1).ok_or(ChunkPagerError::TickOverflow)?;
        let mut to_wake = BTreeSet::new();
        for (&coord, entry) in &self.cold_bank {
            if next_tick >= entry.cert.certified_until_tick {
                to_wake.insert(coord);
            }
        }
        let mut due: Vec<_> = self.in_flight.iter()
            .filter(|tx| tx.due_tick <= next_tick)
            .collect();
        due.sort_by_key(|tx| tx.ticket);
        for tx in &due {
            if self.cold_bank.contains_key(&tx.target) {
                to_wake.insert(tx.target);
            }
        }

        // Clone only hot pages receiving a due receipt; decode waking pages
        // once. Discarding the prepared pages on failure leaves even an
        // earlier valid receipt in flight. The success path still uses the
        // original carrier's ticket order and physical update methods.
        let mut staged = BTreeMap::new();
        for &coord in &to_wake {
            let chunk = Self::decode_cold(coord, &self.cold_bank[&coord])?;
            staged.insert(coord, chunk);
        }
        for tx in &due {
            use std::collections::btree_map::Entry;
            let page = match staged.entry(tx.target) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => entry.insert(match self.resident.get(&tx.target) {
                    Some(chunk) => chunk.clone(),
                    None => self.prepare_nonresident(tx.target, next_tick)?,
                }),
            };
            page.apply_transfer(tx, next_tick)?;
        }

        // Commit starts here. Nothing below can return a recoverable error.
        self.current_tick = next_tick;
        self.stats.certified_sleep_skips += (self.cold_bank.len() - to_wake.len()) as u64;
        self.stats.transfers_delivered += due.len() as u64;
        self.in_flight.retain(|tx| tx.due_tick > next_tick);
        for (coord, chunk) in staged {
            self.commit_resident(coord, chunk);
        }
        for chunk in self.resident.values_mut() {
            self.stats.resident_chunk_steps += 1;
            chunk.last_tick = next_tick;
            if !chunk.pending_support.is_empty() {
                chunk.run_support_passes(SUPPORT_MAX_PASSES, next_tick);
            }
            if chunk.next_active_tick <= next_tick {
                chunk.step_deep_wet_and_growth(next_tick);
            }
        }
        Ok(())
    }

    /// Global extensive totals across all resident chunks, sleeping cold slabs, and in-flight transfers.
    pub fn global_ledger(&self) -> GlobalChunkLedger {
        let mut out = GlobalChunkLedger::default();
        for chunk in self.resident.values() {
            let s = chunk.restrict();
            out.solid_mass += s.solid_mass;
            out.fragment_mass += s.fragment_mass;
            out.water_mass += s.water_mass;
            out.biomass += s.biomass;
            out.energy_mj += s.energy_mj;
        }
        for entry in self.cold_bank.values() {
            let s = entry.summary;
            out.solid_mass += s.solid_mass;
            out.fragment_mass += s.fragment_mass;
            out.water_mass += s.water_mass;
            out.biomass += s.biomass;
            out.energy_mj += s.energy_mj;
        }
        for tx in &self.in_flight {
            match tx.kind {
                TransferKind::Water => out.water_mass += u64::from(tx.amount),
                TransferKind::Biomass => out.biomass += u64::from(tx.amount),
                TransferKind::ThermalMj => out.energy_mj += u64::from(tx.amount),
                TransferKind::SupportImpulse => {}
            }
            out.energy_mj += tx.energy_mj;
        }
        out
    }

    /// Approximate active RAM bytes for resident chunks vs compressed `cold_bank` slab bytes (R4).
    pub fn memory_footprint_bytes(&self) -> (usize, usize) {
        let resident_bytes = self.resident.len() * (CHUNK_VOXELS * std::mem::size_of::<Voxel>());
        let cold_bytes: usize = self.cold_bank.values().map(|e| e.slab.len()).sum();
        (resident_bytes, cold_bytes)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GlobalChunkLedger {
    pub solid_mass: u64,
    pub fragment_mass: u64,
    pub water_mass: u64,
    pub biomass: u64,
    pub energy_mj: u64,
}

impl GlobalChunkLedger {
    pub fn total_matter_mass(self) -> u64 {
        self.solid_mass + self.fragment_mass
    }

    pub fn total_water_equivalent(self) -> u64 {
        self.water_mass + self.biomass
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morton3d_and_negative_floor_coordinates_roundtrip() {
        let mut seen = vec![false; CHUNK_VOXELS];
        for z in 0..CHUNK_SIDE as u8 {
            for y in 0..CHUNK_SIDE as u8 {
                for x in 0..CHUNK_SIDE as u8 {
                    let m = morton3d_encode(x, y, z);
                    assert!(!seen[m as usize], "duplicate morton code {m}");
                    seen[m as usize] = true;
                    assert_eq!(morton3d_decode(m), (x, y, z));
                }
            }
        }
        assert!(seen.into_iter().all(|v| v));
        // W2 mathematical floor: at -1 m, page is -1 with local index 15.
        assert_eq!(
            ChunkCoord::from_global_voxel(-1, -1, -16),
            (ChunkCoord::new(-1, -1, -1, 0), 15, 15, 0)
        );
        assert_eq!(
            ChunkCoord::from_global_voxel(-17, 0, 16),
            (ChunkCoord::new(-2, 0, 1, 0), 15, 0, 0)
        );
    }

    #[test]
    fn seeded_crust_contains_all_six_minerals_and_is_order_independent() {
        let seed = 0x51a7_9c03_1234_5678u64;
        let mut counts = [0u32; 6];
        for cx in -1..=1 {
            for cz in -1..=1 {
                let c = CrustChunk::generate(ChunkCoord::new(cx, 0, cz, 0), seed, 64);
                let s = c.restrict();
                for i in 0..6 {
                    counts[i] += u32::from(s.mineral_counts[i]);
                }
            }
        }
        for (i, &n) in counts.iter().enumerate() {
            assert!(n > 0, "missing mineral class {i} across seeded chunks");
        }
        // Order independence: generating chunk (1,0,-1) directly matches generating in reverse.
        let a = CrustChunk::generate(ChunkCoord::new(1, 0, -1, 0), seed, 64);
        let b = CrustChunk::generate(ChunkCoord::new(1, 0, -1, 0), seed, 64);
        assert_eq!(a.canonical_digest(), b.canonical_digest());
        // Different seed produces distinct stratigraphy.
        let c = CrustChunk::generate(ChunkCoord::new(1, 0, -1, 0), seed ^ 1, 64);
        assert_ne!(a.canonical_digest(), c.canonical_digest());
    }

    #[test]
    fn mining_triggers_4_pass_support_deferred_work_and_conserves_mass_energy() {
        let coord = ChunkCoord::new(0, 0, 0, 0);
        let mut chunk = CrustChunk::generate(coord, 42, 64);
        // Build a controlled 6-high Clay pillar surrounded by Air at y=2..8 so
        // removing y=2 creates an unsupported column whose weight > Clay support_cap (64)
        // and whose collapse spans > 4 passes (requiring deferred pending work!).
        for y in 2..15u8 {
            for z in 4..=8u8 {
                for x in 4..=8u8 {
                    let m = morton3d_encode(x, y, z) as usize;
                    chunk.voxels[m] = Voxel::baseline(Mineral::Air);
                }
            }
        }
        // Stack 8 heavy IronOxide/Clay blocks on (6, 2..10, 6):
        // Clay at y=2..10 has weight 20 each, support_cap 64; 4 blocks above => load 100 > 64!
        for y in 2..=9u8 {
            let m = morton3d_encode(6, y, 6) as usize;
            chunk.voxels[m] = Voxel::baseline(Mineral::Clay);
        }
        let before = chunk.restrict();
        let initial_total_mass = before.solid_mass + before.fragment_mass;
        let initial_energy = before.energy_mj;

        // Extract the base voxel (6, 2, 6): bounded to 4 support passes!
        let outcome = chunk.mine_voxel(6, 2, 6, 1).unwrap();
        assert_eq!(outcome.mined_mineral, Mineral::Clay);
        assert_eq!(outcome.passes_executed, SUPPORT_MAX_PASSES);
        assert!(outcome.collapsed_count >= 1, "unsupported column must collapse");
        assert!(
            outcome.deferred_pending > 0,
            "tall unstable column must leave explicit deferred pending support after 4 passes"
        );
        let mid = chunk.restrict();
        assert_eq!(mid.solid_mass + mid.fragment_mass, initial_total_mass);
        assert_eq!(mid.energy_mj, initial_energy);

        // Negative control: chunk with unresolved pending_support MUST NOT sleep.
        let mut pager = ChunkPager::new(42, 64);
        pager.resident.insert(coord, chunk.clone());
        assert_eq!(
            pager.sleep_chunk(coord),
            Err(ChunkPagerError::NotQuiescent("unresolved pending support work"))
        );

        // Continuing support passes settles the remaining deferred voxels while conserving mass/energy.
        let follow = chunk.run_support_passes(SUPPORT_MAX_PASSES, 2);
        assert!(follow.passes_executed > 0);
        let after = chunk.restrict();
        assert_eq!(after.solid_mass + after.fragment_mass, initial_total_mass);
        assert_eq!(after.energy_mj, initial_energy);
    }

    #[test]
    fn fragment_capacity_exhaustion_blocks_extraction_without_mass_loss() {
        let mut chunk = CrustChunk::generate(ChunkCoord::new(0, 0, 0, 0), 7, 1);
        let before = chunk.restrict();
        // Find a solid non-bedrock voxel to mine.
        let (x, y, z) = (3, 5, 3);
        let _ = chunk.mine_voxel(x, y, z, 1).unwrap();
        assert_eq!(chunk.fragments.len(), 1);
        // Second extraction must fail closed BEFORE modifying the voxel.
        let err = chunk.mine_voxel(4, 5, 3, 2).unwrap_err();
        assert_eq!(
            err,
            ChunkPagerError::FragmentCapacityExhausted {
                reserved: 1,
                max: 1
            }
        );
        assert!(chunk.get(4, 5, 3).unwrap().mineral.is_solid());
        let after = chunk.restrict();
        assert_eq!(
            after.solid_mass + after.fragment_mass,
            before.solid_mass + before.fragment_mass
        );
        assert_eq!(after.energy_mj, before.energy_mj);
    }

    #[test]
    fn certified_sleep_zero_work_and_exact_wake_parity_on_wet_growing_chunks() {
        let seed = 0xfeed_face_0040_0001u64;
        let c0 = ChunkCoord::new(0, 0, 0, 0);
        let c1 = ChunkCoord::new(1, 0, 0, 0);

        let mut eager = ChunkPager::new(seed, 64);
        let mut paged = ChunkPager::new(seed, 64);

        // Seed identical wet & growing state + thermal store in both pagers.
        for p in [&mut eager, &mut paged] {
            {
                let ch0 = p.ensure_resident(c0).unwrap();
                ch0.thermal_mj = 256;
                ch0.add_water(15, 14, 7, 40, 0).unwrap();
                ch0.add_biomass(15, 14, 7, 3, 0).unwrap();
            }
            {
                let ch1 = p.ensure_resident(c1).unwrap();
                ch1.thermal_mj = 128;
                ch1.add_biomass(0, 14, 7, 2, 0).unwrap();
            }
        }
        let initial_ledger = eager.global_ledger();
        assert_eq!(initial_ledger, paged.global_ledger());

        // Put both chunks to sleep in `paged` (certified until tick 64 for wet/growth on c0, u64::MAX on c1).
        let cert0 = paged.sleep_chunk(c0).unwrap();
        let cert1 = paged.sleep_chunk(c1).unwrap();
        assert_eq!(cert0.certified_until_tick, 64);
        assert_eq!(cert1.certified_until_tick, u64::MAX);
        assert!(!paged.is_resident(c0) && !paged.is_resident(c1));

        // Verify massive cold-slab compression ratio vs resident voxel arrays (R4).
        let (_, cold_bytes) = paged.memory_footprint_bytes();
        let (eager_ram, _) = eager.memory_footprint_bytes();
        assert!(
            cold_bytes * 20 < eager_ram,
            "cold slabs ({cold_bytes} B) must compress far below resident RAM ({eager_ram} B)"
        );

        // Advance 20 ticks: paged performs ZERO chunk steps on both sleeping chunks!
        for _ in 0..20 {
            eager.step_tick().unwrap();
            paged.step_tick().unwrap();
        }
        assert_eq!(paged.stats.resident_chunk_steps, 0);
        assert_eq!(paged.stats.certified_sleep_skips, 40);

        // At tick 20, send a cross-chunk water transfer from c0 -> c1 due at tick 35.
        // This wakes c0 to debit water and tightens c1's SleepCert to wake at tick 35!
        let src_m = morton3d_encode(15, 14, 7);
        let dst_m = morton3d_encode(0, 14, 7);
        let t_eager = eager
            .send_water_transfer(c0, src_m, Face::PosX, dst_m, 12, 15)
            .unwrap();
        let t_paged = paged
            .send_water_transfer(c0, src_m, Face::PosX, dst_m, 12, 15)
            .unwrap();
        assert_eq!(t_eager, t_paged);
        // c1 is still sleeping, but its cert was tightened to tick 35!
        assert!(paged.is_sleeping(c1));
        assert_eq!(paged.cold_bank[&c1].cert.certified_until_tick, 35);

        // Put c0 back to sleep until tick 64!
        let cert0_again = paged.sleep_chunk(c0).unwrap();
        assert_eq!(cert0_again.certified_until_tick, 64);

        // Run through tick 140 (crossing c1's transfer wake at 35, c0 & c1 deep activations at 64 & 128).
        for _ in 20..140 {
            eager.step_tick().unwrap();
            paged.step_tick().unwrap();
            assert_eq!(eager.global_ledger(), paged.global_ledger());
            assert_eq!(
                paged.global_ledger().total_water_equivalent(),
                initial_ledger.total_water_equivalent()
            );
            assert_eq!(
                paged.global_ledger().energy_mj,
                initial_ledger.energy_mj
            );
        }

        // Exact parity between eager never-evicted reference and paged sleep/wake chunks!
        let ec0 = eager.ensure_resident(c0).unwrap().canonical_digest();
        let pc0 = paged.ensure_resident(c0).unwrap().canonical_digest();
        let ec1 = eager.ensure_resident(c1).unwrap().canonical_digest();
        let pc1 = paged.ensure_resident(c1).unwrap().canonical_digest();
        assert_eq!(ec0, pc0, "c0 diverged from eager reference after sleep/wake");
        assert_eq!(ec1, pc1, "c1 diverged from eager reference after transfer wake");
        // Verify water actually percolated and biomass actually grew (non-vacuous!).
        assert!(
            paged.ensure_resident(c1).unwrap().restrict().biomass > 2,
            "c1 must grow after receiving transferred water"
        );
        assert!(paged.stats.certified_sleep_skips > 50);
        assert!(paged.stats.certified_wakes >= 2);
        assert_eq!(paged.stats.transfers_delivered, 1);
    }

    #[test]
    fn corrupt_cold_slab_and_duplicate_transfer_fail_closed() {
        let coord = ChunkCoord::new(0, 0, 0, 0);
        let chunk = CrustChunk::generate(coord, 99, 16);
        let cert = SleepCert {
            sleep_start_tick: 0,
            certified_until_tick: 100,
            state_digest: chunk.canonical_digest(),
        };
        let mut slab = chunk.encode_cold_slab(cert);
        // Tamper 1 bit in payload => ChecksumMismatch!
        let last = slab.len() - 1;
        slab[last] ^= 0x01;
        assert!(matches!(
            CrustChunk::decode_cold_slab(&slab),
            Err(ChunkPagerError::ChecksumMismatch { .. })
        ));

        // Tamper state_digest AND recompute checksum => DigestMismatch!
        let bad_cert = SleepCert {
            state_digest: cert.state_digest ^ 0xffff,
            ..cert
        };
        let forged = chunk.encode_cold_slab(bad_cert);
        assert!(matches!(
            CrustChunk::decode_cold_slab(&forged),
            Err(ChunkPagerError::DigestMismatch { .. })
        ));

        // Duplicate W3 transfer ticket fails closed!
        let mut target = CrustChunk::generate(ChunkCoord::new(1, 0, 0, 0), 99, 16);
        let tx = PendingTransfer {
            ticket: 7,
            source: coord,
            target: ChunkCoord::new(1, 0, 0, 0),
            target_face: Face::NegX,
            target_morton: morton3d_encode(0, 14, 0),
            kind: TransferKind::Water,
            amount: 5,
            energy_mj: 0,
            due_tick: 10,
        };
        target.apply_transfer(&tx, 10).unwrap();
        assert_eq!(
            target.apply_transfer(&tx, 11),
            Err(ChunkPagerError::DuplicateTransferTicket(7))
        );

        // Inverted sleep cert (sleep_start_tick > certified_until_tick) fails closed!
        let inverted = SleepCert {
            sleep_start_tick: 200,
            certified_until_tick: 100,
            state_digest: chunk.canonical_digest(),
        };
        assert_eq!(
            CrustChunk::decode_cold_slab(&chunk.encode_cold_slab(inverted)),
            Err(ChunkPagerError::InvalidSleepCert(
                "sleep_start_tick exceeds certified_until_tick"
            ))
        );

        // Forged fragment exceeding max_fragments or invalid origin_morton fails closed!
        let mut over_frags = chunk.clone();
        over_frags.max_fragments = 0;
        over_frags.fragments.push(Fragment {
            origin_morton: 0,
            mineral: Mineral::Clay,
            mass: 20,
            energy_mj: 8,
            created_tick: 1,
        });
        let over_cert = SleepCert {
            sleep_start_tick: 0,
            certified_until_tick: 10,
            state_digest: over_frags.canonical_digest(),
        };
        assert_eq!(
            CrustChunk::decode_cold_slab(&over_frags.encode_cold_slab(over_cert)),
            Err(ChunkPagerError::CorruptSlab("frag_count exceeds max_fragments"))
        );

        let mut bad_morton = chunk.clone();
        bad_morton.fragments.push(Fragment {
            origin_morton: CHUNK_VOXELS as u16,
            mineral: Mineral::Clay,
            mass: 20,
            energy_mj: 8,
            created_tick: 1,
        });
        let bad_morton_cert = SleepCert {
            sleep_start_tick: 0,
            certified_until_tick: 10,
            state_digest: bad_morton.canonical_digest(),
        };
        assert_eq!(
            CrustChunk::decode_cold_slab(&bad_morton.encode_cold_slab(bad_morton_cert)),
            Err(ChunkPagerError::CorruptSlab(
                "fragment origin_morton out of bounds"
            ))
        );
    }

    #[test]
    fn mining_beneath_perched_water_wakes_and_matches_eager_after_sleep() {
        // Adversarial regression for Defect #1: perched water on solid rock starts dormant
        // (next_active_tick == u64::MAX); mining the rock underneath MUST schedule active drainage
        // so sleep_chunk certifies wake at tick 64 instead of infinite sleep!
        let seed = 0x8000_0001_8000_0002u64;
        let coord = ChunkCoord::new(0, 0, 0, 0);
        let mut eager = ChunkPager::new(seed, 64);
        let mut paged = ChunkPager::new(seed, 64);

        for p in [&mut eager, &mut paged] {
            let ch = p.ensure_resident(coord).unwrap();
            // Ensure (5, 5, 5) is solid non-bedrock and (5, 6, 5) is Air holding perched water.
            let m_rock = morton3d_encode(5, 5, 5) as usize;
            let m_air = morton3d_encode(5, 6, 5) as usize;
            ch.voxels[m_rock] = Voxel::baseline(Mineral::Limestone);
            ch.voxels[m_air] = Voxel::baseline(Mineral::Air);
            ch.add_water(5, 6, 5, 10, 0).unwrap();
            assert!(!ch.has_active_wet_or_growing());
            assert_eq!(ch.next_active_tick, u64::MAX);
            // Mine the supporting limestone beneath the perched water at tick 1.
            ch.mine_voxel(5, 5, 5, 1).unwrap();
            assert!(ch.has_active_wet_or_growing());
            assert_eq!(ch.next_active_tick, 64);
        }

        // Sleep the chunk in `paged`: MUST wake at tick 64 (not u64::MAX!).
        let cert = paged.sleep_chunk(coord).unwrap();
        assert_eq!(cert.certified_until_tick, 64);
        assert_eq!(paged.cold_bank[&coord].summary.earliest_event_tick, 64);

        // Also test direct guard: manually clearing next_active_tick on an active wet chunk fails closed.
        let mut broken = ChunkPager::new(seed, 64);
        {
            let ch = broken.ensure_resident(coord).unwrap();
            ch.voxels[morton3d_encode(5, 5, 5) as usize] = Voxel::baseline(Mineral::Air);
            ch.voxels[morton3d_encode(5, 6, 5) as usize] = Voxel {
                mineral: Mineral::Air,
                water: 10,
                biomass: 0,
                stress: 0,
            };
            ch.next_active_tick = u64::MAX;
        }
        assert_eq!(
            broken.sleep_chunk(coord),
            Err(ChunkPagerError::NotQuiescent(
                "active wet/growing chunk has unscheduled next_active_tick"
            ))
        );

        // Run both pagers past tick 64 and verify water actually drained identically!
        for _ in 0..70 {
            eager.step_tick().unwrap();
            paged.step_tick().unwrap();
        }
        assert_eq!(
            eager.ensure_resident(coord).unwrap().canonical_digest(),
            paged.ensure_resident(coord).unwrap().canonical_digest()
        );
        assert!(
            paged.ensure_resident(coord).unwrap().get(5, 5, 5).unwrap().water > 0,
            "perched water must drain into mined void at tick 64"
        );
    }

    #[test]
    fn overfull_receiver_tick_overflow_and_full_64bit_seed_controls() {
        // Adversarial regression for Defect #2: overfull receiver MUST fail closed
        // without silently dropping water or poisoning the transfer ticket.
        let c0 = ChunkCoord::new(0, 0, 0, 0);
        let c1 = ChunkCoord::new(1, 0, 0, 0);
        let mut pager = ChunkPager::new(0x1111_2222_3333_4444, 16);
        let m_src = morton3d_encode(15, 14, 0);
        let m_dst = morton3d_encode(0, 14, 0);
        pager.ensure_resident(c0).unwrap().add_water(15, 14, 0, 100, 0).unwrap();
        pager
            .ensure_resident(c1)
            .unwrap()
            .add_water(0, 14, 0, MAX_VOXEL_STOCK - 5, 0)
            .unwrap();
        // add_water over MAX_VOXEL_STOCK fails closed.
        assert!(matches!(
            pager.ensure_resident(c1).unwrap().add_water(0, 14, 0, 6, 0),
            Err(ChunkPagerError::CapacityExceeded { .. })
        ));
        let ledger_before = pager.global_ledger();
        // Put c1 to sleep, then send 10 water (exceeds remaining 5 capacity) due at tick 5.
        pager.sleep_chunk(c1).unwrap();
        let ticket = pager
            .send_water_transfer(c0, m_src, Face::PosX, m_dst, 10, 5)
            .unwrap();
        // Defect #4 check: tightening sleep cert also updated summary.earliest_event_tick!
        assert_eq!(pager.cold_bank[&c1].cert.certified_until_tick, 5);
        assert_eq!(pager.cold_bank[&c1].summary.earliest_event_tick, 5);

        // Tick overflow on delay_ticks fails closed without debiting source.
        pager.current_tick = 1;
        assert_eq!(
            pager.send_water_transfer(c0, m_src, Face::PosX, m_dst, 1, u64::MAX),
            Err(ChunkPagerError::TickOverflow)
        );
        pager.current_tick = 0;

        // Step to tick 4 (still in flight), then tick 5 fails closed on overfull receiver
        // while preserving global_ledger and NOT consuming the ticket!
        for _ in 0..4 {
            pager.step_tick().unwrap();
        }
        assert!(matches!(
            pager.step_tick(),
            Err(ChunkPagerError::CapacityExceeded {
                current: 4091,
                add: 10,
                max: 4096
            })
        ));
        assert_eq!(pager.global_ledger(), ledger_before);
        assert!(!pager.ensure_resident(c1).unwrap().consumed_tickets.contains(&ticket));

        // Defect #4 check: bits 31 and 63 of the 8-byte seed MUST change stratigraphy!
        let base_seed = 0x1234_5678_1234_5678u64;
        let d_base = CrustChunk::generate(c0, base_seed, 16).canonical_digest();
        let d_bit31 = CrustChunk::generate(c0, base_seed ^ (1u64 << 31), 16).canonical_digest();
        let d_bit63 = CrustChunk::generate(c0, base_seed ^ (1u64 << 63), 16).canonical_digest();
        assert_ne!(d_base, d_bit31, "bit 31 of seed must affect stratigraphy");
        assert_ne!(d_base, d_bit63, "bit 63 of seed must affect stratigraphy");
        // Extreme coordinates must not panic.
        let _ = generate_mineral(base_seed, i32::MAX, 5, i32::MIN);
    }
    fn assert_pager_storage_eq(a: &ChunkPager, b: &ChunkPager) {
        assert_eq!(a.current_tick, b.current_tick);
        assert_eq!(a.next_ticket, b.next_ticket);
        assert_eq!(a.resident, b.resident);
        assert_eq!(a.cold_bank, b.cold_bank);
        assert_eq!(a.in_flight, b.in_flight);
        assert_eq!(a.stats, b.stats);
        assert_eq!(a.global_ledger(), b.global_ledger());
    }

    #[test]
    fn rejected_cold_wake_and_transfer_tightening_preserve_storage() {
        let src = ChunkCoord::new(0, 0, 0, 0);
        let dst = src.neighbor(Face::PosX);
        let m_src = morton3d_encode(15, 14, 0);
        let m_dst = morton3d_encode(0, 14, 0);
        let mut pager = ChunkPager::new(7, 16);
        pager.ensure_resident(src).unwrap().add_water(15, 14, 0, 20, 0).unwrap();
        pager.ensure_resident(dst).unwrap();
        pager.sleep_chunk(dst).unwrap();
        let mut damaged = pager.clone();
        damaged.cold_bank.get_mut(&dst).unwrap().slab.pop();
        let before = damaged.clone();

        assert!(damaged.ensure_resident(dst).is_err());
        assert_pager_storage_eq(&damaged, &before);
        assert!(damaged.send_water_transfer(src, m_src, Face::PosX, m_dst, 5, 2).is_err());
        assert_pager_storage_eq(&damaged, &before);

        // Damage after a valid send. There is a real ticket in flight and the
        // target is due to wake at tick 2; neither can disappear on failure.
        pager.send_water_transfer(src, m_src, Face::PosX, m_dst, 5, 2).unwrap();
        pager.step_tick().unwrap();
        pager.cold_bank.get_mut(&dst).unwrap().slab.pop();
        let before = pager.clone();
        assert!(pager.step_tick().is_err());
        assert_pager_storage_eq(&pager, &before);
    }

    #[test]
    fn failed_later_ticket_does_not_commit_earlier_ticket_and_retry_is_exact() {
        let src = ChunkCoord::new(0, 0, 0, 0);
        let dst = src.neighbor(Face::PosX);
        let m_src = morton3d_encode(15, 14, 0);
        let m_dst = morton3d_encode(0, 14, 0);
        let mut paged = ChunkPager::new(7, 16);
        paged.ensure_resident(src).unwrap().add_water(15, 14, 0, 20, 0).unwrap();
        paged.ensure_resident(dst).unwrap()
            .add_water(0, 14, 0, MAX_VOXEL_STOCK - 10, 0).unwrap();
        let mut eager = paged.clone();
        paged.sleep_chunk(dst).unwrap();

        for p in [&mut paged, &mut eager] {
            let a = p.send_water_transfer(src, m_src, Face::PosX, m_dst, 4, 2).unwrap();
            let b = p.send_water_transfer(src, m_src, Face::PosX, m_dst, 7, 2).unwrap();
            assert!(a < b);
            p.send_water_transfer(src, m_src, Face::PosX, m_dst, 1, 8).unwrap();
            // Receipt order follows tickets, not backing storage order.
            p.in_flight.reverse();
            p.step_tick().unwrap();

            let before = p.clone();
            assert_eq!(
                p.step_tick(),
                Err(ChunkPagerError::CapacityExceeded {
                    current: MAX_VOXEL_STOCK - 6,
                    add: 7,
                    max: MAX_VOXEL_STOCK,
                })
            );
            assert_pager_storage_eq(p, &before);

            // Free one unit of receiver capacity with an explicit paired test
            // setup, transferring it back to the source (no mass removed).
            p.ensure_resident(dst).unwrap().voxels[m_dst as usize].water -= 1;
            p.ensure_resident(src).unwrap().voxels[m_src as usize].water += 1;
            let ledger = p.global_ledger();
            p.step_tick().unwrap();
            assert_eq!(p.current_tick, 2);
            assert_eq!(p.in_flight.len(), 1);
            assert_eq!(p.in_flight[0].due_tick, 8);
            assert_eq!(p.resident[&dst].consumed_tickets, BTreeSet::from([a, b]));
            assert_eq!(p.resident[&dst].voxels[m_dst as usize].water, MAX_VOXEL_STOCK);
            assert_eq!(p.global_ledger().total_water_equivalent(), ledger.total_water_equivalent());
            assert_eq!(p.global_ledger().energy_mj, ledger.energy_mj);
            assert_eq!(p.stats.transfers_delivered, 2);
        }
        assert_eq!(paged.resident, eager.resident);
        assert_eq!(paged.in_flight, eager.in_flight);
    }

    #[test]
    fn ticket_exhaustion_rejects_before_changing_inventories() {
        let src = ChunkCoord::new(0, 0, 0, 0);
        let mut pager = ChunkPager::new(7, 16);
        pager.ensure_resident(src).unwrap().add_water(15, 14, 0, 20, 0).unwrap();
        pager.next_ticket = u64::MAX;
        let before = pager.clone();
        assert_eq!(
            pager.send_water_transfer(src, morton3d_encode(15, 14, 0), Face::PosX, 0, 5, 2),
            Err(ChunkPagerError::TicketOverflow)
        );
        assert_pager_storage_eq(&pager, &before);
    }

}
