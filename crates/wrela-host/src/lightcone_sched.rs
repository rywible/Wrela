//! Phase 44 (§7.3 / S6 / R3): Causal `LightCone` SRAM Bubbles & Lazy Causal-Cone Realization.
//!
//! Provides:
//! 1. `LightConeBubbleScheduler`: validates pairwise disjoint interior boxes,
//!    computes exact conservative backward halo margin `R + K * r`, enforces the
//!    R3 SRAM working-set budget (default 16,384 B per bubble), advances bubbles
//!    concurrently in isolated SRAM copies for `K` ticks, and commits ONLY valid
//!    interiors (preserving complement invariance bit-for-bit).
//! 2. `LazyCausalConeWorld`: chunked lazy realization with S6 quiescence certificates
//!    (`SleepCert`). Sleeping chunks skip work ONLY while their exact boundary halo
//!    and local forcing match their certified quiescent state; any boundary change
//!    or unexpected perturbation wakes the affected chunk BEFORE first possible
//!    causal influence (including transitive propagation across sleeping chunks).

use std::fmt;
use std::time::Instant;

/// 3D regular integer voxel grid with deterministic canonical layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grid3D<C> {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub cells: Vec<C>,
}

impl<C: Clone + Default> Grid3D<C> {
    pub fn new(nx: usize, ny: usize, nz: usize) -> Self {
        Self {
            nx,
            ny,
            nz,
            cells: vec![C::default(); nx * ny * nz],
        }
    }
}

impl<C: Copy> Grid3D<C> {
    #[inline]
    pub fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.ny + y) * self.nx + x
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize, z: usize) -> C {
        self.cells[self.idx(x, y, z)]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, z: usize, val: C) {
        let i = self.idx(x, y, z);
        self.cells[i] = val;
    }

    /// Clamped neighbor read (reflective zero-flux boundary at grid wall).
    #[inline]
    pub fn get_clamped(&self, x: isize, y: isize, z: isize) -> C {
        let cx = x.clamp(0, (self.nx - 1) as isize) as usize;
        let cy = y.clamp(0, (self.ny - 1) as isize) as usize;
        let cz = z.clamp(0, (self.nz - 1) as isize) as usize;
        self.get(cx, cy, cz)
    }
}

/// Deterministic local 3D stencil rule with declared finite propagation radius `r`.
pub trait SpatialRule3D: Sync {
    type Cell: Clone + Copy + Eq + Default + Send + Sync + fmt::Debug;

    /// Maximum Chebyshev (`L_inf`) read distance per tick `r`.
    fn stencil_radius(&self) -> usize;

    /// Byte size per cell for R3 SRAM working-set certification.
    fn cell_bytes(&self) -> usize {
        std::mem::size_of::<Self::Cell>()
    }

    /// Authoritative single-cell update reading ONLY cells within `stencil_radius`
    /// of `(x, y, z)` from the frozen snapshot `grid`.
    fn step_cell(
        &self,
        grid: &Grid3D<Self::Cell>,
        x: usize,
        y: usize,
        z: usize,
        tick: u64,
    ) -> Self::Cell;
}

/// Authoritative full dense lockstep single tick.
pub fn dense_step_3d<R: SpatialRule3D>(
    rule: &R,
    grid: &Grid3D<R::Cell>,
    tick: u64,
) -> Grid3D<R::Cell> {
    let mut next = Grid3D {
        nx: grid.nx,
        ny: grid.ny,
        nz: grid.nz,
        cells: vec![R::Cell::default(); grid.cells.len()],
    };
    for z in 0..grid.nz {
        for y in 0..grid.ny {
            for x in 0..grid.nx {
                next.set(x, y, z, rule.step_cell(grid, x, y, z, tick));
            }
        }
    }
    next
}

/// Authoritative full dense lockstep run for `steps` ticks starting at `start_tick`.
pub fn dense_run_3d<R: SpatialRule3D>(
    rule: &R,
    mut grid: Grid3D<R::Cell>,
    start_tick: u64,
    steps: usize,
) -> Grid3D<R::Cell> {
    for s in 0..steps {
        grid = dense_step_3d(rule, &grid, start_tick + s as u64);
    }
    grid
}

/// Half-open 3D box `[x0, x1) × [y0, y1) × [z0, z1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Box3D {
    pub x0: usize,
    pub x1: usize,
    pub y0: usize,
    pub y1: usize,
    pub z0: usize,
    pub z1: usize,
}

impl Box3D {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.x0 >= self.x1 || self.y0 >= self.y1 || self.z0 >= self.z1
    }

    #[inline]
    pub fn cell_count(&self) -> usize {
        if self.is_empty() {
            0
        } else {
            (self.x1 - self.x0) * (self.y1 - self.y0) * (self.z1 - self.z0)
        }
    }

    #[inline]
    pub fn overlaps(&self, other: &Box3D) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && self.x0 < other.x1
            && other.x0 < self.x1
            && self.y0 < other.y1
            && other.y0 < self.y1
            && self.z0 < other.z1
            && other.z0 < self.z1
    }

    #[inline]
    pub fn in_bounds(&self, nx: usize, ny: usize, nz: usize) -> bool {
        self.x0 <= self.x1 && self.x1 <= nx && self.y0 <= self.y1 && self.y1 <= ny && self.z0 <= self.z1 && self.z1 <= nz
    }

    /// Expand by conservative halo margin `m`, clamped to grid bounds.
    pub fn expand_clamped(&self, margin: usize, nx: usize, ny: usize, nz: usize) -> Box3D {
        Box3D {
            x0: self.x0.saturating_sub(margin),
            x1: self.x1.saturating_add(margin).min(nx),
            y0: self.y0.saturating_sub(margin),
            y1: self.y1.saturating_add(margin).min(ny),
            z0: self.z0.saturating_sub(margin),
            z1: self.z1.saturating_add(margin).min(nz),
        }
    }
}

/// Errors raised by `LightConeBubbleScheduler` (fail-closed on any uncertified bubble!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LightConeError {
    OutOfBounds {
        bubble: usize,
    },
    OverlappingBubbleInteriors {
        a: usize,
        b: usize,
    },
    SramBudgetExceeded {
        bubble: usize,
        required_bytes: usize,
        budget_bytes: usize,
    },
    UndersizedHalo {
        bubble: usize,
        provided_margin: usize,
        required_margin: usize,
    },
}

impl fmt::Display for LightConeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfBounds { bubble } => write!(f, "bubble {bubble} interior out of bounds"),
            Self::OverlappingBubbleInteriors { a, b } => {
                write!(f, "bubbles {a} and {b} have overlapping interiors")
            }
            Self::SramBudgetExceeded {
                bubble,
                required_bytes,
                budget_bytes,
            } => write!(
                f,
                "bubble {bubble} requires {required_bytes} B SRAM > budget {budget_bytes} B"
            ),
            Self::UndersizedHalo {
                bubble,
                provided_margin,
                required_margin,
            } => write!(
                f,
                "bubble {bubble} halo margin {provided_margin} < required {required_margin}"
            ),
        }
    }
}

impl std::error::Error for LightConeError {}

/// Configuration for `LightConeBubbleScheduler`.
#[derive(Clone, Debug)]
pub struct BubbleScheduleConfig {
    /// Steps `K` advanced locally inside each SRAM bubble before global sync.
    pub horizon_k: usize,
    /// Initial read radius `R` (halo margin = `R + K * r`).
    pub initial_read_radius: usize,
    /// R3 SRAM budget per bubble in bytes (double-buffered ping-pong working set).
    pub sram_budget_bytes: usize,
    /// Worker threads for concurrent bubble execution.
    pub num_threads: usize,
    /// Optional explicit halo override; rejected fail-closed if `< R + K * r`.
    pub explicit_halo_margin: Option<usize>,
}

impl Default for BubbleScheduleConfig {
    fn default() -> Self {
        Self {
            horizon_k: 4,
            initial_read_radius: 0,
            sram_budget_bytes: 16_384,
            num_threads: 4,
            explicit_halo_margin: None,
        }
    }
}

/// Honest resource and execution metrics for `LightCone` and `LazyCausalConeWorld`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LightConeMetrics {
    pub bubbles_executed: usize,
    pub total_cells_stepped: u64,
    pub total_cells_skipped_sleeping: u64,
    pub chunk_wakes: u64,
    pub halo_bytes_copied: u64,
    pub peak_bubble_sram_bytes: usize,
    pub wall_time_ns: u64,
}

/// Certified `LightCone` SRAM bubble scheduler (§7.3).
pub struct LightConeBubbleScheduler {
    pub config: BubbleScheduleConfig,
}

impl LightConeBubbleScheduler {
    pub fn new(config: BubbleScheduleConfig) -> Self {
        Self { config }
    }

    /// Advance each bubble `horizon_k` ticks in an isolated SRAM working copy
    /// and commit ONLY each bubble's certified interior into a clone of `base`.
    /// Every cell outside all bubbles retains its exact value from `base`
    /// (complement invariance).
    pub fn run_bubbles<R: SpatialRule3D>(
        &self,
        rule: &R,
        global_snapshot: &Grid3D<R::Cell>,
        base: &Grid3D<R::Cell>,
        interiors: &[Box3D],
        start_tick: u64,
    ) -> Result<(Grid3D<R::Cell>, LightConeMetrics), LightConeError> {
        let t0 = Instant::now();
        let required_margin = self
            .config
            .initial_read_radius
            .saturating_add(self.config.horizon_k.saturating_mul(rule.stencil_radius()));

        let margin = match self.config.explicit_halo_margin {
            Some(m) if m < required_margin => {
                return Err(LightConeError::UndersizedHalo {
                    bubble: 0,
                    provided_margin: m,
                    required_margin,
                });
            }
            Some(m) => m,
            None => required_margin,
        };

        // 1. Validate bounds, pairwise interior disjointness, and R3 SRAM budget.
        let mut halos = Vec::with_capacity(interiors.len());
        let mut peak_sram = 0usize;
        for (i, b) in interiors.iter().enumerate() {
            if !b.in_bounds(global_snapshot.nx, global_snapshot.ny, global_snapshot.nz) {
                return Err(LightConeError::OutOfBounds { bubble: i });
            }
            for (j, other) in interiors.iter().enumerate().skip(i + 1) {
                if b.overlaps(other) {
                    return Err(LightConeError::OverlappingBubbleInteriors { a: i, b: j });
                }
            }
            let halo = b.expand_clamped(
                margin,
                global_snapshot.nx,
                global_snapshot.ny,
                global_snapshot.nz,
            );
            // Double-buffered ping-pong SRAM working set: 2 * halo_cells * cell_bytes.
            let sram_bytes = halo.cell_count().saturating_mul(rule.cell_bytes()).saturating_mul(2);
            if sram_bytes > self.config.sram_budget_bytes {
                return Err(LightConeError::SramBudgetExceeded {
                    bubble: i,
                    required_bytes: sram_bytes,
                    budget_bytes: self.config.sram_budget_bytes,
                });
            }
            peak_sram = peak_sram.max(sram_bytes);
            halos.push(halo);
        }

        // 2. Run all bubbles concurrently in isolated SRAM buffers.
        let mut bubble_outputs: Vec<Option<(Grid3D<R::Cell>, u64, u64)>> =
            (0..interiors.len()).map(|_| None).collect();
        let workers = self.config.num_threads.min(interiors.len()).max(1);
        let chunk_sz = (interiors.len() + workers - 1) / workers;
        let k = self.config.horizon_k;

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for t in 0..workers {
                let lo = t * chunk_sz;
                let hi = ((t + 1) * chunk_sz).min(interiors.len());
                if lo >= hi {
                    continue;
                }
                let halos_slice = &halos[lo..hi];
                handles.push(s.spawn(move || {
                    let mut out_vec = Vec::with_capacity(hi - lo);
                    for &halo in halos_slice {
                        let lnx = halo.x1 - halo.x0;
                        let lny = halo.y1 - halo.y0;
                        let lnz = halo.z1 - halo.z0;
                        let mut local = Grid3D::<R::Cell>::new(lnx, lny, lnz);
                        for lz in 0..lnz {
                            for ly in 0..lny {
                                for lx in 0..lnx {
                                    let val = global_snapshot.get(
                                        halo.x0 + lx,
                                        halo.y0 + ly,
                                        halo.z0 + lz,
                                    );
                                    local.set(lx, ly, lz, val);
                                }
                            }
                        }
                        let halo_bytes = (local.cells.len() * rule.cell_bytes()) as u64;
                        let mut stepped = 0u64;
                        for step in 0..k {
                            local = dense_step_3d(rule, &local, start_tick + step as u64);
                            stepped += local.cells.len() as u64;
                        }
                        out_vec.push((local, stepped, halo_bytes));
                    }
                    (lo, out_vec)
                }));
            }
            for h in handles {
                let (lo, out_vec) = h.join().expect("lightcone bubble worker panicked");
                for (off, item) in out_vec.into_iter().enumerate() {
                    bubble_outputs[lo + off] = Some(item);
                }
            }
        });

        // 3. Commit ONLY each bubble's certified interior into `out` (complement untouched!).
        let mut out = base.clone();
        let mut metrics = LightConeMetrics {
            bubbles_executed: interiors.len(),
            peak_bubble_sram_bytes: peak_sram,
            ..Default::default()
        };

        for (i, (&interior, &halo)) in interiors.iter().zip(halos.iter()).enumerate() {
            let (local_out, stepped, halo_bytes) = bubble_outputs[i].take().unwrap();
            metrics.total_cells_stepped += stepped;
            metrics.halo_bytes_copied += halo_bytes;
            for z in interior.z0..interior.z1 {
                for y in interior.y0..interior.y1 {
                    for x in interior.x0..interior.x1 {
                        let val = local_out.get(x - halo.x0, y - halo.y0, z - halo.z0);
                        out.set(x, y, z, val);
                    }
                }
            }
        }

        metrics.wall_time_ns = t0.elapsed().as_nanos() as u64;
        Ok((out, metrics))
    }
}

/// Per-chunk S6 quiescence certificate storing the exact frozen boundary halo
/// that must remain unchanged for the chunk to stay safely asleep.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ChunkSleepCert<C> {
    /// Exact snapshot of the halo cells (outside the chunk interior, within stencil radius `r`)
    /// at the moment quiescence was verified.
    halo_cells: Vec<C>,
}

/// Chunked lazy causal-cone executor (§7.3 / S6) with exact dirty-halo wake propagation.
///
/// Only chunks certified locally quiescent AND whose exact external boundary halo
/// matches their `ChunkSleepCert` are skipped; any boundary perturbation or direct
/// edit immediately wakes the affected chunk BEFORE first possible causal influence!
pub struct LazyCausalConeWorld<C> {
    pub grid: Grid3D<C>,
    pub chunk_size: usize,
    pub cnx: usize,
    pub cny: usize,
    pub cnz: usize,
    pub tick: u64,
    sleep_certs: Vec<Option<ChunkSleepCert<C>>>,
    pub metrics: LightConeMetrics,
}

impl<C: Clone + Copy + Eq + Default + fmt::Debug> LazyCausalConeWorld<C> {
    pub fn new(grid: Grid3D<C>, chunk_size: usize) -> Self {
        assert!(chunk_size > 0, "chunk_size must be > 0");
        let cnx = (grid.nx + chunk_size - 1) / chunk_size;
        let cny = (grid.ny + chunk_size - 1) / chunk_size;
        let cnz = (grid.nz + chunk_size - 1) / chunk_size;
        let n_chunks = cnx * cny * cnz;
        Self {
            grid,
            chunk_size,
            cnx,
            cny,
            cnz,
            tick: 0,
            // Start all chunks awake until quiescence is proven on an actual step.
            sleep_certs: vec![None; n_chunks],
            metrics: LightConeMetrics::default(),
        }
    }

    #[inline]
    fn chunk_idx(&self, cx: usize, cy: usize, cz: usize) -> usize {
        (cz * self.cny + cy) * self.cnx + cx
    }

    fn chunk_box(&self, cx: usize, cy: usize, cz: usize) -> Box3D {
        Box3D {
            x0: cx * self.chunk_size,
            x1: ((cx + 1) * self.chunk_size).min(self.grid.nx),
            y0: cy * self.chunk_size,
            y1: ((cy + 1) * self.chunk_size).min(self.grid.ny),
            z0: cz * self.chunk_size,
            z1: ((cz + 1) * self.chunk_size).min(self.grid.nz),
        }
    }

    fn capture_halo(&self, b: Box3D, radius: usize) -> Vec<C> {
        let exp = b.expand_clamped(radius, self.grid.nx, self.grid.ny, self.grid.nz);
        let mut halo = Vec::new();
        for z in exp.z0..exp.z1 {
            for y in exp.y0..exp.y1 {
                for x in exp.x0..exp.x1 {
                    let inside = x >= b.x0 && x < b.x1 && y >= b.y0 && y < b.y1 && z >= b.z0 && z < b.z1;
                    if !inside {
                        halo.push(self.grid.get(x, y, z));
                    }
                }
            }
        }
        halo
    }

    /// Inject an external perturbation (e.g. unexpected visitor / rainfall) at `(x, y, z)`,
    /// immediately invalidating the containing chunk's sleep certificate.
    pub fn perturb(&mut self, x: usize, y: usize, z: usize, val: C) {
        self.grid.set(x, y, z, val);
        let cx = x / self.chunk_size;
        let cy = y / self.chunk_size;
        let cz = z / self.chunk_size;
        let ci = self.chunk_idx(cx, cy, cz);
        if self.sleep_certs[ci].take().is_some() {
            self.metrics.chunk_wakes += 1;
        }
    }

    /// Count currently sleeping chunks.
    pub fn sleeping_chunk_count(&self) -> usize {
        self.sleep_certs.iter().filter(|c| c.is_some()).count()
    }

    /// Advance one tick lazily with bit-exact parity against `dense_step_3d`.
    /// Note: requires a time-autonomous rule (or callers invalidate sleep certs on
    /// external clock-dependent forcing).
    pub fn step_lazy<R: SpatialRule3D<Cell = C>>(&mut self, rule: &R) {
        let t0 = Instant::now();
        let r = rule.stencil_radius();

        // Phase 1: Wake every sleeping chunk whose exact boundary halo changed!
        for cz in 0..self.cnz {
            for cy in 0..self.cny {
                for cx in 0..self.cnx {
                    let ci = self.chunk_idx(cx, cy, cz);
                    if let Some(cert) = &self.sleep_certs[ci] {
                        let b = self.chunk_box(cx, cy, cz);
                        let current_halo = self.capture_halo(b, r);
                        if current_halo != cert.halo_cells {
                            self.sleep_certs[ci] = None;
                            self.metrics.chunk_wakes += 1;
                        }
                    }
                }
            }
        }

        // Phase 2: Step ONLY awake chunks from frozen `self.grid`, leaving sleeping chunks intact.
        let mut next_grid = self.grid.clone();
        for cz in 0..self.cnz {
            for cy in 0..self.cny {
                for cx in 0..self.cnx {
                    let ci = self.chunk_idx(cx, cy, cz);
                    let b = self.chunk_box(cx, cy, cz);
                    if self.sleep_certs[ci].is_some() {
                        self.metrics.total_cells_skipped_sleeping += b.cell_count() as u64;
                        continue;
                    }
                    let mut changed = false;
                    for z in b.z0..b.z1 {
                        for y in b.y0..b.y1 {
                            for x in b.x0..b.x1 {
                                let old = self.grid.get(x, y, z);
                                let new_val = rule.step_cell(&self.grid, x, y, z, self.tick);
                                if new_val != old {
                                    changed = true;
                                }
                                next_grid.set(x, y, z, new_val);
                            }
                        }
                    }
                    self.metrics.total_cells_stepped += b.cell_count() as u64;
                    if !changed {
                        // Certify quiescence bound to the EXACT entering boundary halo!
                        let halo_cells = self.capture_halo(b, r);
                        self.sleep_certs[ci] = Some(ChunkSleepCert { halo_cells });
                    }
                }
            }
        }

        self.grid = next_grid;
        self.tick += 1;
        self.metrics.wall_time_ns += t0.elapsed().as_nanos() as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 3D conserved integer diffusion / wave rule (radius 1, 6-neighbor stencil).
    struct Diffuse3D;

    impl SpatialRule3D for Diffuse3D {
        type Cell = i32;

        fn stencil_radius(&self) -> usize {
            1
        }

        fn step_cell(
            &self,
            grid: &Grid3D<i32>,
            x: usize,
            y: usize,
            z: usize,
            _tick: u64,
        ) -> i32 {
            let ix = x as isize;
            let iy = y as isize;
            let iz = z as isize;
            let c = grid.get(x, y, z);
            let sum = grid.get_clamped(ix - 1, iy, iz)
                + grid.get_clamped(ix + 1, iy, iz)
                + grid.get_clamped(ix, iy - 1, iz)
                + grid.get_clamped(ix, iy + 1, iz)
                + grid.get_clamped(ix, iy, iz - 1)
                + grid.get_clamped(ix, iy, iz + 1);
            // Integer relaxation toward neighbor mean (fixed point when uniform).
            c + (sum - 6 * c) / 8
        }
    }

    #[test]
    fn lightcone_bubbles_bit_exact_against_dense_and_complement_invariant() {
        let mut g = Grid3D::<i32>::new(12, 8, 8);
        for z in 0..8 {
            for y in 0..8 {
                for x in 0..12 {
                    g.set(x, y, z, ((x * 7 + y * 13 + z * 19) % 256) as i32 * 4);
                }
            }
        }
        let rule = Diffuse3D;
        let k = 3;
        let dense = dense_run_3d(&rule, g.clone(), 0, k);

        // Partition entire grid into 3 disjoint bubbles along X.
        let bubbles = vec![
            Box3D { x0: 0, x1: 4, y0: 0, y1: 8, z0: 0, z1: 8 },
            Box3D { x0: 4, x1: 8, y0: 0, y1: 8, z0: 0, z1: 8 },
            Box3D { x0: 8, x1: 12, y0: 0, y1: 8, z0: 0, z1: 8 },
        ];
        let sched = LightConeBubbleScheduler::new(BubbleScheduleConfig {
            horizon_k: k,
            initial_read_radius: 0,
            sram_budget_bytes: 16_384,
            num_threads: 3,
            explicit_halo_margin: None,
        });
        let (out, metrics) = sched.run_bubbles(&rule, &g, &g, &bubbles, 0).unwrap();
        assert_eq!(out, dense);
        assert!(metrics.peak_bubble_sram_bytes <= 16_384);

        // Complement invariance: run ONLY bubble 0, confirm x >= 4 untouched!
        let (partial, _) = sched.run_bubbles(&rule, &g, &g, &bubbles[0..1], 0).unwrap();
        for z in 0..8 {
            for y in 0..8 {
                for x in 0..12 {
                    if x < 4 {
                        assert_eq!(partial.get(x, y, z), dense.get(x, y, z));
                    } else {
                        assert_eq!(partial.get(x, y, z), g.get(x, y, z));
                    }
                }
            }
        }
    }

    #[test]
    fn lightcone_rejects_overlap_oversized_sram_and_undersized_halo() {
        let g = Grid3D::<i32>::new(12, 8, 8);
        let rule = Diffuse3D;

        // 1. Overlapping interiors rejected.
        let sched = LightConeBubbleScheduler::new(BubbleScheduleConfig::default());
        let overlap = vec![
            Box3D { x0: 0, x1: 5, y0: 0, y1: 4, z0: 0, z1: 4 },
            Box3D { x0: 4, x1: 8, y0: 0, y1: 4, z0: 0, z1: 4 },
        ];
        assert!(matches!(
            sched.run_bubbles(&rule, &g, &g, &overlap, 0),
            Err(LightConeError::OverlappingBubbleInteriors { a: 0, b: 1 })
        ));

        // 2. Oversized SRAM rejected.
        let tight_sram = LightConeBubbleScheduler::new(BubbleScheduleConfig {
            horizon_k: 2,
            sram_budget_bytes: 64,
            ..Default::default()
        });
        let b = vec![Box3D { x0: 0, x1: 4, y0: 0, y1: 4, z0: 0, z1: 4 }];
        assert!(matches!(
            tight_sram.run_bubbles(&rule, &g, &g, &b, 0),
            Err(LightConeError::SramBudgetExceeded { .. })
        ));

        // 3. Undersized halo rejected fail-closed.
        let bad_halo = LightConeBubbleScheduler::new(BubbleScheduleConfig {
            horizon_k: 3,
            explicit_halo_margin: Some(1),
            ..Default::default()
        });
        assert!(matches!(
            bad_halo.run_bubbles(&rule, &g, &g, &b, 0),
            Err(LightConeError::UndersizedHalo {
                provided_margin: 1,
                required_margin: 3,
                ..
            })
        ));
    }

    #[test]
    fn lazy_causal_cone_transitive_wake_matches_eager_bit_exact() {
        let rule = Diffuse3D;
        // 16x4x4 uniform quiescent volume -> 4 chunks of 4x4x4 along X.
        let g0 = Grid3D::<i32>::new(16, 4, 4);
        let mut eager = g0.clone();
        let mut lazy = LazyCausalConeWorld::new(g0, 4);

        // Tick 0: all chunks prove quiescence and go to sleep.
        lazy.step_lazy(&rule);
        eager = dense_step_3d(&rule, &eager, 0);
        assert_eq!(lazy.grid, eager);
        assert_eq!(lazy.sleeping_chunk_count(), 4);

        // Tick 1..4: all 4 chunks stay asleep (100% skipped!).
        for t in 1..4 {
            lazy.step_lazy(&rule);
            eager = dense_step_3d(&rule, &eager, t);
            assert_eq!(lazy.grid, eager);
        }
        assert!(lazy.metrics.total_cells_skipped_sleeping >= 3 * 256);

        // Perturb chunk 0 at x=0 -> wave propagates across chunk 0 -> chunk 1 -> chunk 2 -> chunk 3!
        lazy.perturb(0, 2, 2, 100_000);
        eager.set(0, 2, 2, 100_000);
        for t in 4..40 {
            lazy.step_lazy(&rule);
            eager = dense_step_3d(&rule, &eager, t);
            assert_eq!(lazy.grid, eager, "lazy diverged from eager at tick {t}");
        }
        assert!(
            lazy.metrics.chunk_wakes >= 3,
            "wave must transitively wake downstream sleeping chunks"
        );
    }
}
