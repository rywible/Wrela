//! Offline tensor cross interpolation on a six-dimensional discrete chart.
//!
//! The host treats keys as six integers and responses as eight scalars.
//! Only an actual Wrela cartridge determines geometry, scattering and
//! channel meanings. Fitting uses floating point off the execution path.
//! No result from fitting authorizes skipping an exact sample.
use crate::oracle::{Operation, OracleWorker};
use crate::photogrammetry_ingest::IntegerSdfHull;
use crate::world::World;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use wrela_host::{WrelaHost, WrelaInstance};

pub const DIM: usize = 6;
pub const BINS: usize = 32;
pub const RANK: usize = 8;
pub const CORE_BYTES: usize = BINS * RANK * (1 + (DIM - 1) * RANK);
pub const WTT2_WORDS: usize = 2643;
pub const MAX_HOLO_SRAM_BYTES: usize = 16_384;
pub const PACKED_DOTS_PER_RAY: usize = 80;
pub const MAX_PACKED_DOTS_PER_RAY: usize = 96;
pub const BASE_WORKGROUP_SRAM_BYTES: usize = 9_776;
pub type Ray = [u8; DIM];
pub type Sample = [i32; RANK];
type Row = [f64; RANK];

pub fn encode(key: Ray) -> Result<u32, String> {
    if key.iter().any(|&n| n as usize >= BINS) {
        return Err("chart coordinate out of range".into());
    }
    Ok(key
        .iter()
        .rev()
        .fold(0u32, |word, &n| word << 5 | u32::from(n)))
}

pub trait OfflineOracle {
    fn sample(&mut self, key: Ray) -> Result<Sample, String>;
}

/// One compiled, state-resettable Wrela sampling program. Resetting the
/// entire initial state, including the local clock, prevents call-order
/// leakage into training. The input ring is drained on every call.
pub struct CompiledOracle {
    pub(crate) instance: WrelaInstance,
    pub(crate) initial: Vec<u8>,
    pub source_sha256: String,
    pub module_sha256: String,
    pub fuel: u64,
    pub calls: u64,
}

impl CompiledOracle {
    pub fn load(worker: &mut OracleWorker, path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let link = worker.link_file(path, &bytes).map_err(|e| e.to_string())?;
        if !link.accepted {
            return Err(link.metadata.to_string());
        }
        let src = link.artifact;
        let wasm = worker
            .request(Operation::Inspect, &src, "wasm")
            .map_err(|e| e.to_string())?;
        if !wasm.accepted {
            return Err(wasm.metadata.to_string());
        }
        let world = World::load_checked(worker, &src)?;
        let initial = world.state().to_vec();
        let host =
            WrelaHost::with_layout(world.manifest.layout().into()).map_err(|e| e.to_string())?;
        let instance =
            host.instantiate_cartridge(&wasm.artifact, &wasm.metadata, world.manifest)?;
        Ok(Self {
            instance,
            initial,
            source_sha256: format!("{:x}", Sha256::digest(&src)),
            module_sha256: format!("{:x}", Sha256::digest(&wasm.artifact)),
            fuel: 0,
            calls: 0,
        })
    }
}
impl OfflineOracle for CompiledOracle {
    fn sample(&mut self, key: Ray) -> Result<Sample, String> {
        let packet = encode(key)?.to_le_bytes();
        let vm = &mut self.instance;
        vm.state_mut().copy_from_slice(&self.initial);
        vm.input_mut().fill(0);
        if !vm.push_channel("query", &packet)? {
            return Err("query input queue full".into());
        }
        self.fuel += vm.step_v2(64_000_000)?;
        self.calls += 1;
        let mut result = [0; RANK];
        for (i, v) in result.iter_mut().enumerate() {
            *v = vm.read_field::<i32>(&format!("component{i}"), 0)?;
        }
        Ok(result)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Sweep {
    pub direction: &'static str,
    pub calls: usize,
    pub queries: usize,
    pub swaps: usize,
    pub effective_rank: Vec<usize>,
    pub peak_weight: f64,
}

/// Signed, per-core fixed-point tensor. Stored in mode, bin, incoming,
/// outgoing order. The first incoming dimension has length one.
#[derive(Clone)]
pub struct Fit {
    pub center: Sample,
    pub cores: Vec<i8>,
    pub shifts: [i8; DIM],
    pub sweeps: Vec<Sweep>,
    pub training: BTreeMap<Ray, Sample>,
}

#[derive(Clone, Copy, Default)]
struct Pivot {
    key: Ray,
    component: usize,
}

pub struct Cross<'a, O: OfflineOracle> {
    oracle: &'a mut O,
    // One multi-output evaluation can service up to eight matrix entries.
    cache: BTreeMap<Ray, Sample>,
    center: Sample,
    calls: usize,
    queries: usize,
    sweeps: Vec<Sweep>,
}

/// Right-multiply a thin matrix until the selected rows are the identity.
/// Complete pivoting determines the initial basis, then a row exchange
/// with |coefficient| > 1 increases the absolute volume by that factor.
/// On a rank-deficient slice carry the missing directions as selector
/// columns. They interpolate the original column space without noise.
struct Selection {
    rows: [usize; RANK],
    weights: Vec<Row>,
    effective: usize,
    swaps: usize,
    peak: f64,
}

fn exchange(matrix: &mut [Row], row: usize, col: usize) {
    let pivot = matrix[row];
    for x in matrix {
        let coeff = x[col] / pivot[col];
        for j in 0..RANK {
            x[j] -= coeff * pivot[j];
        }
        x[col] = coeff;
    }
}
fn maxvol(mut a: Vec<Row>) -> Result<Selection, String> {
    if a.len() < RANK || a.iter().flatten().any(|n| !n.is_finite()) {
        return Err("invalid maxvol matrix".into());
    }
    let mut rows = [usize::MAX; RANK];
    let mut effective = RANK;
    let scale = a.iter().flatten().fold(0f64, |v, x| v.max(x.abs()));
    for k in 0..RANK {
        let mut best = (-1f64, 0, k);
        for (i, row) in a.iter().enumerate() {
            if rows.contains(&i) {
                continue;
            }
            for (j, x) in row.iter().enumerate().skip(k) {
                if x.abs() > best.0 {
                    best = (x.abs(), i, j);
                }
            }
        }
        let (peak, i, j) = best;
        rows[k] = i;
        if peak <= 1e-12 * scale.max(1.) {
            effective = effective.min(k);
            for (r, row) in a.iter_mut().enumerate() {
                row[k] = if r == i { 1. } else { 0. };
            }
        } else {
            for row in &mut a {
                row.swap(k, j);
            }
        }
        exchange(&mut a, i, k);
    }
    for swaps in 0..=256 {
        let mut best = (0f64, 0, 0);
        for (i, row) in a.iter().enumerate() {
            for (j, x) in row.iter().enumerate() {
                if !x.is_finite() {
                    return Err("nonfinite pivot".into());
                }
                if x.abs() > best.0 {
                    best = (x.abs(), i, j);
                }
            }
        }
        let (peak, i, j) = best;
        if peak <= 1.01 {
            return Ok(Selection {
                rows,
                weights: a,
                swaps,
                peak,
                effective,
            });
        }
        if rows.contains(&i) {
            return Err("unstable maxvol basis".into());
        }
        rows[j] = i;
        exchange(&mut a, i, j);
    }
    Err("maxvol iteration budget exhausted".into())
}

fn quantize(values: &[Row]) -> Result<(i8, Vec<i8>), String> {
    let peak = values.iter().flatten().fold(0f64, |n, v| n.max(v.abs()));
    let shift = (-8i8..=12)
        .rev()
        .find(|s| peak * 2f64.powi(*s as i32) <= 127.499999)
        .ok_or("tensor range exceeds i8 scale")?;
    let gain = 2f64.powi(shift as i32);
    let mut bytes = Vec::with_capacity(values.len() * RANK);
    for x in values.iter().flatten() {
        let q = (x * gain).round();
        if !q.is_finite() || q.abs() > 127. {
            return Err("nonrepresentable tensor entry".into());
        }
        bytes.push(q as i8);
    }
    Ok((shift, bytes))
}

impl<'a, O: OfflineOracle> Cross<'a, O> {
    pub fn new(oracle: &'a mut O) -> Self {
        Self {
            oracle,
            cache: BTreeMap::new(),
            center: [0; RANK],
            calls: 0,
            queries: 0,
            sweeps: Vec::new(),
        }
    }

    /// Estimate a robust additive term from training calls only. Keeping
    /// the constant separate avoids spending interpolation capacity on
    /// the offset of a mostly stationary signal. All samples count.
    pub fn centered(mut self, seed: u32, count: usize) -> Result<Self, String> {
        if count == 0 || count > 32768 {
            return Err("invalid centering budget".into());
        }
        for i in 0..count {
            let mut hash = Sha256::new();
            hash.update(b"cross-calibration-v1");
            hash.update(seed.to_le_bytes());
            hash.update((i as u32).to_le_bytes());
            let h = hash.finalize();
            let key = std::array::from_fn(|j| h[j] & 31);
            if !self.cache.contains_key(&key) {
                self.cache.insert(key, self.oracle.sample(key)?);
                self.calls += 1;
            }
        }
        self.center = std::array::from_fn(|i| {
            let mut x: Vec<_> = self.cache.values().map(|sample| sample[i]).collect();
            x.sort_unstable();
            x[(x.len() - 1) / 2]
        });
        self.queries = count;
        self.sweeps.push(Sweep {
            direction: "centering",
            calls: self.calls,
            queries: count,
            swaps: 0,
            effective_rank: vec![],
            peak_weight: 0.,
        });
        Ok(self)
    }

    fn entry(&mut self, p: Pivot, k: usize, q: Pivot) -> Result<f64, String> {
        let mut key = p.key;
        key[k..].copy_from_slice(&q.key[k..]);
        self.queries += 1;
        if let Some(value) = self.cache.get(&key) {
            return Ok(f64::from(value[q.component]) - f64::from(self.center[q.component]));
        }
        let v = self.oracle.sample(key)?;
        self.cache.insert(key, v);
        self.calls += 1;
        Ok(f64::from(v[q.component]) - f64::from(self.center[q.component]))
    }
    /// x-major scan of a 32-way axis. A core slice is one contiguous
    /// block of 8x8 signed numbers (one 1x8 block for the first axis).
    fn extend(pivots: &[Pivot], axis: usize) -> Vec<Pivot> {
        let mut out = Vec::with_capacity(BINS * pivots.len());
        for slot in 0..BINS as u8 {
            for mut p in pivots.iter().copied() {
                p.key[axis] = slot;
                out.push(p);
            }
        }
        out
    }
    /// Forward sweep replaces a nested set of prefixes. The backward
    /// sweep does the same on suffixes, including the output coordinate.
    /// The final output axis is not a seventh sampled ray coordinate.
    pub fn fit(mut self, cycles: usize, seed: u32) -> Result<Fit, String> {
        if cycles > 32 {
            return Err("excessive cross sweep count".into());
        }
        let mut left: [Vec<Pivot>; DIM + 1] = std::array::from_fn(|_| Vec::new());
        let mut right: [[Pivot; RANK]; DIM + 1] = [[Pivot::default(); RANK]; DIM + 1];
        left[0].push(Pivot::default());
        for j in 0..RANK {
            right[DIM][j].component = j;
        }
        let mut nonce = seed;
        for k in (1..DIM).rev() {
            for j in 0..RANK {
                nonce = nonce.wrapping_mul(1664525).wrapping_add(1013904223);
                let mut q = right[k + 1][j];
                q.key[k] = (nonce >> 27) as u8;
                right[k][j] = q;
            }
        }
        let mut cores = Vec::with_capacity(CORE_BYTES);
        let mut shifts = [0; DIM];
        for s in 0..=2 * cycles {
            let forward = s % 2 == 0;
            let (start, requests) = (self.calls, self.queries);
            let mut record = Sweep {
                direction: if forward { "prefix" } else { "suffix" },
                calls: 0,
                queries: 0,
                swaps: 0,
                effective_rank: Vec::new(),
                peak_weight: 0.0,
            };
            for offset in 0..DIM {
                let k = if forward { offset } else { DIM - 1 - offset };
                if !forward && k == 0 {
                    break;
                }
                let candidates = Self::extend(if forward { &left[k] } else { &right[k + 1] }, k);
                let mut a = Vec::with_capacity(candidates.len());
                for &pivot in &candidates {
                    let mut row = [0.; RANK];
                    for (j, value) in row.iter_mut().enumerate() {
                        *value = if forward {
                            self.entry(pivot, k + 1, right[k + 1][j])?
                        } else {
                            self.entry(left[k][j], k, pivot)?
                        };
                    }
                    a.push(row);
                }
                let core = if forward && k == DIM - 1 {
                    a
                } else {
                    let result = maxvol(a)?;
                    let chosen = result.rows.map(|r| candidates[r]);
                    if forward {
                        left[k + 1] = chosen.to_vec();
                    } else {
                        right[k] = chosen;
                    }
                    record.effective_rank.push(result.effective);
                    record.peak_weight = record.peak_weight.max(result.peak);
                    record.swaps += result.swaps;
                    result.weights
                };
                if s == 2 * cycles {
                    let (q, bytes) = quantize(&core)?;
                    shifts[k] = q;
                    cores.extend(bytes);
                }
            }
            record.calls = self.calls - start;
            record.queries = self.queries - requests;
            self.sweeps.push(record);
        }
        if cores.len() != CORE_BYTES || self.calls != self.cache.len() {
            return Err("incomplete tensor fit".into());
        }
        Ok(Fit {
            center: self.center,
            cores,
            shifts,
            sweeps: self.sweeps,
            training: self.cache,
        })
    }
}

/// Exact integer rounding matching `OpticalTT__rounded` in `cartridges/std/optical_tt.Wrela`:
/// round nearest, ties away from zero, for shift `q` in `[-8, 20]`.
#[inline]
pub fn optical_tt_rounded(total: i32, q: i32) -> i32 {
    let bits = q.clamp(1, 20);
    let mag = total.unsigned_abs() as u64;
    let amount = if q > 0 {
        ((mag + (1u64 << (bits - 1))) >> bits) as i32
    } else {
        (mag << (0 - q).clamp(0, 8)) as i32
    };
    if total < 0 {
        -amount
    } else {
        amount
    }
}

/// Exact integer contraction matching `cartridges/std/optical_tt.Wrela` (6 fractional bits,
/// `clamp(..., -1048575, 1048575)` per core, 80 packed dot operations for `DIM=6, RANK=8`).
pub fn eval_optical_tt_int(fit: &Fit, key: Ray) -> Result<Sample, String> {
    if fit.cores.len() != CORE_BYTES {
        return Err("malformed OpticalTT core byte length".into());
    }
    if fit.shifts.iter().any(|&q| !(-2..=12).contains(&q)) {
        return Err("OpticalTT shift outside certified [-2, 12] range".into());
    }
    if key.iter().any(|&n| usize::from(n) >= BINS) {
        return Err("ray coordinate out of [0, 31] range".into());
    }
    let mut state = [0i32; RANK];
    for j in 0..RANK {
        let coeff = i32::from(fit.cores[usize::from(key[0]) * RANK + j]);
        state[j] = optical_tt_rounded(64 * coeff, i32::from(fit.shifts[0]));
    }
    let mut start = BINS * RANK;
    for k in 1..DIM {
        let q = i32::from(fit.shifts[k]);
        let bin = usize::from(key[k]);
        let mut next = [0i32; RANK];
        for j in 0..RANK {
            let mut sum = 0i32;
            for i in 0..RANK {
                let idx = start + (bin * RANK + i) * RANK + j;
                sum += state[i] * i32::from(fit.cores[idx]);
            }
            next[j] = optical_tt_rounded(sum, q).clamp(-1_048_575, 1_048_575);
        }
        state = next;
        start += BINS * RANK * RANK;
    }
    Ok(std::array::from_fn(|j| {
        fit.center[j] + optical_tt_rounded(state[j], 6)
    }))
}

/// Sparse `DefectM` residual entry for a ray where `OpticalTT` alone exceeds `max_lsb`
/// but stays within bounded signed-byte correction.
#[derive(Debug, Clone, Serialize)]
pub struct DefectEntry {
    pub key: Ray,
    pub delta: [i8; RANK],
}

/// Certified `OpticalMera` asset bundle with honest byte & fallback accounting (Phase 42 §5.2.1).
/// Never certifies an unproved cell: any ray outside `certified_keys` executes exact fallback.
#[derive(Debug, Clone, Serialize)]
pub struct OpticalMeraBundle {
    pub core_bytes: usize,
    pub residual_bytes: usize,
    pub cert_bytes: usize,
    pub total_bytes: usize,
    pub max_certified_lsb: i32,
    pub certified_count: usize,
    pub fallback_count: usize,
    pub eval_total: usize,
    pub refinement_steps: usize,
    pub defects: BTreeMap<Ray, [i8; RANK]>,
    pub shifts: [i8; DIM],
    pub bundle_sha256: String,
}

impl Fit {
    /// Integer straight-through `ParAD` (`ADMode.offlineDistill`) refinement of the terminal
    /// core `G_6` on training rays, selecting checkpoints strictly on disjoint validation rays.
    pub fn refine_integer_ste(
        &mut self,
        train_rays: &[(Ray, Sample)],
        val_rays: &[(Ray, Sample)],
        steps: usize,
    ) -> Result<(i64, i64), String> {
        if train_rays.is_empty() || val_rays.is_empty() {
            return Err("train and validation sets must be non-empty".into());
        }
        let score = |fit: &Fit, rays: &[(Ray, Sample)]| -> Result<i64, String> {
            let mut err = 0i64;
            for &(k, target) in rays {
                let pred = eval_optical_tt_int(fit, k)?;
                for j in 0..RANK {
                    err += i64::from((target[j] - pred[j]).abs());
                }
            }
            Ok(err)
        };
        let initial_val = score(self, val_rays)?;
        let mut best_val = initial_val;
        let mut best_cores = self.cores.clone();
        let last_start = BINS * RANK + (DIM - 2) * BINS * RANK * RANK;
        let q_last = i32::from(self.shifts[DIM - 1]);

        for _step in 0..steps {
            let mut grad = vec![0i64; BINS * RANK * RANK];
            for &(key, target) in train_rays {
                // Forward through cores 0..DIM-1 to get incoming activation `h` into core DIM-1.
                let mut h = [0i32; RANK];
                for j in 0..RANK {
                    h[j] = optical_tt_rounded(
                        64 * i32::from(self.cores[usize::from(key[0]) * RANK + j]),
                        i32::from(self.shifts[0]),
                    );
                }
                let mut start = BINS * RANK;
                for k in 1..DIM - 1 {
                    let q = i32::from(self.shifts[k]);
                    let bin = usize::from(key[k]);
                    let mut next = [0i32; RANK];
                    for j in 0..RANK {
                        let mut sum = 0i32;
                        for i in 0..RANK {
                            sum += h[i] * i32::from(self.cores[start + (bin * RANK + i) * RANK + j]);
                        }
                        next[j] = optical_tt_rounded(sum, q).clamp(-1_048_575, 1_048_575);
                    }
                    h = next;
                    start += BINS * RANK * RANK;
                }
                let bin = usize::from(key[DIM - 1]);
                for j in 0..RANK {
                    let mut sum = 0i32;
                    for i in 0..RANK {
                        sum += h[i] * i32::from(self.cores[last_start + (bin * RANK + i) * RANK + j]);
                    }
                    let pred = self.center[j] + optical_tt_rounded(optical_tt_rounded(sum, q_last).clamp(-1_048_575, 1_048_575), 6);
                    let diff = target[j] - pred;
                    if diff != 0 {
                        let sgn = diff.signum() as i64;
                        for i in 0..RANK {
                            if h[i] != 0 {
                                grad[(bin * RANK + i) * RANK + j] += sgn * i64::from(h[i].signum());
                            }
                        }
                    }
                }
            }
            let mut changed = false;
            for idx in 0..grad.len() {
                if grad[idx] != 0 {
                    let cur = i32::from(self.cores[last_start + idx]);
                    let next = (cur + grad[idx].signum() as i32).clamp(-127, 127) as i8;
                    if next != self.cores[last_start + idx] {
                        self.cores[last_start + idx] = next;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
            let val_now = score(self, val_rays)?;
            if val_now <= best_val {
                best_val = val_now;
                best_cores = self.cores.clone();
            }
        }
        self.cores = best_cores;
        Ok((initial_val, best_val))
    }

    /// Build a certified `OpticalMeraBundle` over an untouched evaluation set.
    /// Any ray exceeding `max_lsb` after optional bounded `DefectM` residual is left
    /// explicitly uncertified (`fallback_count += 1`) and must execute exact reference.
    pub fn certify_bundle(
        &self,
        eval_rays: &[(Ray, Sample)],
        max_lsb: i32,
        refinement_steps: usize,
    ) -> Result<OpticalMeraBundle, String> {
        if max_lsb < 0 {
            return Err("max_lsb must be nonnegative".into());
        }
        let mut defects = BTreeMap::new();
        let mut certified_count = 0usize;
        let mut fallback_count = 0usize;

        for &(key, target) in eval_rays {
            let pred = eval_optical_tt_int(self, key)?;
            let max_err = (0..RANK)
                .map(|j| (target[j] - pred[j]).abs())
                .max()
                .unwrap_or(0);
            if max_err <= max_lsb {
                certified_count += 1;
            } else if max_err <= 127 {
                let delta = std::array::from_fn(|j| (target[j] - pred[j]).clamp(-127, 127) as i8);
                let after_err = (0..RANK)
                    .map(|j| (target[j] - (pred[j] + i32::from(delta[j]))).abs())
                    .max()
                    .unwrap_or(0);
                if after_err <= max_lsb {
                    defects.insert(key, delta);
                    certified_count += 1;
                } else {
                    fallback_count += 1;
                }
            } else {
                // Uncertified cell: NEVER fake coverage; mark explicit exact fallback.
                fallback_count += 1;
            }
        }

        let core_bytes = self.cores.len();
        let residual_bytes = defects.len() * (DIM + RANK);
        let cert_bytes = eval_rays.len().div_ceil(8) + DIM;
        let total_bytes = core_bytes + residual_bytes + cert_bytes;
        let mut hasher = Sha256::new();
        hasher.update(b"optical-mera-cert-v1");
        hasher.update(self.cores.iter().map(|&b| b as u8).collect::<Vec<_>>());
        hasher.update(self.shifts.map(|q| q as u8));
        hasher.update((certified_count as u64).to_le_bytes());
        hasher.update((fallback_count as u64).to_le_bytes());
        Ok(OpticalMeraBundle {
            core_bytes,
            residual_bytes,
            cert_bytes,
            total_bytes,
            max_certified_lsb: max_lsb,
            certified_count,
            fallback_count,
            eval_total: eval_rays.len(),
            refinement_steps,
            defects,
            shifts: self.shifts,
            bundle_sha256: format!("{:x}", hasher.finalize()),
        })
    }
}

// ============================================================================
// Phase 42 §5.2 — 6D Plücker Chart, 3-Scale `OpticalMera` Distillation & Export
// ============================================================================

/// Pure-integer 6D Plücker ray & light parameterization matching `std/branch.Wrela`
/// and the locked `#199` / `#200` Northlight interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PluckerRay6D {
    pub origin_xy: [i32; 2],
    pub view_dir: [i32; 3],
    pub moment: [i64; 3],
    pub light_dir: [i32; 3],
}

/// Map a 6D discrete chart coordinate `key in [0, 31]^6` to its exact integer Plücker
/// origin `(u, v, 0)`, direction `d = (sx, sy, 512)`, Plücker moment `m = o × d`, and
/// light direction `(lx, ly, -512)`.
pub fn plucker_ray_from_key(key: Ray) -> Result<PluckerRay6D, String> {
    if key.iter().any(|&b| usize::from(b) >= BINS) {
        return Err("6D Plücker coordinate out of [0, 31]".into());
    }
    let u = (i32::from(key[0]) * 2 - 31) * 8;
    let v = (i32::from(key[1]) * 2 - 31) * 8;
    let sx = (i32::from(key[2]) * 2 - 31) * 12;
    let sy = (i32::from(key[3]) * 2 - 31) * 12;
    let lx = (i32::from(key[4]) * 2 - 31) * 20;
    let ly = (i32::from(key[5]) * 2 - 31) * 20;
    let o = [i64::from(u), i64::from(v), 0i64];
    let d = [i64::from(sx), i64::from(sy), 512i64];
    let moment = [
        o[1] * d[2] - o[2] * d[1],
        o[2] * d[0] - o[0] * d[2],
        o[0] * d[1] - o[1] * d[0],
    ];
    Ok(PluckerRay6D {
        origin_xy: [u, v],
        view_dir: [sx, sy, 512],
        moment,
        light_dir: [lx, ly, -512],
    })
}

/// Asset family tag exported into Wrela `OpticalMera` asset modules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum HoloAssetKind {
    Photogrammetry3D = 1,
    Botanical200k = 2,
}

/// Configuration for 3-scale `OpticalMera` distillation + certification.
#[derive(Debug, Clone, Serialize)]
pub struct OpticalMeraConfig {
    pub asset_name: String,
    pub module_name: String,
    pub kind: HoloAssetKind,
    pub primitive_count: usize,
    pub seed: u32,
    pub center_samples: usize,
    pub cross_cycles: usize,
    /// Disjoint dense training ray budget for 6-core QR-canonicalized TT-ALS (`0` falls back to TT-Cross only).
    pub als_train_count: usize,
    /// Number of full backward+forward TT-ALS sweeps over all 6 cores.
    pub als_sweeps: usize,
    /// Relative Tikhonov ridge regularization for SPD Cholesky core solves.
    pub als_ridge: f64,
    /// Number of deterministic TT-ALS restarts selected strictly on disjoint `ste_val`.
    pub als_restarts: usize,
    /// When true, auto-detects the object's active `(u, v)` bounding box from the first 25%
    /// uniform `als_train` rays and samples the remaining 75% uniformly inside that box
    /// (zero hit/miss bias inside active bins, 3x-4x richer hit density per angular bin).
    pub als_focus_active_box: bool,
    pub ste_train_count: usize,
    pub ste_val_count: usize,
    /// Disjoint finite certification domain where `OpticalTT` + bounded `DefectM` may be certified.
    pub cert_domain_count: usize,
    /// Strictly untouched, read-only held-out evaluation rays (NEVER inserted into `DefectM` or `certified_keys`).
    pub unseen_eval_count: usize,
    pub ste_steps: usize,
    pub max_certified_lsb: i32,
    pub max_defects_per_level: usize,
    pub max_workgroup_sram_bytes: usize,
}

impl OpticalMeraConfig {
    pub fn standard(
        asset_name: impl Into<String>,
        module_name: impl Into<String>,
        kind: HoloAssetKind,
        primitive_count: usize,
        seed: u32,
    ) -> Self {
        Self {
            asset_name: asset_name.into(),
            module_name: module_name.into(),
            kind,
            primitive_count,
            seed,
            center_samples: 256,
            cross_cycles: 1,
            als_train_count: 8_192,
            als_sweeps: 10,
            als_ridge: 1.5e-2,
            als_restarts: 1,
            als_focus_active_box: false,
            ste_train_count: 256,
            ste_val_count: 128,
            cert_domain_count: 160,
            unseen_eval_count: 160,
            ste_steps: 24,
            max_certified_lsb: 2,
            max_defects_per_level: 128,
            max_workgroup_sram_bytes: MAX_HOLO_SRAM_BYTES,
        }
    }
}

/// Per-level 6D Plücker `OpticalTT` + sparse `DefectM` distillation & certification result.
/// Separates finite-domain certification (`cert_domain_samples`) cleanly from strictly untouched,
/// read-only held-out evaluation (`unseen_eval_samples`), and NEVER mixes `(target, target)`
/// exact-fallback rays into fast-path PSNR.
#[derive(Clone)]
pub struct MeraLevelDistill {
    pub level: u8,
    pub min_dist_q8: i32,
    pub max_dist_q8: i32,
    pub fit: Fit,
    pub wtt2_words: [i32; WTT2_WORDS],
    pub bundle: OpticalMeraBundle,
    pub ste_before_val_l1: i64,
    pub ste_after_val_l1: i64,
    /// Rays on the finite certification domain passing raw `OpticalTT` (`<= max_certified_lsb`) with zero `DefectM`.
    pub tt_only_certified_count: usize,
    /// Rays on the finite certification domain rescued into `<= max_certified_lsb` by bounded `DefectM`.
    pub defect_rescued_count: usize,
    /// Rays on the finite certification domain left uncertified (must execute exact fallback).
    pub fallback_count: usize,
    /// Max error across certified fast-path rays ONLY (excludes exact fallback).
    pub certified_fast_path_max_lsb: i32,
    /// RGB PSNR across certified fast-path predictions ONLY (excludes `(target, target)` fallback).
    pub certified_fast_path_psnr_db: f64,
    /// Raw `OpticalTT` RGB PSNR on strictly untouched `unseen_eval_samples` (zero DefectM / zero fallback).
    pub unseen_eval_raw_tt_psnr_db: f64,
    /// Count of strictly untouched `unseen_eval_samples` hitting the object (`target[3] > 0`).
    pub unseen_eval_hit_count: usize,
    /// Raw `OpticalTT` RGB PSNR strictly over untouched HIT rays (`target[3] > 0`; zero miss rays, zero DefectM).
    pub unseen_eval_hit_only_raw_tt_psnr_db: f64,
    /// Raw `OpticalTT` max channel error on strictly untouched `unseen_eval_samples`.
    pub unseen_eval_raw_tt_max_lsb: i32,
    /// Count of strictly untouched `unseen_eval_samples` passing `<= max_certified_lsb` via raw `OpticalTT` alone.
    pub unseen_eval_tt_only_pass_count: usize,
    /// Fraction of strictly untouched `unseen_eval_samples` passing `<= max_certified_lsb` via raw `OpticalTT` alone.
    pub unseen_eval_tt_only_rate: f64,
    pub fallback_rate: f64,
    pub workgroup_sram_bytes: usize,
    pub index_bytes: usize,
    pub lut_bytes: usize,
    pub certified_keys: BTreeSet<Ray>,
    pub cert_domain_samples: Vec<(Ray, Sample)>,
    pub unseen_eval_samples: Vec<(Ray, Sample)>,
}

/// Complete 3-scale `OpticalMera` certified holographic asset (Level 0 Far, Level 1 Mid, Level 2 Close).
pub struct OpticalMeraAsset {
    pub asset_name: String,
    pub module_name: String,
    pub kind: HoloAssetKind,
    pub primitive_count: usize,
    pub source_sha256: String,
    pub hull: IntegerSdfHull,
    pub levels: [MeraLevelDistill; 3],
    pub workgroup_sram_bytes: usize,
    pub total_asset_bytes: usize,
    pub packed_dots_per_ray: usize,
    pub max_certified_lsb: i32,
    pub asset_sha256: String,
}

/// Result of querying an `OpticalMeraAsset` with S9 / excursion guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct MeraEvalOutcome {
    pub sample: Sample,
    pub used_fallback: bool,
    pub used_defect: bool,
    pub level: u8,
}

/// Deterministic Wrela `.Wrela` module export for a 3-scale `OpticalMera` asset.
#[derive(Debug, Clone, Serialize)]
pub struct WrelaHoloAssetExport {
    pub module_name: String,
    pub wrela_source: String,
    pub defect_count: usize,
    pub defect_slot_cap: usize,
    pub sram_bytes: usize,
    pub total_asset_bytes: usize,
    pub source_sha256: String,
    pub export_sha256: String,
}

fn hash_ray_from_tag(tag: &[u8], seed: u32, idx: u32) -> Ray {
    let mut h = Sha256::new();
    h.update(tag);
    h.update(seed.to_le_bytes());
    h.update(idx.to_le_bytes());
    let d = h.finalize();
    // Focus (u, v) across [4..=27] and full view/light coverage across [0..=31]
    // so both interior silhouettes and background margins are exercised thoroughly.
    std::array::from_fn(|j| d[j] & 31)
}

fn hash_ray_interior(tag: &[u8], seed: u32, idx: u32) -> Ray {
    let mut h = Sha256::new();
    h.update(tag);
    h.update(seed.to_le_bytes());
    h.update(idx.to_le_bytes());
    let d = h.finalize();
    // Unbiased uniform sampling inside the active spatial core u,v in [3..=28] (26 bins)
    // and full view/light coverage [0..=31]^4, enriching interior object density without
    // biasing hit-vs-miss ratios inside any bin.
    [
        3 + (d[0] % 26),
        3 + (d[1] % 26),
        d[2] & 31,
        d[3] & 31,
        d[4] & 31,
        d[5] & 31,
    ]
}

fn sample_als_train_rays<O: OfflineOracle>(
    oracle: &mut O,
    seed: u32,
    count: usize,
    used: &mut BTreeSet<Ray>,
) -> Result<Vec<(Ray, Sample)>, String> {
    // 40% full-domain uniform [0..31]^6 + 60% active-interior uniform [3..28]^2 x [0..31]^4.
    let uniform_count = (count * 2) / 5;
    let interior_count = count - uniform_count;
    let mut out = sample_disjoint_rays(
        oracle,
        b"optical-mera-als-train-v1",
        seed,
        uniform_count,
        used,
    )?;
    let mut nonce = 0u32;
    let target_len = uniform_count + interior_count;
    while out.len() < target_len {
        let k = hash_ray_interior(b"optical-mera-als-interior-v1", seed, nonce);
        nonce = nonce.wrapping_add(1);
        if used.insert(k) {
            let s = oracle.sample(k)?;
            if s[7] == 255 {
                return Err("reference oracle returned invalid traversal sentinel (255)".into());
            }
            out.push((k, s));
        }
    }
    Ok(out)
}

fn hash_ray_in_uv_box(
    tag: &[u8],
    seed: u32,
    idx: u32,
    u_min: u8,
    u_span: u8,
    v_min: u8,
    v_span: u8,
) -> Ray {
    let mut h = Sha256::new();
    h.update(tag);
    h.update(seed.to_le_bytes());
    h.update(idx.to_le_bytes());
    let d = h.finalize();
    [
        u_min + (d[0] % u_span.max(1)),
        v_min + (d[1] % v_span.max(1)),
        d[2] & 31,
        d[3] & 31,
        d[4] & 31,
        d[5] & 31,
    ]
}

fn sample_als_active_box_rays<O: OfflineOracle>(
    oracle: &mut O,
    seed: u32,
    count: usize,
    used: &mut BTreeSet<Ray>,
) -> Result<Vec<(Ray, Sample)>, String> {
    // Phase 1: 25% full-domain uniform [0..31]^6 to lock empty border bins to exact 0
    // and auto-detect the object's active `(u, v)` bounding box strictly from training rays.
    let uniform_count = (count / 4).max(1024).min(count);
    let mut out = sample_disjoint_rays(
        oracle,
        b"optical-mera-als-box-u-v1",
        seed,
        uniform_count,
        used,
    )?;
    let mut u_min = 31u8;
    let mut u_max = 0u8;
    let mut v_min = 31u8;
    let mut v_max = 0u8;
    for &(k, s) in &out {
        if s[3] > 0 {
            u_min = u_min.min(k[0]);
            u_max = u_max.max(k[0]);
            v_min = v_min.min(k[1]);
            v_max = v_max.max(k[1]);
        }
    }
    let (u0, u_span, v0, v_span) = if u_min <= u_max && v_min <= v_max {
        let lo_u = u_min.saturating_sub(1);
        let hi_u = (u_max + 1).min(31);
        let lo_v = v_min.saturating_sub(1);
        let hi_v = (v_max + 1).min(31);
        (lo_u, hi_u - lo_u + 1, lo_v, hi_v - lo_v + 1)
    } else {
        (0, 32, 0, 32)
    };

    // Phase 2: 75% unbiased uniform sampling inside `[u0..=u0+u_span-1] x [v0..=v0+v_span-1] x [0..31]^4`.
    let mut nonce = 0u32;
    while out.len() < count {
        let k = hash_ray_in_uv_box(
            b"optical-mera-als-box-in-v1",
            seed,
            nonce,
            u0,
            u_span,
            v0,
            v_span,
        );
        nonce = nonce.wrapping_add(1);
        if used.insert(k) {
            let s = oracle.sample(k)?;
            if s[7] == 255 {
                return Err("reference oracle returned invalid traversal sentinel (255)".into());
            }
            out.push((k, s));
        }
    }
    Ok(out)
}

fn sample_disjoint_rays<O: OfflineOracle>(
    oracle: &mut O,
    tag: &[u8],
    seed: u32,
    count: usize,
    used: &mut BTreeSet<Ray>,
) -> Result<Vec<(Ray, Sample)>, String> {
    let mut out = Vec::with_capacity(count);
    let mut nonce = 0u32;
    while out.len() < count {
        let k = hash_ray_from_tag(tag, seed, nonce);
        nonce = nonce.wrapping_add(1);
        if used.insert(k) {
            let s = oracle.sample(k)?;
            if s[7] == 255 {
                return Err("reference oracle returned invalid traversal sentinel (255)".into());
            }
            out.push((k, s));
        }
    }
    Ok(out)
}

/// Pack a `Fit` + 32-byte `source_sha256` hex into the exact 2643-word `WTT2` layout
/// consumed by `BranchBank` / `std/optical_tt.Wrela` (`#199` / `#200`).
pub fn encode_wtt2_words(fit: &Fit, source_sha256_hex: &str) -> Result<[i32; WTT2_WORDS], String> {
    if fit.cores.len() != CORE_BYTES {
        return Err(format!(
            "cannot encode WTT2: expected {CORE_BYTES} core bytes, got {}",
            fit.cores.len()
        ));
    }
    if fit.shifts.iter().any(|&q| !(-2..=12).contains(&q)) {
        return Err("cannot encode WTT2: shift outside certified [-2, 12] range".into());
    }
    let mut sha_bytes = [0u8; 32];
    if source_sha256_hex.len() >= 64 {
        for (i, pair) in source_sha256_hex.as_bytes()[..64].chunks_exact(2).enumerate() {
            let s = std::str::from_utf8(pair).map_err(|e| e.to_string())?;
            sha_bytes[i] = u8::from_str_radix(s, 16).map_err(|e| e.to_string())?;
        }
    } else {
        sha_bytes.copy_from_slice(&Sha256::digest(source_sha256_hex.as_bytes()));
    }

    let mut packet = Vec::with_capacity(WTT2_WORDS * 4);
    packet.extend_from_slice(b"WTT2");
    packet.extend(fit.shifts.map(|x| x as u8));
    packet.extend([RANK as u8, BINS as u8]);
    packet.extend_from_slice(&sha_bytes);
    packet.extend(fit.cores.iter().map(|&x| x as u8));
    for c in fit.center {
        packet.extend_from_slice(&c.to_le_bytes());
    }
    if packet.len() != WTT2_WORDS * 4 {
        return Err(format!(
            "internal WTT2 byte length mismatch ({} != {})",
            packet.len(),
            WTT2_WORDS * 4
        ));
    }
    let mut words = [0i32; WTT2_WORDS];
    for (dst, chunk) in words.iter_mut().zip(packet.chunks_exact(4)) {
        *dst = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(words)
}

#[inline]
fn byte_at_word(word: i32, offset: usize) -> i32 {
    let u = (word >> (offset << 3)) & 255;
    if u >= 128 {
        u - 256
    } else {
        u
    }
}

/// Evaluate a packed 2643-word `WTT2` bank using the EXACT integer arithmetic of
/// `cartridges/std/optical_tt.Wrela` (`TT__first` -> 5× `TT__apply_core` -> `TT__rounded(..., 6) + center`).
pub fn eval_wtt2_words_int(words: &[i32; WTT2_WORDS], key: Ray) -> Result<Sample, String> {
    if words[0] != i32::from_le_bytes(*b"WTT2") {
        return Err("invalid WTT2 magic word".into());
    }
    if key.iter().any(|&n| usize::from(n) >= BINS) {
        return Err("ray coordinate out of [0, 31] range".into());
    }
    let scales = words[1];
    let t = words[2];
    let shifts = [
        byte_at_word(scales, 0),
        byte_at_word(scales, 1),
        byte_at_word(scales, 2),
        byte_at_word(scales, 3),
        byte_at_word(t, 0),
        byte_at_word(t, 1),
    ];
    if shifts.iter().any(|&q| !(-2..=12).contains(&q)) {
        return Err("WTT2 shift outside certified [-2, 12] range".into());
    }

    let a0 = 11 + 2 * usize::from(key[0]);
    let wa = words[a0];
    let wb = words[a0 + 1];
    let mut state = [
        optical_tt_rounded(64 * byte_at_word(wa, 0), shifts[0]),
        optical_tt_rounded(64 * byte_at_word(wa, 1), shifts[0]),
        optical_tt_rounded(64 * byte_at_word(wa, 2), shifts[0]),
        optical_tt_rounded(64 * byte_at_word(wa, 3), shifts[0]),
        optical_tt_rounded(64 * byte_at_word(wb, 0), shifts[0]),
        optical_tt_rounded(64 * byte_at_word(wb, 1), shifts[0]),
        optical_tt_rounded(64 * byte_at_word(wb, 2), shifts[0]),
        optical_tt_rounded(64 * byte_at_word(wb, 3), shifts[0]),
    ];

    let core_bases = [75usize, 587, 1099, 1611, 2123];
    for k in 1..DIM {
        let base = core_bases[k - 1] + 16 * usize::from(key[k]);
        let q = shifts[k];
        let mut next = [0i32; RANK];
        for j in 0..RANK {
            let mut sum = 0i32;
            let word_off = if j < 4 { 0 } else { 1 };
            let byte_off = j & 3;
            for i in 0..RANK {
                let w = words[base + i * 2 + word_off];
                sum += state[i] * byte_at_word(w, byte_off);
            }
            next[j] = optical_tt_rounded(sum, q).clamp(-1_048_575, 1_048_575);
        }
        state = next;
    }

    Ok(std::array::from_fn(|j| {
        words[2635 + j] + optical_tt_rounded(state[j], 6)
    }))
}

fn compute_rgb_psnr_db(pairs: &[(Sample, Sample)]) -> f64 {
    if pairs.is_empty() {
        return 0.0;
    }
    let mut mse = 0.0f64;
    for &(target, pred) in pairs {
        for c in 0..3 {
            let d = f64::from(target[c] - pred[c]);
            mse += d * d;
        }
    }
    mse /= (pairs.len() * 3) as f64;
    if mse <= 1e-12 {
        99.0
    } else {
        10.0 * ((255.0 * 255.0) / mse).log10()
    }
}

// ============================================================================
// 6-Core QR-Canonicalized TT-ALS + Gauge-Balanced Exact-Integer `i8` Quantizer
// ============================================================================

#[inline]
fn mat8_mul(a: &[[f64; RANK]; RANK], b: &[[f64; RANK]; RANK]) -> [[f64; RANK]; RANK] {
    let mut out = [[0.0f64; RANK]; RANK];
    for i in 0..RANK {
        for k in 0..RANK {
            let aik = a[i][k];
            for j in 0..RANK {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

#[inline]
fn vec8_mat8(v: &[f64; RANK], m: &[[f64; RANK]; RANK]) -> [f64; RANK] {
    let mut out = [0.0f64; RANK];
    for k in 0..RANK {
        let vk = v[k];
        for j in 0..RANK {
            out[j] += vk * m[k][j];
        }
    }
    out
}

/// Thin QR via 2-pass modified Gram-Schmidt on a `rows x 8` matrix: `mat = Q * R`.
fn thin_qr_mgs(mat: &[[f64; RANK]]) -> (Vec<[f64; RANK]>, [[f64; RANK]; RANK]) {
    let rows = mat.len();
    let mut q = vec![[0.0f64; RANK]; rows];
    let mut r = [[0.0f64; RANK]; RANK];
    let mut v = vec![0.0f64; rows];
    for col in 0..RANK {
        for i in 0..rows {
            v[i] = mat[i][col];
        }
        for _pass in 0..2 {
            for prev in 0..col {
                let mut dot = 0.0f64;
                for i in 0..rows {
                    dot += q[i][prev] * v[i];
                }
                r[prev][col] += dot;
                for i in 0..rows {
                    v[i] -= dot * q[i][prev];
                }
            }
        }
        let mut norm2 = 0.0f64;
        for &val in &v {
            norm2 += val * val;
        }
        let norm = norm2.sqrt();
        if norm > 1e-12 && norm.is_finite() {
            r[col][col] = norm;
            let inv = 1.0 / norm;
            for i in 0..rows {
                q[i][col] = v[i] * inv;
            }
        } else {
            r[col][col] = 0.0;
        }
    }
    (q, r)
}

/// Solve symmetric positive semi-definite `M x M` system `(A + reg * I) x = b` via Cholesky.
/// Fails safe to zero if the matrix is completely empty or degenerate (never returns NaN/Inf).
fn cholesky_solve_spd<const M: usize>(
    a: &[[f64; M]; M],
    b: &[f64; M],
    ridge: f64,
) -> [f64; M] {
    let mut trace = 0.0f64;
    for i in 0..M {
        trace += a[i][i].max(0.0);
    }
    let avg_diag = trace / (M as f64);
    if !avg_diag.is_finite() || avg_diag <= 1e-18 {
        return [0.0; M];
    }

    for &mult in &[1.0f64, 100.0, 1e4] {
        let reg = (ridge * avg_diag * mult).max(1e-10 * mult);
        let mut l = [[0.0f64; M]; M];
        let mut ok = true;
        for i in 0..M {
            for j in 0..=i {
                let mut sum = a[i][j];
                if i == j {
                    sum += reg;
                }
                for k in 0..j {
                    sum -= l[i][k] * l[j][k];
                }
                if i == j {
                    if sum <= 1e-18 || !sum.is_finite() {
                        ok = false;
                        break;
                    }
                    l[i][j] = sum.sqrt();
                } else {
                    l[i][j] = sum / l[j][j];
                }
            }
            if !ok {
                break;
            }
        }
        if !ok {
            continue;
        }
        let mut y = [0.0f64; M];
        for i in 0..M {
            let mut sum = b[i];
            for k in 0..i {
                sum -= l[i][k] * y[k];
            }
            y[i] = sum / l[i][i];
        }
        let mut x = [0.0f64; M];
        for i in (0..M).rev() {
            let mut sum = y[i];
            for k in (i + 1)..M {
                sum -= l[k][i] * x[k];
            }
            x[i] = sum / l[i][i];
        }
        if x.iter().all(|v| v.is_finite()) {
            return x;
        }
    }
    [0.0; M]
}

/// Factor an `8 x 8` SPD matrix once via Cholesky and solve all 8 output-channel columns.
fn cholesky_solve_spd_multi8(
    a: &[[f64; RANK]; RANK],
    rhs: &[[f64; RANK]; RANK],
    ridge: f64,
) -> [[f64; RANK]; RANK] {
    let mut trace = 0.0f64;
    for i in 0..RANK {
        trace += a[i][i].max(0.0);
    }
    let avg_diag = trace / (RANK as f64);
    if !avg_diag.is_finite() || avg_diag <= 1e-18 {
        return [[0.0; RANK]; RANK];
    }

    for &mult in &[1.0f64, 100.0, 1e4] {
        let reg = (ridge * avg_diag * mult).max(1e-10 * mult);
        let mut l = [[0.0f64; RANK]; RANK];
        let mut ok = true;
        for i in 0..RANK {
            for j in 0..=i {
                let mut sum = a[i][j];
                if i == j {
                    sum += reg;
                }
                for k in 0..j {
                    sum -= l[i][k] * l[j][k];
                }
                if i == j {
                    if sum <= 1e-18 || !sum.is_finite() {
                        ok = false;
                        break;
                    }
                    l[i][j] = sum.sqrt();
                } else {
                    l[i][j] = sum / l[j][j];
                }
            }
            if !ok {
                break;
            }
        }
        if !ok {
            continue;
        }
        let mut out = [[0.0f64; RANK]; RANK];
        let mut all_finite = true;
        for col in 0..RANK {
            let mut y = [0.0f64; RANK];
            for i in 0..RANK {
                let mut sum = rhs[i][col];
                for k in 0..i {
                    sum -= l[i][k] * y[k];
                }
                y[i] = sum / l[i][i];
            }
            for i in (0..RANK).rev() {
                let mut sum = y[i];
                for k in (i + 1)..RANK {
                    sum -= l[k][i] * out[k][col];
                }
                out[i][col] = sum / l[i][i];
                if !out[i][col].is_finite() {
                    all_finite = false;
                }
            }
        }
        if all_finite {
            return out;
        }
    }
    [[0.0; RANK]; RANK]
}

struct FloatTtCores {
    g0: [[f64; RANK]; BINS],
    /// `gm[k - 1]` stores core `k` (`k in 1..=5`), indexed `[bin][in_bond][out_bond]`.
    gm: [[[[f64; RANK]; RANK]; BINS]; DIM - 1],
}

impl FloatTtCores {
    fn init_smooth_orthogonal(seed: u32) -> Self {
        let mut g0 = [[0.0f64; RANK]; BINS];
        for b in 0..BINS {
            let theta = std::f64::consts::PI * (b as f64 + 0.5) / (BINS as f64);
            for j in 0..RANK {
                g0[b][j] = ((j as f64) * theta).cos();
            }
        }
        let mut gm = [[[[0.0f64; RANK]; RANK]; BINS]; DIM - 1];
        let s = (seed & 255) as f64 * 0.17;
        for m in 0..(DIM - 1) {
            for b in 0..BINS {
                for i in 0..RANK {
                    for j in 0..RANK {
                        let base = if i == j { 0.85 } else { 0.0 };
                        let phase = ((i + 1) * 7 + (j + 1) * 13 + b * (m + 3)) as f64 * 0.37 + s;
                        gm[m][b][i][j] = base + 0.22 * phase.cos();
                    }
                }
            }
        }
        let mut cores = Self { g0, gm };
        for k in 0..(DIM - 1) {
            cores.canonicalize_forward(k);
        }
        cores
    }

    /// Left-orthogonalize core `k` (`0..=4`) via thin QR and absorb `R` into core `k + 1`.
    fn canonicalize_forward(&mut self, k: usize) {
        if k == 0 {
            let (q, r) = thin_qr_mgs(&self.g0);
            for b in 0..BINS {
                self.g0[b] = q[b];
            }
            for b in 0..BINS {
                self.gm[0][b] = mat8_mul(&r, &self.gm[0][b]);
            }
        } else if k < DIM - 1 {
            let mut mat = vec![[0.0f64; RANK]; BINS * RANK];
            for b in 0..BINS {
                for i in 0..RANK {
                    mat[b * RANK + i] = self.gm[k - 1][b][i];
                }
            }
            let (q, r) = thin_qr_mgs(&mat);
            for b in 0..BINS {
                for i in 0..RANK {
                    self.gm[k - 1][b][i] = q[b * RANK + i];
                }
            }
            for b in 0..BINS {
                self.gm[k][b] = mat8_mul(&r, &self.gm[k][b]);
            }
        }
    }

    /// Right-orthogonalize core `k` (`1..=5`) via transpose thin QR and absorb `R^T` into core `k - 1`.
    fn canonicalize_backward(&mut self, k: usize) {
        if k == 0 || k >= DIM {
            return;
        }
        let mut mat = vec![[0.0f64; RANK]; BINS * RANK];
        for b in 0..BINS {
            for j in 0..RANK {
                for i in 0..RANK {
                    mat[b * RANK + j][i] = self.gm[k - 1][b][i][j];
                }
            }
        }
        let (q, r) = thin_qr_mgs(&mat);
        for b in 0..BINS {
            for p in 0..RANK {
                for j in 0..RANK {
                    self.gm[k - 1][b][p][j] = q[b * RANK + j][p];
                }
            }
        }
        if k == 1 {
            for b in 0..BINS {
                let old = self.g0[b];
                let mut next = [0.0f64; RANK];
                for p in 0..RANK {
                    let mut sum = 0.0f64;
                    for i in 0..RANK {
                        sum += old[i] * r[p][i];
                    }
                    next[p] = sum;
                }
                self.g0[b] = next;
            }
        } else {
            let mut rt = [[0.0f64; RANK]; RANK];
            for i in 0..RANK {
                for p in 0..RANK {
                    rt[i][p] = r[p][i];
                }
            }
            for b in 0..BINS {
                self.gm[k - 2][b] = mat8_mul(&self.gm[k - 2][b], &rt);
            }
        }
    }

    fn solve_core0(
        &mut self,
        bins_idx: &[Vec<usize>; BINS],
        right_env: &[[[f64; RANK]; RANK]],
        ys: &[[f64; RANK]],
        ch_wt: &[f64; RANK],
        ridge: f64,
    ) {
        for b in 0..BINS {
            let mut a = [[0.0f64; RANK]; RANK];
            let mut rhs = [0.0f64; RANK];
            let mut nz_count = 0usize;
            for &n in &bins_idx[b] {
                let v = &right_env[n];
                let y = &ys[n];
                if y.iter().any(|&val| val != 0.0) {
                    nz_count += 1;
                }
                for i in 0..RANK {
                    let mut vy = 0.0f64;
                    for c in 0..RANK {
                        vy += ch_wt[c] * v[i][c] * y[c];
                    }
                    rhs[i] += vy;
                    for j in i..RANK {
                        let mut dot = 0.0f64;
                        for c in 0..RANK {
                            dot += ch_wt[c] * v[i][c] * v[j][c];
                        }
                        a[i][j] += dot;
                    }
                }
            }
            if nz_count == 0 {
                self.g0[b] = [0.0; RANK];
                continue;
            }
            for i in 0..RANK {
                for j in 0..i {
                    a[i][j] = a[j][i];
                }
            }
            let sparse_scale = (32.0 / (nz_count as f64)).max(1.0);
            self.g0[b] = cholesky_solve_spd(&a, &rhs, ridge * sparse_scale);
        }
    }

    fn solve_core_mid(
        &mut self,
        k: usize,
        bins_idx: &[Vec<usize>; BINS],
        left_env: &[[f64; RANK]],
        right_env: &[[[f64; RANK]; RANK]],
        ys: &[[f64; RANK]],
        ch_wt: &[f64; RANK],
        ridge: f64,
        smooth: f64,
    ) {
        let prev_core = self.gm[k - 1];
        let mut a = Box::new([[0.0f64; 64]; 64]);
        for b in 0..BINS {
            for row in a.iter_mut() {
                row.fill(0.0);
            }
            let mut rhs = [0.0f64; 64];
            let mut nz_count = 0usize;
            for &n in &bins_idx[b] {
                let u = &left_env[n];
                let v = &right_env[n];
                let y = &ys[n];
                if y.iter().any(|&val| val != 0.0) {
                    nz_count += 1;
                }
                let mut m = [[0.0f64; RANK]; RANK];
                let mut r = [0.0f64; RANK];
                for j1 in 0..RANK {
                    let mut vy = 0.0f64;
                    for c in 0..RANK {
                        vy += ch_wt[c] * v[j1][c] * y[c];
                    }
                    r[j1] = vy;
                    for j2 in j1..RANK {
                        let mut dot = 0.0f64;
                        for c in 0..RANK {
                            dot += ch_wt[c] * v[j1][c] * v[j2][c];
                        }
                        m[j1][j2] = dot;
                        m[j2][j1] = dot;
                    }
                }
                for i1 in 0..RANK {
                    let u1 = u[i1];
                    let base1 = i1 * RANK;
                    for j1 in 0..RANK {
                        rhs[base1 + j1] += u1 * r[j1];
                    }
                    for i2 in i1..RANK {
                        let u12 = u1 * u[i2];
                        let base2 = i2 * RANK;
                        for j1 in 0..RANK {
                            let row_idx = base1 + j1;
                            let j2_start = if i1 == i2 { j1 } else { 0 };
                            for j2 in j2_start..RANK {
                                a[row_idx][base2 + j2] += u12 * m[j1][j2];
                            }
                        }
                    }
                }
            }
            // Keep pure-empty spatial bins (`k == 1` = v axis) exact zero so miss rays get 0 LSB.
            if k == 1 && nz_count == 0 {
                self.gm[k - 1][b] = [[0.0; RANK]; RANK];
                continue;
            }
            let mut trace = 0.0f64;
            for r_i in 0..64 {
                trace += a[r_i][r_i].max(0.0);
                for c_i in 0..r_i {
                    a[r_i][c_i] = a[c_i][r_i];
                }
            }
            // Smoothness prior coupling each angular/lighting bin to its immediate neighbors
            // suppresses nullspace overfitting on sparsely observed bins.
            if smooth > 0.0 && trace > 1e-18 {
                let s_wt = smooth * (trace / 64.0);
                let mut neigh = [[0.0f64; RANK]; RANK];
                let mut cnt = 0.0f64;
                if b > 0 {
                    cnt += 1.0;
                    for i in 0..RANK {
                        for j in 0..RANK {
                            neigh[i][j] += prev_core[b - 1][i][j];
                        }
                    }
                }
                if b + 1 < BINS {
                    cnt += 1.0;
                    for i in 0..RANK {
                        for j in 0..RANK {
                            neigh[i][j] += prev_core[b + 1][i][j];
                        }
                    }
                }
                if cnt > 0.0 {
                    let inv = 1.0 / cnt;
                    for i in 0..RANK {
                        for j in 0..RANK {
                            let idx = i * RANK + j;
                            a[idx][idx] += s_wt;
                            rhs[idx] += s_wt * neigh[i][j] * inv;
                        }
                    }
                }
            }
            // Adaptive shrinkage strictly on sparse grazing bins (< 96 hits for 64 unknowns)
            // prevents nullspace spikes without over-regularizing dense bins.
            let sparse_ratio = (96.0 / (nz_count.max(1) as f64)).max(1.0);
            let bin_ridge = ridge * sparse_ratio * sparse_ratio.sqrt();
            let sol = cholesky_solve_spd(&a, &rhs, bin_ridge);
            for i in 0..RANK {
                for j in 0..RANK {
                    self.gm[k - 1][b][i][j] = sol[i * RANK + j];
                }
            }
        }
    }

    fn solve_core5(
        &mut self,
        bins_idx: &[Vec<usize>; BINS],
        left_env: &[[f64; RANK]],
        ys: &[[f64; RANK]],
        ridge: f64,
        smooth: f64,
    ) {
        let prev_core = self.gm[DIM - 2];
        for b in 0..BINS {
            let mut a = [[0.0f64; RANK]; RANK];
            let mut rhs = [[0.0f64; RANK]; RANK];
            for &n in &bins_idx[b] {
                let u = &left_env[n];
                let y = &ys[n];
                for i in 0..RANK {
                    let ui = u[i];
                    for c in 0..RANK {
                        rhs[i][c] += ui * y[c];
                    }
                    for j in i..RANK {
                        a[i][j] += ui * u[j];
                    }
                }
            }
            let mut trace = 0.0f64;
            for i in 0..RANK {
                trace += a[i][i].max(0.0);
                for j in 0..i {
                    a[i][j] = a[j][i];
                }
            }
            if smooth > 0.0 && trace > 1e-18 {
                let s_wt = smooth * (trace / (RANK as f64));
                let mut neigh = [[0.0f64; RANK]; RANK];
                let mut cnt = 0.0f64;
                if b > 0 {
                    cnt += 1.0;
                    for i in 0..RANK {
                        for c in 0..RANK {
                            neigh[i][c] += prev_core[b - 1][i][c];
                        }
                    }
                }
                if b + 1 < BINS {
                    cnt += 1.0;
                    for i in 0..RANK {
                        for c in 0..RANK {
                            neigh[i][c] += prev_core[b + 1][i][c];
                        }
                    }
                }
                if cnt > 0.0 {
                    let inv = 1.0 / cnt;
                    for i in 0..RANK {
                        a[i][i] += s_wt;
                        for c in 0..RANK {
                            rhs[i][c] += s_wt * neigh[i][c] * inv;
                        }
                    }
                }
            }
            self.gm[DIM - 2][b] = cholesky_solve_spd_multi8(&a, &rhs, ridge);
        }
    }
}

/// Gauge-balanced exact-integer `i8` quantization of float TT cores `0..5`.
/// Quantizes left-orthonormal cores `0..4` to full `[-127, 127]` dynamic range, picks shifts
/// `q_0..q_4 in [-2, 12]` with high intermediate activation precision and provable zero `i32`
/// overflow across all `32^6` rays, then solves core `G_5` via exact `8 x 8` ridge LS directly
/// against the EXACT integer `state_4` activations so `G_5` absorbs quantization drift!
fn quantize_tt_balanced(
    float_cores: &FloatTtCores,
    center: Sample,
    samples: &[(Ray, Sample)],
    bins_idx5: &[Vec<usize>; BINS],
    ridge: f64,
) -> Result<(Vec<i8>, [i8; DIM]), String> {
    let n_samples = samples.len();
    // 0. Exact diagonal bond equalization (`G_k * D`, `D^{-1} * G_{k+1}`): mathematically
    //    leaves the TT tensor invariant while equalizing peak magnitude across all 8 bond lanes
    //    so every single lane utilizes the full [-127, 127] i8 dynamic range!
    let mut eq_g0 = float_cores.g0;
    let mut eq_gm = float_cores.gm;
    // Equalize bond 0 -> 1
    let mut d0 = [1.0f64; RANK];
    for j in 0..RANK {
        let mut col_peak = 0.0f64;
        for b in 0..BINS {
            col_peak = col_peak.max(eq_g0[b][j].abs());
        }
        if col_peak > 1e-9 {
            d0[j] = 1.0 / col_peak;
            for b in 0..BINS {
                eq_g0[b][j] *= d0[j];
            }
            for b in 0..BINS {
                for out_j in 0..RANK {
                    eq_gm[0][b][j][out_j] *= col_peak;
                }
            }
        }
    }
    // Equalize bonds 1->2, 2->3, 3->4 (cores 1..=3 into cores 2..=4)
    for m in 0..3usize {
        for j in 0..RANK {
            let mut col_peak = 0.0f64;
            for b in 0..BINS {
                for i in 0..RANK {
                    col_peak = col_peak.max(eq_gm[m][b][i][j].abs());
                }
            }
            if col_peak > 1e-9 {
                let inv = 1.0 / col_peak;
                for b in 0..BINS {
                    for i in 0..RANK {
                        eq_gm[m][b][i][j] *= inv;
                    }
                }
                for b in 0..BINS {
                    for out_j in 0..RANK {
                        eq_gm[m + 1][b][j][out_j] *= col_peak;
                    }
                }
            }
        }
    }
    // Equalize bond 4 -> 5 (columns of core 4 hit +-1.0; core 5 is re-solved against exact state_4).
    for j in 0..RANK {
        let mut col_peak = 0.0f64;
        for b in 0..BINS {
            for i in 0..RANK {
                col_peak = col_peak.max(eq_gm[3][b][i][j].abs());
            }
        }
        if col_peak > 1e-9 {
            let inv = 1.0 / col_peak;
            for b in 0..BINS {
                for i in 0..RANK {
                    eq_gm[3][b][i][j] *= inv;
                }
            }
        }
    }

    // 1. Scale equalized core 0 and cores 1..=4 to full [-127, 127] i8 dynamic range.
    let mut c0 = [[0i8; RANK]; BINS];
    let peak0 = eq_g0
        .iter()
        .flatten()
        .fold(0.0f64, |acc, &v| acc.max(v.abs()));
    if peak0 > 1e-12 {
        let scale0 = 127.0 / peak0;
        for b in 0..BINS {
            for j in 0..RANK {
                c0[b][j] = (eq_g0[b][j] * scale0)
                    .round()
                    .clamp(-127.0, 127.0) as i8;
            }
        }
    }

    let mut cm = [[[[0i8; RANK]; RANK]; BINS]; DIM - 2]; // cores 1..=4
    for m in 0..(DIM - 2) {
        let peak = eq_gm[m]
            .iter()
            .flatten()
            .flatten()
            .fold(0.0f64, |acc, &v| acc.max(v.abs()));
        if peak > 1e-12 {
            let scale = 127.0 / peak;
            for b in 0..BINS {
                for i in 0..RANK {
                    for j in 0..RANK {
                        cm[m][b][i][j] = (eq_gm[m][b][i][j] * scale)
                            .round()
                            .clamp(-127.0, 127.0) as i8;
                    }
                }
            }
        }
    }

    // Helper: check that `q in [-2, 12]` can NEVER overflow `i32` inside `TT__rounded` on ANY ray.
    let shift_overflow_safe = |worst_sum: i64, q: i8| -> bool {
        if !(-2..=12).contains(&q) {
            return false;
        }
        if worst_sum > 1_065_352_200 {
            return false;
        }
        if q <= 0 {
            (worst_sum << (0 - i32::from(q))) <= 1_000_000_000
        } else {
            true
        }
    };

    // 2. Propagate core 0 with q_0 = -2 (state_0 in [-32_512, 32_512], 15 bits exact!).
    let q0: i8 = -2;
    let mut state = vec![[0i32; RANK]; n_samples];
    for (n, &(key, _)) in samples.iter().enumerate() {
        let b0 = usize::from(key[0]);
        for j in 0..RANK {
            state[n][j] = optical_tt_rounded(64 * i32::from(c0[b0][j]), i32::from(q0));
        }
    }
    let mut bound = [0i64; RANK];
    for b in 0..BINS {
        for j in 0..RANK {
            let v = i64::from(optical_tt_rounded(64 * i32::from(c0[b][j]), i32::from(q0)).abs());
            if v > bound[j] {
                bound[j] = v;
            }
        }
    }

    // 3. Choose optimal shifts q_1..q_3 keeping empirical max |state| <= 180_000 (6x below clamp).
    let mut shifts = [0i8; DIM];
    shifts[0] = q0;
    for k in 1..4usize {
        let m = k - 1;
        let mut emp_max_sum = 0i64;
        for (n, &(key, _)) in samples.iter().enumerate() {
            let bk = usize::from(key[k]);
            let st = state[n];
            for j in 0..RANK {
                let mut sum = 0i64;
                for i in 0..RANK {
                    sum += i64::from(st[i]) * i64::from(cm[m][bk][i][j]);
                }
                emp_max_sum = emp_max_sum.max(sum.abs());
            }
        }
        let mut worst_sum = 0i64;
        for b in 0..BINS {
            for j in 0..RANK {
                let mut sum = 0i64;
                for i in 0..RANK {
                    sum += bound[i] * i64::from(cm[m][b][i][j]).abs();
                }
                worst_sum = worst_sum.max(sum);
            }
        }
        let mut chosen_q = 12i8;
        for q in -2i8..=12 {
            if !shift_overflow_safe(worst_sum, q) {
                continue;
            }
            let emp_out = if q > 0 {
                (emp_max_sum + (1i64 << (q - 1))) >> q
            } else {
                emp_max_sum << (0 - q)
            };
            if emp_out <= 180_000 {
                chosen_q = q;
                break;
            }
        }
        shifts[k] = chosen_q;
        let qi = i32::from(chosen_q);
        for (n, &(key, _)) in samples.iter().enumerate() {
            let bk = usize::from(key[k]);
            let st = state[n];
            let mut next = [0i32; RANK];
            for j in 0..RANK {
                let mut sum = 0i32;
                for i in 0..RANK {
                    sum += st[i] * i32::from(cm[m][bk][i][j]);
                }
                next[j] = optical_tt_rounded(sum, qi).clamp(-1_048_575, 1_048_575);
            }
            state[n] = next;
        }
        let mut next_bound = [0i64; RANK];
        for b in 0..BINS {
            for j in 0..RANK {
                let mut sum = 0i64;
                for i in 0..RANK {
                    sum += bound[i] * i64::from(cm[m][b][i][j]).abs();
                }
                let out = if chosen_q > 0 {
                    (sum + (1i64 << (chosen_q - 1))) >> chosen_q
                } else {
                    sum << (0 - chosen_q)
                }
                .min(1_048_575);
                if out > next_bound[j] {
                    next_bound[j] = out;
                }
            }
        }
        bound = next_bound;
    }

    // 4. Jointly optimize (q_4, q_5, c_5) directly against exact integer `state_4`!
    let mut emp_max_sum4 = 0i64;
    for (n, &(key, _)) in samples.iter().enumerate() {
        let b4 = usize::from(key[4]);
        let st = state[n];
        for j in 0..RANK {
            let mut sum = 0i64;
            for i in 0..RANK {
                sum += i64::from(st[i]) * i64::from(cm[3][b4][i][j]);
            }
            emp_max_sum4 = emp_max_sum4.max(sum.abs());
        }
    }
    let mut worst_sum4 = 0i64;
    for b in 0..BINS {
        for j in 0..RANK {
            let mut sum = 0i64;
            for i in 0..RANK {
                sum += bound[i] * i64::from(cm[3][b][i][j]).abs();
            }
            worst_sum4 = worst_sum4.max(sum);
        }
    }
    let mut q4_base = 12i8;
    for q in -2i8..=12 {
        if !shift_overflow_safe(worst_sum4, q) {
            continue;
        }
        let emp_out = if q > 0 {
            (emp_max_sum4 + (1i64 << (q - 1))) >> q
        } else {
            emp_max_sum4 << (0 - q)
        };
        if emp_out <= 180_000 {
            q4_base = q;
            break;
        }
    }

    let mut best_mse = u128::MAX;
    let mut best_q4 = q4_base;
    let mut best_q5 = 6i8;
    let mut best_c5 = [[[0i8; RANK]; RANK]; BINS];
    let mut state4 = vec![[0i32; RANK]; n_samples];

    for q4 in (q4_base - 2).max(-2)..=(q4_base + 5).min(12) {
        if !shift_overflow_safe(worst_sum4, q4) {
            continue;
        }
        let q4i = i32::from(q4);
        for (n, &(key, _)) in samples.iter().enumerate() {
            let b4 = usize::from(key[4]);
            let st = state[n];
            let mut next = [0i32; RANK];
            for j in 0..RANK {
                let mut sum = 0i32;
                for i in 0..RANK {
                    sum += st[i] * i32::from(cm[3][b4][i][j]);
                }
                next[j] = optical_tt_rounded(sum, q4i).clamp(-1_048_575, 1_048_575);
            }
            state4[n] = next;
        }
        let mut bound4 = [0i64; RANK];
        for b in 0..BINS {
            for j in 0..RANK {
                let mut sum = 0i64;
                for i in 0..RANK {
                    sum += bound[i] * i64::from(cm[3][b][i][j]).abs();
                }
                let out = if q4 > 0 {
                    (sum + (1i64 << (q4 - 1))) >> q4
                } else {
                    sum << (0 - q4)
                }
                .min(1_048_575);
                if out > bound4[j] {
                    bound4[j] = out;
                }
            }
        }

        // Solve float G_5 mapping exact integer `state4 -> 64 * (target - center)`
        // with one smoothing pass across adjacent light-elevation bins so no single bin spikes.
        let mut g5_float = [[[0.0f64; RANK]; RANK]; BINS];
        for b in 0..BINS {
            let mut a = [[0.0f64; RANK]; RANK];
            let mut rhs = [[0.0f64; RANK]; RANK];
            for &n in &bins_idx5[b] {
                let st = state4[n];
                let mut u = [0.0f64; RANK];
                for i in 0..RANK {
                    u[i] = f64::from(st[i]) * (1.0 / 65536.0);
                }
                let target = samples[n].1;
                for i in 0..RANK {
                    let ui = u[i];
                    for c in 0..RANK {
                        rhs[i][c] += ui * (64.0 * f64::from(target[c] - center[c]));
                    }
                    for j in i..RANK {
                        a[i][j] += ui * u[j];
                    }
                }
            }
            for i in 0..RANK {
                for j in 0..i {
                    a[i][j] = a[j][i];
                }
            }
            let sol = cholesky_solve_spd_multi8(&a, &rhs, ridge.max(1e-2));
            for i in 0..RANK {
                for c in 0..RANK {
                    g5_float[b][i][c] = sol[i][c] * (1.0 / 65536.0);
                }
            }
        }
        let g5_prev = g5_float;
        let mut peak5 = 0.0f64;
        for b in 0..BINS {
            let mut a = [[0.0f64; RANK]; RANK];
            let mut rhs = [[0.0f64; RANK]; RANK];
            for &n in &bins_idx5[b] {
                let st = state4[n];
                let mut u = [0.0f64; RANK];
                for i in 0..RANK {
                    u[i] = f64::from(st[i]) * (1.0 / 65536.0);
                }
                let target = samples[n].1;
                for i in 0..RANK {
                    let ui = u[i];
                    for c in 0..RANK {
                        rhs[i][c] += ui * (64.0 * f64::from(target[c] - center[c]));
                    }
                    for j in i..RANK {
                        a[i][j] += ui * u[j];
                    }
                }
            }
            let mut trace = 0.0f64;
            for i in 0..RANK {
                trace += a[i][i].max(0.0);
                for j in 0..i {
                    a[i][j] = a[j][i];
                }
            }
            if trace > 1e-18 {
                let s_wt = 0.04 * (trace / (RANK as f64));
                let mut neigh = [[0.0f64; RANK]; RANK];
                let mut cnt = 0.0f64;
                if b > 0 {
                    cnt += 1.0;
                    for i in 0..RANK {
                        for c in 0..RANK {
                            neigh[i][c] += g5_prev[b - 1][i][c] * 65536.0;
                        }
                    }
                }
                if b + 1 < BINS {
                    cnt += 1.0;
                    for i in 0..RANK {
                        for c in 0..RANK {
                            neigh[i][c] += g5_prev[b + 1][i][c] * 65536.0;
                        }
                    }
                }
                if cnt > 0.0 {
                    let inv = 1.0 / cnt;
                    for i in 0..RANK {
                        a[i][i] += s_wt;
                        for c in 0..RANK {
                            rhs[i][c] += s_wt * neigh[i][c] * inv;
                        }
                    }
                }
            }
            let sol = cholesky_solve_spd_multi8(&a, &rhs, ridge.max(5e-3));
            for i in 0..RANK {
                for c in 0..RANK {
                    let val = sol[i][c] * (1.0 / 65536.0);
                    g5_float[b][i][c] = val;
                    peak5 = peak5.max(val.abs());
                }
            }
        }

        // Choose largest q_5 in [-2, 12] fitting peak5 * 2^{q_5} <= 127.499999.
        let q5_opt = (-2i8..=12)
            .rev()
            .find(|&q| peak5 * 2f64.powi(i32::from(q)) <= 127.499999);
        let Some(q5) = q5_opt else {
            continue;
        };
        let gain5 = 2f64.powi(i32::from(q5));
        let mut c5 = [[[0i8; RANK]; RANK]; BINS];
        for b in 0..BINS {
            for i in 0..RANK {
                for c in 0..RANK {
                    c5[b][i][c] = (g5_float[b][i][c] * gain5)
                        .round()
                        .clamp(-127.0, 127.0) as i8;
                }
            }
        }
        let mut worst_sum5 = 0i64;
        for b in 0..BINS {
            for c in 0..RANK {
                let mut sum = 0i64;
                for i in 0..RANK {
                    sum += bound4[i] * i64::from(c5[b][i][c]).abs();
                }
                worst_sum5 = worst_sum5.max(sum);
            }
        }
        if !shift_overflow_safe(worst_sum5, q5) {
            continue;
        }

        let q5i = i32::from(q5);
        let mut mse = 0u128;
        for (n, &(key, target)) in samples.iter().enumerate() {
            let b5 = usize::from(key[5]);
            let st = state4[n];
            for c in 0..RANK {
                let mut sum = 0i32;
                for i in 0..RANK {
                    sum += st[i] * i32::from(c5[b5][i][c]);
                }
                let s5 = optical_tt_rounded(sum, q5i).clamp(-1_048_575, 1_048_575);
                let pred = center[c] + optical_tt_rounded(s5, 6);
                let d = i64::from(target[c] - pred);
                mse += (d * d) as u128;
            }
        }
        if mse < best_mse {
            best_mse = mse;
            best_q4 = q4;
            best_q5 = q5;
            best_c5 = c5;
        }
    }

    if best_mse == u128::MAX {
        return Err("gauge-balanced OpticalTT quantization failed to find valid shifts in [-2, 12]".into());
    }
    shifts[4] = best_q4;
    shifts[5] = best_q5;

    let mut flat = Vec::with_capacity(CORE_BYTES);
    for b in 0..BINS {
        for j in 0..RANK {
            flat.push(c0[b][j]);
        }
    }
    for m in 0..(DIM - 2) {
        for b in 0..BINS {
            for i in 0..RANK {
                for j in 0..RANK {
                    flat.push(cm[m][b][i][j]);
                }
            }
        }
    }
    for b in 0..BINS {
        for i in 0..RANK {
            for c in 0..RANK {
                flat.push(best_c5[b][i][c]);
            }
        }
    }
    if flat.len() != CORE_BYTES {
        return Err("internal balanced TT core byte length mismatch".into());
    }
    Ok((flat, shifts))
}

/// Fit a 6-core rank-8 `OpticalTT` directly from dense disjoint training rays using
/// QR-canonicalized Alternating Least Squares (TT-ALS) followed by gauge-balanced
/// exact-integer `i8` quantization.
pub fn fit_tt_als_balanced(
    samples: &[(Ray, Sample)],
    sweeps: usize,
    ridge: f64,
    seed: u32,
) -> Result<Fit, String> {
    if samples.is_empty() {
        return Err("TT-ALS requires non-empty training samples".into());
    }
    let n_samples = samples.len();
    // Prefer exact mode if a constant vacuum/miss background appears on >= 15% of samples so
    // the TT field has exact compact support (0 residual on empty border bins -> 0 LSB error);
    // otherwise fall back to the per-channel median.
    let mut mode_counts: BTreeMap<Sample, usize> = BTreeMap::new();
    for &(_, s) in samples {
        *mode_counts.entry(s).or_insert(0) += 1;
    }
    let center: Sample = if let Some((&mode_val, &mode_cnt)) =
        mode_counts.iter().max_by_key(|&(_, &cnt)| cnt)
    {
        if mode_cnt * 100 >= n_samples * 15 {
            mode_val
        } else {
            std::array::from_fn(|c| {
                let mut vals: Vec<i32> = samples.iter().map(|(_, s)| s[c]).collect();
                vals.sort_unstable();
                vals[(vals.len() - 1) / 2]
            })
        }
    } else {
        [0; RANK]
    };
    // Balance shared rank-8 subspace allocation across RGB appearance (range ~0..140) and
    // full-scale opacity/depth/normal channels (range 0..255). Core G_5 still solves every
    // output channel independently with zero magnitude bias.
    let ch_wt: [f64; RANK] = [4.0, 4.0, 4.0, 1.2, 1.0, 0.8, 0.8, 0.8];
    let ys: Vec<[f64; RANK]> = samples
        .iter()
        .map(|(_, s)| std::array::from_fn(|c| f64::from(s[c] - center[c])))
        .collect();

    let mut bins_idx: [[Vec<usize>; BINS]; DIM] =
        std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
    for (n, &(key, _)) in samples.iter().enumerate() {
        for axis in 0..DIM {
            bins_idx[axis][usize::from(key[axis])].push(n);
        }
    }

    let mut cores = FloatTtCores::init_smooth_orthogonal(seed);
    let mut left_envs: [Vec<[f64; RANK]>; DIM] =
        std::array::from_fn(|_| vec![[0.0f64; RANK]; n_samples]);
    let mut right_envs: [Vec<[[f64; RANK]; RANK]>; DIM] =
        std::array::from_fn(|_| vec![[[0.0f64; RANK]; RANK]; n_samples]);
    let mut eye = [[0.0f64; RANK]; RANK];
    for i in 0..RANK {
        eye[i][i] = 1.0;
    }

    // Initial solve of core 5 given left-orthonormal cores 0..4.
    for (n, &(key, _)) in samples.iter().enumerate() {
        let mut v = cores.g0[usize::from(key[0])];
        for k in 1..(DIM - 1) {
            v = vec8_mat8(&v, &cores.gm[k - 1][usize::from(key[k])]);
        }
        left_envs[DIM - 1][n] = v;
    }
    cores.solve_core5(&bins_idx[5], &left_envs[5], &ys, (ridge * 4.0).max(2e-2), 0.0);

    let mut sweep_records = Vec::with_capacity(sweeps * 2);
    for sw in 0..sweeps.max(1) {
        let sw_ridge = if sw < 2 {
            (ridge * 2.0).max(2.5e-2)
        } else if sw < 5 {
            ridge.max(1.1e-2)
        } else {
            (ridge * 0.45).max(6e-3)
        };
        let ang_smooth = if sw < 2 { 0.11 } else if sw < 5 { 0.06 } else { 0.035 };

        // 1. Backward half-sweep: k = 5 -> 0
        for (n, &(key, _)) in samples.iter().enumerate() {
            let v0 = cores.g0[usize::from(key[0])];
            left_envs[1][n] = v0;
            let mut v = v0;
            for k in 1..(DIM - 1) {
                v = vec8_mat8(&v, &cores.gm[k - 1][usize::from(key[k])]);
                left_envs[k + 1][n] = v;
            }
        }
        let mut r_env = vec![eye; n_samples];
        cores.solve_core5(&bins_idx[5], &left_envs[5], &ys, sw_ridge, ang_smooth);
        cores.canonicalize_backward(5);
        for (n, &(key, _)) in samples.iter().enumerate() {
            r_env[n] = cores.gm[4][usize::from(key[5])];
        }
        for k in (1..5usize).rev() {
            let sm = if k >= 2 { ang_smooth } else { 0.0 };
            cores.solve_core_mid(k, &bins_idx[k], &left_envs[k], &r_env, &ys, &ch_wt, sw_ridge, sm);
            cores.canonicalize_backward(k);
            for (n, &(key, _)) in samples.iter().enumerate() {
                r_env[n] = mat8_mul(&cores.gm[k - 1][usize::from(key[k])], &r_env[n]);
            }
        }
        cores.solve_core0(&bins_idx[0], &r_env, &ys, &ch_wt, sw_ridge * 0.5);
        cores.canonicalize_forward(0);

        sweep_records.push(Sweep {
            direction: "als_backward",
            calls: if sw == 0 { n_samples } else { 0 },
            queries: n_samples,
            swaps: 0,
            effective_rank: vec![RANK; DIM - 1],
            peak_weight: 1.0,
        });

        // 2. Forward half-sweep: k = 0 -> 5
        for (n, &(key, _)) in samples.iter().enumerate() {
            right_envs[5][n] = eye;
            let mut r = cores.gm[4][usize::from(key[5])];
            right_envs[4][n] = r;
            for k in (1..5usize).rev() {
                r = mat8_mul(&cores.gm[k - 1][usize::from(key[k])], &r);
                right_envs[k - 1][n] = r;
            }
        }
        cores.solve_core0(&bins_idx[0], &right_envs[0], &ys, &ch_wt, sw_ridge * 0.5);
        cores.canonicalize_forward(0);
        let mut l_env = vec![[0.0f64; RANK]; n_samples];
        for (n, &(key, _)) in samples.iter().enumerate() {
            l_env[n] = cores.g0[usize::from(key[0])];
        }
        for k in 1..5usize {
            let sm = if k >= 2 { ang_smooth } else { 0.0 };
            cores.solve_core_mid(k, &bins_idx[k], &l_env, &right_envs[k], &ys, &ch_wt, sw_ridge, sm);
            cores.canonicalize_forward(k);
            for (n, &(key, _)) in samples.iter().enumerate() {
                l_env[n] = vec8_mat8(&l_env[n], &cores.gm[k - 1][usize::from(key[k])]);
            }
        }
        cores.solve_core5(&bins_idx[5], &l_env, &ys, sw_ridge, ang_smooth);

        sweep_records.push(Sweep {
            direction: "als_forward",
            calls: 0,
            queries: n_samples,
            swaps: 0,
            effective_rank: vec![RANK; DIM - 1],
            peak_weight: 1.0,
        });
    }

    let (q_cores, shifts) = quantize_tt_balanced(&cores, center, samples, &bins_idx[5], ridge)?;
    let training: BTreeMap<Ray, Sample> = samples.iter().copied().collect();
    Ok(Fit {
        center,
        cores: q_cores,
        shifts,
        sweeps: sweep_records,
        training,
    })
}

/// Distill one MERA scale level from an `OfflineOracle` with strictly disjoint
/// TT-ALS / TT-Cross training, STE training, STE validation, finite certification domain,
/// and untouched evaluation splits.
pub fn distill_mera_level<O: OfflineOracle>(
    oracle: &mut O,
    level: u8,
    min_dist_q8: i32,
    max_dist_q8: i32,
    source_sha256: &str,
    cfg: &OpticalMeraConfig,
) -> Result<MeraLevelDistill, String> {
    if level > 2 {
        return Err("OpticalMera level must be in 0..=2".into());
    }
    if cfg.max_certified_lsb < 0 || cfg.max_certified_lsb > 2 {
        return Err("Phase 42 §5.5 requires max_certified_lsb in 0..=2".into());
    }
    if cfg.max_workgroup_sram_bytes > MAX_HOLO_SRAM_BYTES {
        return Err(format!(
            "workgroup SRAM budget {} exceeds R3 16,384 B limit",
            cfg.max_workgroup_sram_bytes
        ));
    }

    let level_seed = cfg.seed ^ u32::from(level).wrapping_mul(0x9E37_79B9);
    let mut used = BTreeSet::new();
    let als_train_rays = if cfg.als_train_count > 0 {
        if cfg.als_focus_active_box {
            Some(sample_als_active_box_rays(
                oracle,
                level_seed,
                cfg.als_train_count,
                &mut used,
            )?)
        } else {
            Some(sample_als_train_rays(
                oracle,
                level_seed,
                cfg.als_train_count,
                &mut used,
            )?)
        }
    } else {
        None
    };
    let mut fit_opt = if als_train_rays.is_none() {
        let cross_fit = Cross::new(oracle)
            .centered(level_seed, cfg.center_samples)?
            .fit(cfg.cross_cycles, level_seed)?;
        used.extend(cross_fit.training.keys().copied());
        Some(cross_fit)
    } else {
        None
    };

    // All 5 splits are strictly pairwise disjoint via shared `used`:
    //   1. fit.training (TT-ALS or TT-Cross queries)
    //   2. train_rays (STE training)
    //   3. val_rays (STE validation)
    //   4. cert_domain_rays (finite certification domain where bounded DefectM may be mined)
    //   5. unseen_eval_rays (strictly untouched read-only held-out evaluation; NEVER memorized!)
    let train_rays = sample_disjoint_rays(
        oracle,
        b"optical-mera-ste-train-v1",
        level_seed,
        cfg.ste_train_count,
        &mut used,
    )?;
    let val_rays = sample_disjoint_rays(
        oracle,
        b"optical-mera-ste-val-v1",
        level_seed,
        cfg.ste_val_count,
        &mut used,
    )?;
    let cert_domain_rays = sample_disjoint_rays(
        oracle,
        b"optical-mera-cert-domain-v1",
        level_seed,
        cfg.cert_domain_count,
        &mut used,
    )?;
    let unseen_eval_rays = sample_disjoint_rays(
        oracle,
        b"optical-mera-unseen-eval-v1",
        level_seed,
        cfg.unseen_eval_count,
        &mut used,
    )?;

    let mut fit = if let Some(ref als_samples) = als_train_rays {
        let restarts = cfg.als_restarts.max(1);
        let mut best_fit: Option<Fit> = None;
        let mut best_val_score = u128::MAX;
        for r in 0..restarts {
            let r_seed = level_seed ^ (r as u32).wrapping_mul(0x517C_C1B7);
            let r_ridge = match r {
                0 => cfg.als_ridge,
                1 => (cfg.als_ridge * 0.55).max(5e-3),
                _ => (cfg.als_ridge * 1.6).min(5e-2),
            };
            let cand = fit_tt_als_balanced(als_samples, cfg.als_sweeps, r_ridge, r_seed)?;
            // Select strictly on disjoint `val_rays` (NEVER touches `unseen_eval_rays`!).
            let mut val_score = 0u128;
            for &(k, target) in &val_rays {
                let pred = eval_optical_tt_int(&cand, k)?;
                let hit_mul = if cfg.als_focus_active_box && target[3] > 0 {
                    2u128
                } else {
                    1u128
                };
                for c in 0..RANK {
                    let d = i64::from(target[c] - pred[c]);
                    let w = if c < 3 { 3u128 } else { 1u128 };
                    val_score += hit_mul * w * ((d * d) as u128);
                }
            }
            if val_score < best_val_score {
                best_val_score = val_score;
                best_fit = Some(cand);
            }
        }
        best_fit.ok_or("TT-ALS produced no valid candidate fit")?
    } else {
        fit_opt.take().ok_or("missing TT-Cross fit")?
    };

    // Active-bin integer STE refinement on disjoint train/val splits.
    let (ste_before_val_l1, ste_after_val_l1) =
        fit.refine_integer_ste(&train_rays, &val_rays, cfg.ste_steps)?;

    // 1. Finite-domain certification (`cert_domain_rays`): populate bounded `DefectM` ONLY here
    //    and track TT-only vs DefectM-rescued vs fallback counts explicitly without mixing
    //    `(target, target)` fallback rays into fast-path PSNR!
    let mut defects = BTreeMap::new();
    let mut certified_keys = BTreeSet::new();
    let mut tt_only_certified_count = 0usize;
    let mut defect_rescued_count = 0usize;
    let mut fallback_count = 0usize;
    let mut certified_fast_path_max_lsb = 0i32;
    let mut fast_path_pairs = Vec::with_capacity(cert_domain_rays.len());

    for &(key, target) in &cert_domain_rays {
        let pred = eval_optical_tt_int(&fit, key)?;
        let max_err = (0..RANK)
            .map(|j| (target[j] - pred[j]).abs())
            .max()
            .unwrap_or(0);

        if max_err <= cfg.max_certified_lsb {
            certified_keys.insert(key);
            tt_only_certified_count += 1;
            certified_fast_path_max_lsb = certified_fast_path_max_lsb.max(max_err);
            fast_path_pairs.push((target, pred));
        } else if max_err <= 127 && defects.len() < cfg.max_defects_per_level {
            let delta: [i8; RANK] =
                std::array::from_fn(|j| (target[j] - pred[j]).clamp(-127, 127) as i8);
            let corrected: Sample = std::array::from_fn(|j| pred[j] + i32::from(delta[j]));
            let after_err = (0..RANK)
                .map(|j| (target[j] - corrected[j]).abs())
                .max()
                .unwrap_or(0);
            if after_err <= cfg.max_certified_lsb {
                defects.insert(key, delta);
                certified_keys.insert(key);
                defect_rescued_count += 1;
                certified_fast_path_max_lsb = certified_fast_path_max_lsb.max(after_err);
                fast_path_pairs.push((target, corrected));
            } else {
                fallback_count += 1;
            }
        } else {
            fallback_count += 1;
        }
    }
    let certified_count = tt_only_certified_count + defect_rescued_count;

    // 2. Strictly untouched, read-only held-out evaluation (`unseen_eval_rays`):
    //    NEVER inserted into `defects` or `certified_keys`, measuring honest raw `OpticalTT` generalization!
    let mut unseen_eval_raw_tt_max_lsb = 0i32;
    let mut unseen_eval_tt_only_pass_count = 0usize;
    let mut unseen_raw_pairs = Vec::with_capacity(unseen_eval_rays.len());
    let mut unseen_hit_only_pairs = Vec::new();
    for &(key, target) in &unseen_eval_rays {
        let pred = eval_optical_tt_int(&fit, key)?;
        let max_err = (0..RANK)
            .map(|j| (target[j] - pred[j]).abs())
            .max()
            .unwrap_or(0);
        unseen_eval_raw_tt_max_lsb = unseen_eval_raw_tt_max_lsb.max(max_err);
        if max_err <= cfg.max_certified_lsb {
            unseen_eval_tt_only_pass_count += 1;
        }
        unseen_raw_pairs.push((target, pred));
        if target[3] > 0 {
            unseen_hit_only_pairs.push((target, pred));
        }
    }

    let core_bytes = fit.cores.len();
    let index_bytes = 512usize;
    let lut_bytes = 256usize;
    // Each DefectM slot stores 12 bytes (defect_key: i32, defect_lo: i32, defect_hi: i32).
    let residual_bytes = defects.len().max(1) * 12;
    let cert_bytes = cert_domain_rays.len().div_ceil(8) + DIM + 32;
    let total_bytes = core_bytes + index_bytes + lut_bytes + residual_bytes + cert_bytes;
    // Streaming workgroup SRAM budget: base tile registers (9,776 B) + resident defect slice.
    let workgroup_sram_bytes = BASE_WORKGROUP_SRAM_BYTES + (residual_bytes.min(4096));
    if workgroup_sram_bytes > cfg.max_workgroup_sram_bytes {
        return Err(format!(
            "level {level} workgroup SRAM {workgroup_sram_bytes} B exceeds budget {} B",
            cfg.max_workgroup_sram_bytes
        ));
    }

    let wtt2_words = encode_wtt2_words(&fit, source_sha256)?;
    let mut hasher = Sha256::new();
    hasher.update(b"optical-mera-level-cert-v2");
    hasher.update([level]);
    hasher.update(fit.cores.iter().map(|&b| b as u8).collect::<Vec<_>>());
    hasher.update(fit.shifts.map(|q| q as u8));
    hasher.update((certified_count as u64).to_le_bytes());
    hasher.update((fallback_count as u64).to_le_bytes());
    let bundle = OpticalMeraBundle {
        core_bytes,
        residual_bytes,
        cert_bytes,
        total_bytes,
        max_certified_lsb: cfg.max_certified_lsb,
        certified_count,
        fallback_count,
        eval_total: cert_domain_rays.len(),
        refinement_steps: cfg.ste_steps,
        defects,
        shifts: fit.shifts,
        bundle_sha256: format!("{:x}", hasher.finalize()),
    };

    let certified_fast_path_psnr_db = compute_rgb_psnr_db(&fast_path_pairs);
    let unseen_eval_raw_tt_psnr_db = compute_rgb_psnr_db(&unseen_raw_pairs);
    let unseen_eval_hit_count = unseen_hit_only_pairs.len();
    let unseen_eval_hit_only_raw_tt_psnr_db = compute_rgb_psnr_db(&unseen_hit_only_pairs);
    let unseen_eval_tt_only_rate = if unseen_eval_rays.is_empty() {
        0.0
    } else {
        unseen_eval_tt_only_pass_count as f64 / unseen_eval_rays.len() as f64
    };
    let fallback_rate = if cert_domain_rays.is_empty() {
        1.0
    } else {
        fallback_count as f64 / cert_domain_rays.len() as f64
    };

    Ok(MeraLevelDistill {
        level,
        min_dist_q8,
        max_dist_q8,
        fit,
        wtt2_words,
        bundle,
        ste_before_val_l1,
        ste_after_val_l1,
        tt_only_certified_count,
        defect_rescued_count,
        fallback_count,
        certified_fast_path_max_lsb,
        certified_fast_path_psnr_db,
        unseen_eval_raw_tt_psnr_db,
        unseen_eval_hit_count,
        unseen_eval_hit_only_raw_tt_psnr_db,
        unseen_eval_raw_tt_max_lsb,
        unseen_eval_tt_only_pass_count,
        unseen_eval_tt_only_rate,
        fallback_rate,
        workgroup_sram_bytes,
        index_bytes,
        lut_bytes,
        certified_keys,
        cert_domain_samples: cert_domain_rays,
        unseen_eval_samples: unseen_eval_rays,
    })
}

/// Distill a complete 3-scale `OpticalMera` asset (Level 0 Coarse Far `> 15 m`,
/// Level 1 Mid `2..15 m`, Level 2 Fine Close `< 2 m`) from three scale-matched
/// `OfflineOracle` instances (e.g. `MeshRayOracle` or 200k-leaf `BotanicalRayOracle`).
pub fn distill_optical_mera<O0: OfflineOracle, O1: OfflineOracle, O2: OfflineOracle>(
    oracle_l0: &mut O0,
    oracle_l1: &mut O1,
    oracle_l2: &mut O2,
    source_sha256: &str,
    hull: IntegerSdfHull,
    cfg: &OpticalMeraConfig,
) -> Result<OpticalMeraAsset, String> {
    let l0 = distill_mera_level(oracle_l0, 0, 3840, 65535, source_sha256, cfg)?;
    let l1 = distill_mera_level(oracle_l1, 1, 512, 3840, source_sha256, cfg)?;
    let l2 = distill_mera_level(oracle_l2, 2, 0, 512, source_sha256, cfg)?;

    let workgroup_sram_bytes = l0
        .workgroup_sram_bytes
        .max(l1.workgroup_sram_bytes)
        .max(l2.workgroup_sram_bytes);
    if workgroup_sram_bytes > MAX_HOLO_SRAM_BYTES {
        return Err(format!(
            "OpticalMera workgroup SRAM {workgroup_sram_bytes} B exceeds R3 16,384 B limit"
        ));
    }
    let total_asset_bytes =
        l0.bundle.total_bytes + l1.bundle.total_bytes + l2.bundle.total_bytes;

    let mut hasher = Sha256::new();
    hasher.update(b"optical-mera-3scale-v1");
    hasher.update(cfg.asset_name.as_bytes());
    hasher.update(source_sha256.as_bytes());
    for lv in [&l0, &l1, &l2] {
        hasher.update(lv.bundle.bundle_sha256.as_bytes());
    }
    let asset_sha256 = format!("{:x}", hasher.finalize());

    Ok(OpticalMeraAsset {
        asset_name: cfg.asset_name.clone(),
        module_name: cfg.module_name.clone(),
        kind: cfg.kind,
        primitive_count: cfg.primitive_count,
        source_sha256: source_sha256.to_string(),
        hull,
        levels: [l0, l1, l2],
        workgroup_sram_bytes,
        total_asset_bytes,
        packed_dots_per_ray: PACKED_DOTS_PER_RAY,
        max_certified_lsb: cfg.max_certified_lsb,
        asset_sha256,
    })
}

impl OpticalMeraAsset {
    /// Evaluate a ray at MERA `level` (`0..=2`) with strict S9 invalidation and out-of-family
    /// excursion guard. Any uncertified ray, S9 invalidation, or dynamic excursion executes
    /// `exact_oracle` bit-for-bit (`0 LSB` error) and reports `used_fallback = true`.
    pub fn eval_with_excursion_guard<O: OfflineOracle>(
        &self,
        level: u8,
        key: Ray,
        s9_dirty: bool,
        excursion_detected: bool,
        exact_oracle: &mut O,
    ) -> Result<MeraEvalOutcome, String> {
        let lv = self
            .levels
            .get(usize::from(level))
            .ok_or("invalid MERA level (expected 0..=2)")?;
        if s9_dirty || excursion_detected || !lv.certified_keys.contains(&key) {
            let exact = exact_oracle.sample(key)?;
            return Ok(MeraEvalOutcome {
                sample: exact,
                used_fallback: true,
                used_defect: false,
                level,
            });
        }
        let mut pred = eval_wtt2_words_int(&lv.wtt2_words, key)?;
        let used_defect = if let Some(delta) = lv.bundle.defects.get(&key) {
            for j in 0..RANK {
                pred[j] += i32::from(delta[j]);
            }
            true
        } else {
            false
        };
        Ok(MeraEvalOutcome {
            sample: pred,
            used_fallback: false,
            used_defect,
            level,
        })
    }
}

fn pack_i8x4_le(b: [i8; 4]) -> i32 {
    i32::from_le_bytes([b[0] as u8, b[1] as u8, b[2] as u8, b[3] as u8])
}

fn encode_i32_packed_hex(words: &[i32]) -> String {
    let mut out = String::with_capacity(words.len() * 8);
    for &w in words {
        for byte in w.to_le_bytes() {
            write!(out, "{byte:02x}").unwrap();
        }
    }
    out
}

/// Export a certified 3-scale `OpticalMeraAsset` as a deterministic, self-contained Wrela
/// `.Wrela` integer table module matching `std/optical_tt.Wrela`, `std/observe_holo.Wrela`,
/// and the locked `#199`/`#200` Northlight contract.
pub fn export_wrela_holo_asset(asset: &OpticalMeraAsset) -> Result<WrelaHoloAssetExport, String> {
    if asset.module_name.is_empty()
        || !asset
            .module_name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Err(format!("invalid Wrela module name '{}'", asset.module_name));
    }
    if asset.workgroup_sram_bytes > MAX_HOLO_SRAM_BYTES {
        return Err("cannot export OpticalMera asset exceeding 16,384 B SRAM budget".into());
    }

    // Collect sparse DefectM entries across all 3 levels, sorted ascending by signed i32
    // `(level << 30) | key30` so Wrela binary search over `0..defect_count()` is exact.
    let mut merged_defects: Vec<(i32, i32, i32)> = Vec::new();
    for lv in &asset.levels {
        for (&ray, &delta) in &lv.bundle.defects {
            let key30 = encode(ray)?;
            let tagged = ((u32::from(lv.level) << 30) | key30) as i32;
            let lo = pack_i8x4_le([delta[0], delta[1], delta[2], delta[3]]);
            let hi = pack_i8x4_le([delta[4], delta[5], delta[6], delta[7]]);
            merged_defects.push((tagged, lo, hi));
        }
    }
    merged_defects.sort_by_key(|&(k, _, _)| k);
    let defect_count = merged_defects.len();
    let defect_slot_cap = defect_count.max(1);
    let mut d_keys = Vec::with_capacity(defect_slot_cap);
    let mut d_lo = Vec::with_capacity(defect_slot_cap);
    let mut d_hi = Vec::with_capacity(defect_slot_cap);
    if merged_defects.is_empty() {
        d_keys.push(-1);
        d_lo.push(0);
        d_hi.push(0);
    } else {
        for (k, lo, hi) in merged_defects {
            d_keys.push(k);
            d_lo.push(lo);
            d_hi.push(hi);
        }
    }

    let l0_hex = encode_i32_packed_hex(&asset.levels[0].wtt2_words);
    let l1_hex = encode_i32_packed_hex(&asset.levels[1].wtt2_words);
    let l2_hex = encode_i32_packed_hex(&asset.levels[2].wtt2_words);
    let dk_hex = encode_i32_packed_hex(&d_keys);
    let dlo_hex = encode_i32_packed_hex(&d_lo);
    let dhi_hex = encode_i32_packed_hex(&d_hi);

    let mut src = String::with_capacity(l0_hex.len() * 3 + dk_hex.len() * 3 + 2048);
    writeln!(
        src,
        "// Distilled Phase 42 OpticalMera asset: {} (sourceSha256={}).",
        asset.asset_name, asset.source_sha256
    )
    .unwrap();
    writeln!(
        src,
        "// 3-scale WTT2 OpticalTT banks + sorted signed-i32 DefectM residuals + integer SDF hull."
    )
    .unwrap();
    writeln!(src, "module {} {{", asset.module_name).unwrap();
    writeln!(src, "  index Slot = fin({WTT2_WORDS});").unwrap();
    writeln!(src, "  index DefectSlot = fin({defect_slot_cap});").unwrap();
    writeln!(src, "  field level0_words[Slot] : i32 = packed(\"{l0_hex}\") @world;").unwrap();
    writeln!(src, "  field level1_words[Slot] : i32 = packed(\"{l1_hex}\") @world;").unwrap();
    writeln!(src, "  field level2_words[Slot] : i32 = packed(\"{l2_hex}\") @world;").unwrap();
    writeln!(src, "  field defect_keys[DefectSlot] : i32 = packed(\"{dk_hex}\") @world;").unwrap();
    writeln!(src, "  field defect_lo[DefectSlot] : i32 = packed(\"{dlo_hex}\") @world;").unwrap();
    writeln!(src, "  field defect_hi[DefectSlot] : i32 = packed(\"{dhi_hex}\") @world;").unwrap();
    writeln!(src, "  step asset_kind() -> i32 {{ {} }}", asset.kind as i32).unwrap();
    writeln!(
        src,
        "  step primitive_count() -> i32 {{ {} }}",
        asset.primitive_count.min(i32::MAX as usize)
    )
    .unwrap();
    writeln!(
        src,
        "  step hull_center_x() -> i32 {{ {} }}",
        asset.hull.center_fix16[0]
    )
    .unwrap();
    writeln!(
        src,
        "  step hull_center_y() -> i32 {{ {} }}",
        asset.hull.center_fix16[1]
    )
    .unwrap();
    writeln!(
        src,
        "  step hull_center_z() -> i32 {{ {} }}",
        asset.hull.center_fix16[2]
    )
    .unwrap();
    writeln!(
        src,
        "  step hull_half_x() -> i32 {{ {} }}",
        asset.hull.half_extents_fix16[0]
    )
    .unwrap();
    writeln!(
        src,
        "  step hull_half_y() -> i32 {{ {} }}",
        asset.hull.half_extents_fix16[1]
    )
    .unwrap();
    writeln!(
        src,
        "  step hull_half_z() -> i32 {{ {} }}",
        asset.hull.half_extents_fix16[2]
    )
    .unwrap();
    writeln!(
        src,
        "  step hull_radius() -> i32 {{ {} }}",
        asset.hull.bounding_radius_fix16
    )
    .unwrap();
    writeln!(
        src,
        "  step level_min_dist_q8(lvl: i32) -> i32 {{ if lvl <= 0 {{ {} }} else {{ if lvl == 1 {{ {} }} else {{ {} }} }} }}",
        asset.levels[0].min_dist_q8, asset.levels[1].min_dist_q8, asset.levels[2].min_dist_q8
    )
    .unwrap();
    writeln!(
        src,
        "  step level_max_dist_q8(lvl: i32) -> i32 {{ if lvl <= 0 {{ {} }} else {{ if lvl == 1 {{ {} }} else {{ {} }} }} }}",
        asset.levels[0].max_dist_q8, asset.levels[1].max_dist_q8, asset.levels[2].max_dist_q8
    )
    .unwrap();
    writeln!(src, "  step defect_count() -> i32 {{ {defect_count} }}").unwrap();
    writeln!(
        src,
        "  step max_certified_lsb() -> i32 {{ {} }}",
        asset.max_certified_lsb
    )
    .unwrap();
    writeln!(
        src,
        "  step sram_bytes() -> i32 {{ {} }}",
        asset.workgroup_sram_bytes
    )
    .unwrap();
    writeln!(
        src,
        "  step packed_dots() -> i32 {{ {} }}",
        asset.packed_dots_per_ray
    )
    .unwrap();
    writeln!(src, "}}").unwrap();

    let export_sha256 = format!("{:x}", Sha256::digest(src.as_bytes()));
    Ok(WrelaHoloAssetExport {
        module_name: asset.module_name.clone(),
        wrela_source: src,
        defect_count,
        defect_slot_cap,
        sram_bytes: asset.workgroup_sram_bytes,
        total_asset_bytes: asset.total_asset_bytes,
        source_sha256: asset.source_sha256.clone(),
        export_sha256,
    })
}

/// Verify bit-exact parity between `OpticalMeraAsset`'s `Fit`s and its packed `WTT2` word banks
/// (as exported in `.Wrela` `packed(...)` hex fields) across every held-out evaluation ray.
pub fn verify_wrela_holo_asset_parity(
    asset: &OpticalMeraAsset,
    export: &WrelaHoloAssetExport,
) -> Result<usize, String> {
    let mut checked = 0usize;
    for lv in &asset.levels {
        let field_tag = format!("field level{}_words[Slot] : i32 = packed(\"", lv.level);
        if !export.wrela_source.contains(&field_tag) {
            return Err(format!("exported Wrela source missing {field_tag}"));
        }
        for &(ray, _) in &lv.unseen_eval_samples {
            let from_fit = eval_optical_tt_int(&lv.fit, ray)?;
            let from_wtt2 = eval_wtt2_words_int(&lv.wtt2_words, ray)?;
            if from_fit != from_wtt2 {
                return Err(format!(
                    "WTT2 packed word mismatch at level {} ray {:?}: {:?} != {:?}",
                    lv.level, ray, from_fit, from_wtt2
                ));
            }
            checked += 1;
        }
    }
    Ok(checked)
}

#[cfg(test)]
mod tests {
    use super::*;

    // A nonsymmetric, exactly representable, rank-one integer tensor.
    struct Product;
    impl OfflineOracle for Product {
        fn sample(&mut self, key: Ray) -> Result<Sample, String> {
            let scale = key.iter().map(|x| 1 + (x & 1) as i32).product::<i32>();
            Ok(std::array::from_fn(|d| scale * (d as i32 - 3)))
        }
    }

    #[test]
    fn cross_recovers_disjoint_entries_and_reports_real_calls() {
        let f = Cross::new(&mut Product).fit(1, 29).unwrap();
        assert_eq!(f.cores.len(), 10496);
        assert_eq!(
            f.training.len(),
            f.sweeps.iter().map(|s| s.calls).sum::<usize>()
        );
        assert!(f
            .sweeps
            .iter()
            .all(|s| s.effective_rank.iter().all(|r| *r == 1)));
        assert!(f.sweeps.iter().any(|s| s.queries > s.calls));
        for n in 0..64 {
            let key = std::array::from_fn(|d| 30 + ((n >> d) & 1) as u8);
            assert!(!f.training.contains_key(&key));
            let mut state = [0.; RANK];
            state[0] = 1.;
            let mut start = 0;
            for k in 0..DIM {
                let rows = if k == 0 { 1 } else { RANK };
                state = std::array::from_fn(|j| {
                    let mut sum = 0.;
                    for i in 0..rows {
                        let p = start + (key[k] as usize * rows + i) * RANK + j;
                        sum += state[i] * f.cores[p] as f64;
                    }
                    sum * 2f64.powi(-i32::from(f.shifts[k]))
                });
                start += BINS * rows * RANK;
            }
            assert_eq!(state, Product.sample(key).unwrap().map(f64::from));
        }
    }
    #[test]
    fn pivots_interpolate_rows_and_reject_nonfinite_or_bad_bins() {
        let a: Vec<Row> = (0..128)
            .map(|r| {
                std::array::from_fn(|c| {
                    (((r + 3) * (c + 2) * 7919 + 23 * r * c * c + 31 * r * r * c) % 131) as f64
                        - 65.
                })
            })
            .collect();
        let p = maxvol(a.clone()).unwrap();
        assert_eq!(p.effective, 8);
        assert!(p.peak <= 1.01);
        for (r, x) in p.weights.iter().enumerate() {
            for j in 0..RANK {
                let reconstructed = (0..RANK).map(|k| x[k] * a[p.rows[k]][j]).sum::<f64>();
                assert!((reconstructed - a[r][j]).abs() < 1e-7);
            }
        }
        assert!(maxvol(vec![[f64::NAN; RANK]; 9]).is_err());
        assert!(encode([0, 31, 32, 0, 0, 0]).is_err());
        assert!(quantize(&[[f64::INFINITY; RANK]; 8]).is_err());
    }

    #[test]
    fn integer_optical_tt_ste_refinement_and_honest_fallback_certification() {
        let mut fit = Cross::new(&mut Product).fit(1, 29).unwrap();
        // Cover all 6 axes across {28, 29} (64 rays total, toggling key[5] in {28, 29}).
        let eval_keys: Vec<(Ray, Sample)> = (0..64)
            .map(|n| {
                let k = std::array::from_fn(|d| 28 + ((n >> d) & 1) as u8);
                (k, Product.sample(k).unwrap())
            })
            .collect();
        // Exact integer OpticalTT evaluation matches Product within L_inf <= 2 LSB.
        for &(k, target) in &eval_keys {
            let pred = eval_optical_tt_int(&fit, k).unwrap();
            let err = (0..RANK).map(|j| (target[j] - pred[j]).abs()).max().unwrap();
            assert!(err <= 2, "integer OpticalTT error {err} exceeded 2 LSB");
        }
        // Corrupt ACTIVE terminal-core weights actually read by eval_keys (bins 28 & 29 of core 5).
        let last_start = BINS * RANK + (DIM - 2) * BINS * RANK * RANK;
        let mut corrupted = 0usize;
        for bin in [28usize, 29usize] {
            for i in 0..RANK {
                for j in 0..RANK {
                    let idx = last_start + (bin * RANK + i) * RANK + j;
                    if fit.cores[idx] != 0 {
                        fit.cores[idx] = fit.cores[idx].saturating_sub(6);
                        corrupted += 1;
                    }
                }
            }
        }
        assert!(corrupted > 0, "expected non-zero active weights in bins 28..=29");

        // Split into disjoint train (even indices) and validation (odd indices), both reading bins 28 & 29.
        let train: Vec<_> = eval_keys.iter().step_by(2).copied().collect();
        let val: Vec<_> = eval_keys.iter().skip(1).step_by(2).copied().collect();
        let (before_val, after_val) = fit.refine_integer_ste(&train, &val, 16).unwrap();
        assert!(before_val > 0, "active corruption must produce non-zero validation error");
        assert!(
            after_val < before_val,
            "integer STE refinement must strictly reduce disjoint validation error ({after_val} !< {before_val})"
        );

        // Certify with an injected extreme outlier (+500) -> MUST be counted as exact fallback!
        let mut eval_with_outlier = val.clone();
        eval_with_outlier[0].1[0] += 500;
        let bundle = fit.certify_bundle(&eval_with_outlier, 2, 16).unwrap();
        assert_eq!(bundle.core_bytes, CORE_BYTES);
        assert_eq!(bundle.fallback_count, 1, "uncertified outlier must fall back to exact");
        assert_eq!(bundle.certified_count + bundle.fallback_count, eval_with_outlier.len());
        assert_eq!(
            bundle.total_bytes,
            bundle.core_bytes + bundle.residual_bytes + bundle.cert_bytes
        );

        // Reject out-of-range shift certificate (> 12 or < -2).
        fit.shifts[0] = 13;
        assert!(eval_optical_tt_int(&fit, eval_keys[0].0).is_err());
    }

    #[test]
    fn tt_als_balanced_recovers_disjoint_6d_signal_with_zero_lsb_wtt2_parity() {
        struct Smooth6D;
        impl OfflineOracle for Smooth6D {
            fn sample(&mut self, key: Ray) -> Result<Sample, String> {
                let u = i32::from(key[0]) - 15;
                let v = i32::from(key[1]) - 15;
                let alpha = (255 - (u * u + v * v) / 2).clamp(0, 255);
                let lit = (128 + (i32::from(key[4]) - 15) * 4 + (i32::from(key[5]) - 15) * 3)
                    .clamp(32, 240);
                let view = (200 + (i32::from(key[2]) - 15) * 2 - (i32::from(key[3]) - 15))
                    .clamp(128, 255);
                let r = ((((90 + u * 2) * lit) >> 8) * alpha / 255).clamp(0, 255);
                let g = ((((120 + v * 2) * lit) >> 8) * alpha / 255).clamp(0, 255);
                let b = ((((76 * view) >> 8) * lit >> 8) * alpha / 255).clamp(0, 255);
                let depth = (255 - (alpha * 140) / 255).clamp(0, 255);
                let nx = (128 + (u * 5 * alpha) / 255).clamp(0, 255);
                let ny = (128 + (v * 5 * alpha) / 255).clamp(0, 255);
                let mat = (96 * alpha / 255).clamp(0, 191);
                Ok([r, g, b, alpha, depth, nx, ny, mat])
            }
        }
        let mut oracle = Smooth6D;
        let mut used = BTreeSet::new();
        let train = sample_als_train_rays(&mut oracle, 77, 4096, &mut used).unwrap();
        let unseen =
            sample_disjoint_rays(&mut oracle, b"unit-unseen-v1", 77, 160, &mut used).unwrap();
        let fit = fit_tt_als_balanced(&train, 6, 1.5e-2, 77).unwrap();
        assert_eq!(fit.cores.len(), CORE_BYTES);
        assert!(fit.shifts.iter().all(|&q| (-2..=12).contains(&q)));
        let words = encode_wtt2_words(&fit, "unit-smooth-6d").unwrap();
        let mut pairs = Vec::with_capacity(unseen.len());
        let mut base_pairs = Vec::with_capacity(unseen.len());
        for &(k, target) in &unseen {
            assert!(!fit.training.contains_key(&k));
            let p_fit = eval_optical_tt_int(&fit, k).unwrap();
            let p_wtt = eval_wtt2_words_int(&words, k).unwrap();
            assert_eq!(p_fit, p_wtt);
            pairs.push((target, p_fit));
            base_pairs.push((target, fit.center));
        }
        let psnr = compute_rgb_psnr_db(&pairs);
        let base_psnr = compute_rgb_psnr_db(&base_pairs);
        assert!(
            psnr >= 32.0 && psnr > base_psnr + 8.0,
            "TT-ALS balanced fit should exceed 32 dB and beat baseline by >8 dB (got {psnr:.2} dB vs {base_psnr:.2} dB)"
        );
    }
}
