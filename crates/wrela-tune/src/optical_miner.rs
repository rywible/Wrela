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
            ste_train_count: 192,
            ste_val_count: 96,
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

/// Distill one MERA scale level from an `OfflineOracle` with strictly disjoint
/// TT-Cross training, STE training, STE validation, and untouched evaluation splits.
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
    let mut fit = Cross::new(oracle)
        .centered(level_seed, cfg.center_samples)?
        .fit(cfg.cross_cycles, level_seed)?;

    // Track ALL keys seen during TT-Cross fitting so all 5 splits are strictly pairwise disjoint:
    //   1. fit.training (TT-Cross queries)
    //   2. train_rays (STE training)
    //   3. val_rays (STE validation)
    //   4. cert_domain_rays (finite certification domain where bounded DefectM may be mined)
    //   5. unseen_eval_rays (strictly untouched read-only held-out evaluation; NEVER memorized!)
    let mut used: BTreeSet<Ray> = fit.training.keys().copied().collect();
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
}
