//! Offline tensor cross interpolation on a six-dimensional discrete chart.
//!
//! The host treats keys as six integers and responses as eight scalars.
//! Only an actual Wrela cartridge determines geometry, scattering and
//! channel meanings. Fitting uses floating point off the execution path.
//! No result from fitting authorizes skipping an exact sample.
use crate::oracle::{Operation, OracleWorker};
use crate::world::World;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;
use wrela_host::{WrelaHost, WrelaInstance};

pub const DIM: usize = 6;
pub const BINS: usize = 32;
pub const RANK: usize = 8;
pub const CORE_BYTES: usize = BINS * RANK * (1 + (DIM - 1) * RANK);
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
