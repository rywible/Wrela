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
}
