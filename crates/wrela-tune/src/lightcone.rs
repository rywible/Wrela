//! Phase 15 Part A: Relativistic Light-Cone Async Scheduler (`build_lightcone_schedule`).
//!
//! Untrusted offline clusterer & certificate builder for 3D Morton-indexed cellular worlds:
//! - Clusters active 3D cells using ultrametric Morton LCA depth (`clz(m1 ^ m2)`),
//! - Computes exact pairwise Chebyshev separation between active clusters and sleeping regions,
//! - Emits certified async fast-forward horizons `k` validated by `check_lightcone_cert`
//!   (mirroring Lean `WrelaSpec.checkLightConeCert` / `light_cone_commutes` /
//!   `sleeping_region_o1_skip`).
//!
//! 100% syntax-blind and semantics-blind on `.Wrela` source.

use crate::frontier_geom::morton3d_encode;

/// 3D discrete lattice coordinate `(x, y, z)` with 10-bit components (`0..1023`).
pub type CellCoord = (u32, u32, u32);

/// Exact 30-bit 3D Morton code matching Lean `WrelaSpec.mortonOfCell`.
pub fn morton_of_cell(c: CellCoord) -> u32 {
    morton3d_encode(c.0 & 0x3ff, c.1 & 0x3ff, c.2 & 0x3ff, 10)
}

/// Ultrametric octree LCA depth via `clz(m1 ^ m2)` (`0` if equal, `1..=10` otherwise),
/// matching Lean `WrelaSpec.mortonLcaDepth`.
pub fn morton_lca_depth(a: CellCoord, b: CellCoord) -> u32 {
    let diff = morton_of_cell(a) ^ morton_of_cell(b);
    if diff == 0 {
        return 0;
    }
    let msb = 31 - diff.leading_zeros();
    (msb / 3) + 1
}

/// Chebyshev (`L_∞`) distance over 10-bit coordinates matching Lean `WrelaSpec.chebyshevDist`.
pub fn chebyshev_dist(a: CellCoord, b: CellCoord) -> u32 {
    let dx = (a.0 & 0x3ff).abs_diff(b.0 & 0x3ff);
    let dy = (a.1 & 0x3ff).abs_diff(b.1 & 0x3ff);
    let dz = (a.2 & 0x3ff).abs_diff(b.2 & 0x3ff);
    dx.max(dy).max(dz)
}

/// Pairwise light-cone separation certificate mirroring Lean `WrelaSpec.LightConeCert`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LightConeCert {
    pub cells_a: Vec<CellCoord>,
    pub cells_b: Vec<CellCoord>,
    pub r_step: u32,
    pub horizon: u32,
}

/// Decidable checker mirroring Lean `WrelaSpec.checkLightConeCert`:
/// `horizon > 0` and every `(a, b) ∈ A × B` satisfies `dist(a, b) > 2 * r_step * horizon`.
pub fn check_lightcone_cert(cert: &LightConeCert) -> bool {
    if cert.horizon == 0 {
        return false;
    }
    let threshold = 2u64 * (cert.r_step as u64) * (cert.horizon as u64);
    for &a in &cert.cells_a {
        for &b in &cert.cells_b {
            if (chebyshev_dist(a, b) as u64) <= threshold {
                return false;
            }
        }
    }
    true
}

/// One spatial cluster grouped by Morton octree LCA prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LightConeCluster {
    pub id: usize,
    pub morton_prefix: u32,
    pub cells: Vec<CellCoord>,
}

/// Certified asynchronous tick schedule produced by `build_lightcone_schedule`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsyncSchedule {
    pub r_step: u32,
    /// Provably safe asynchronous fast-forward horizon `k` (`0` if lockstep is required).
    pub safe_horizon: u32,
    pub active_clusters: Vec<LightConeCluster>,
    pub skipped_sleeping_cells: Vec<CellCoord>,
    /// Sleeping cells within `<= r_step * safe_horizon` of an active cluster (cannot be skipped).
    pub boundary_sleeping_cells: Vec<CellCoord>,
    pub pairwise_certs: Vec<LightConeCert>,
}

impl AsyncSchedule {
    /// Verify every pairwise active-cluster certificate (complete coverage of all pairs!)
    /// AND sleeping-region causal separation.
    pub fn verify(&self) -> bool {
        if self.safe_horizon == 0 {
            return self.pairwise_certs.is_empty();
        }
        let n = self.active_clusters.len();
        let expected_pairs = n * n.saturating_sub(1) / 2;
        if self.pairwise_certs.len() != expected_pairs {
            return false;
        }
        let mut idx = 0usize;
        for i in 0..n {
            for j in (i + 1)..n {
                let cert = &self.pairwise_certs[idx];
                if cert.r_step != self.r_step
                    || cert.horizon != self.safe_horizon
                    || cert.cells_a != self.active_clusters[i].cells
                    || cert.cells_b != self.active_clusters[j].cells
                    || !check_lightcone_cert(cert)
                {
                    return false;
                }
                idx += 1;
            }
        }
        // Check O(1) sleeping region separation: dist(R, Active) > r_step * k
        let sleep_thresh = (self.r_step as u64) * (self.safe_horizon as u64);
        for &s in &self.skipped_sleeping_cells {
            for cl in &self.active_clusters {
                for &a in &cl.cells {
                    if (chebyshev_dist(s, a) as u64) <= sleep_thresh {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Cluster active 3D cells by Morton `clz(m1 ^ m2)` octree LCA depth (`<= max_cluster_depth`),
/// compute the maximum provably safe asynchronous horizon `k`, and emit certified schedules.
pub fn build_lightcone_schedule(
    active_cells: &[CellCoord],
    sleeping_cells: &[CellCoord],
    r_step: u32,
    max_cluster_depth: u32,
    horizon_cap: u32,
) -> AsyncSchedule {
    if active_cells.is_empty() {
        return AsyncSchedule {
            r_step,
            safe_horizon: horizon_cap,
            active_clusters: Vec::new(),
            skipped_sleeping_cells: sleeping_cells.to_vec(),
            boundary_sleeping_cells: Vec::new(),
            pairwise_certs: Vec::new(),
        };
    }

    // 1. Sort active cells by 30-bit Morton key and cluster by `clz(m1 ^ m2)` LCA depth.
    let mut sorted: Vec<(u32, CellCoord)> = active_cells
        .iter()
        .copied()
        .map(|c| (morton_of_cell(c), c))
        .collect();
    sorted.sort_unstable_by_key(|&(m, _)| m);
    sorted.dedup_by_key(|&mut (_, c)| c);

    let shift = (max_cluster_depth.min(10)) * 3;
    let mut clusters: Vec<LightConeCluster> = Vec::new();
    for (m, c) in sorted {
        let prefix = if shift >= 30 { 0 } else { m >> shift };
        if let Some(last) = clusters.last_mut() {
            let same_subtree = last
                .cells
                .first()
                .map(|&rep| morton_lca_depth(rep, c) <= max_cluster_depth)
                .unwrap_or(false);
            if same_subtree && last.morton_prefix == prefix {
                last.cells.push(c);
                continue;
            }
        }
        let id = clusters.len();
        clusters.push(LightConeCluster {
            id,
            morton_prefix: prefix,
            cells: vec![c],
        });
    }

    // 2. Compute minimum Chebyshev separation between all distinct active clusters.
    let mut safe_k = horizon_cap;
    if r_step > 0 {
        for i in 0..clusters.len() {
            for j in (i + 1)..clusters.len() {
                let mut min_d = u32::MAX;
                for &a in &clusters[i].cells {
                    for &b in &clusters[j].cells {
                        min_d = min_d.min(chebyshev_dist(a, b));
                    }
                }
                let max_k_pair = if min_d == 0 {
                    0
                } else {
                    (min_d - 1) / (2 * r_step)
                };
                safe_k = safe_k.min(max_k_pair);
            }
        }
    }

    // 3. Partition sleeping cells into provably O(1)-skippable (`dist > r_step * k`) vs boundary.
    let mut skippable = Vec::new();
    let mut boundary_sleeping = Vec::new();
    let sleep_thresh = (r_step as u64) * (safe_k as u64);
    for &s in sleeping_cells {
        let mut min_d = u32::MAX;
        for cl in &clusters {
            for &a in &cl.cells {
                min_d = min_d.min(chebyshev_dist(s, a));
            }
        }
        if (min_d as u64) > sleep_thresh {
            skippable.push(s);
        } else {
            boundary_sleeping.push(s);
        }
    }

    // 4. Emit pairwise `LightConeCert`s for all active cluster pairs when `safe_k > 0`.
    let mut certs = Vec::new();
    if safe_k > 0 {
        for i in 0..clusters.len() {
            for j in (i + 1)..clusters.len() {
                certs.push(LightConeCert {
                    cells_a: clusters[i].cells.clone(),
                    cells_b: clusters[j].cells.clone(),
                    r_step,
                    horizon: safe_k,
                });
            }
        }
    }

    AsyncSchedule {
        r_step,
        safe_horizon: safe_k,
        active_clusters: clusters,
        skipped_sleeping_cells: skippable,
        boundary_sleeping_cells: boundary_sleeping,
        pairwise_certs: certs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn clusters_64_room_sparse_world_and_certifies_horizon() {
        // 64 rooms laid out on a 4x4x4 macro-grid with spacing 16 cells per room:
        // Room (0,0,0) and Room (3,3,3) are active; the other 62 rooms are sleeping!
        let mut active = Vec::new();
        let mut sleeping = Vec::new();
        for rx in 0..4u32 {
            for ry in 0..4u32 {
                for rz in 0..4u32 {
                    let base = (rx * 16, ry * 16, rz * 16);
                    if (rx == 0 && ry == 0 && rz == 0) || (rx == 3 && ry == 3 && rz == 3) {
                        for dx in 0..2 {
                            active.push((base.0 + dx, base.1, base.2));
                        }
                    } else {
                        sleeping.push(base);
                    }
                }
            }
        }

        let sched = build_lightcone_schedule(&active, &sleeping, 1, 2, 8);
        assert_eq!(sched.active_clusters.len(), 2);
        assert_eq!(sched.safe_horizon, 8);
        assert_eq!(sched.skipped_sleeping_cells.len(), 62);
        assert_eq!(sched.pairwise_certs.len(), 1);
        assert!(sched.verify());

        // Negative witness: horizon 24 violates `2 * 1 * 24 = 48 >= dist = 47`!
        let mut bad_cert = sched.pairwise_certs[0].clone();
        bad_cert.horizon = 24;
        assert!(!check_lightcone_cert(&bad_cert));
    }

    #[test]
    fn async_matches_lockstep_bit_exact_when_certified() {
        // Two separated active rooms at x={0,1} and x={12,13} (aligned 2x2x2 Morton leaves),
        // quiescent elsewhere. Min distance = 11 > 2 * 1 * 4 = 8!
        let active_a = vec![(0, 0, 0), (1, 0, 0)];
        let active_b = vec![(12, 0, 0), (13, 0, 0)];
        let mut all_active = active_a.clone();
        all_active.extend_from_slice(&active_b);
        let sched = build_lightcone_schedule(&all_active, &[(6, 0, 0)], 1, 1, 4);
        assert_eq!(sched.active_clusters.len(), 2);
        assert_eq!(sched.safe_horizon, 4);
        assert!(sched.verify());

        let step = |w: &BTreeMap<CellCoord, i64>, p: CellCoord| -> i64 {
            if !(p.1 == 0 && p.2 == 0 && (p.0 <= 1 || (12..=13).contains(&p.0))) {
                return *w.get(&p).unwrap_or(&0);
            }
            let cur = *w.get(&p).unwrap_or(&0);
            let xm = if p.0 > 0 { (p.0 - 1, 0, 0) } else { p };
            let xp = (p.0 + 1, 0, 0);
            cur + *w.get(&xm).unwrap_or(&0) + *w.get(&xp).unwrap_or(&0)
        };

        let mut init = BTreeMap::new();
        init.insert((0, 0, 0), 3);
        init.insert((13, 0, 0), 5);

        let coords: Vec<CellCoord> = vec![(0, 0, 0), (1, 0, 0), (6, 0, 0), (12, 0, 0), (13, 0, 0)];
        // Lockstep k=4 ticks across all cells
        let mut lockstep = init.clone();
        for _ in 0..4 {
            let mut next = lockstep.clone();
            for &c in &coords {
                next.insert(c, step(&lockstep, c));
            }
            lockstep = next;
        }
        // Async: fast-forward cluster A for 4 ticks, then cluster B for 4 ticks, skipping sleeping!
        let mut async_w = init.clone();
        for cl in &sched.active_clusters {
            for _ in 0..sched.safe_horizon {
                let mut next = async_w.clone();
                for &c in &cl.cells {
                    next.insert(c, step(&async_w, c));
                }
                async_w = next;
            }
        }

        for &c in &coords {
            assert_eq!(async_w.get(&c).copied().unwrap_or(0), lockstep.get(&c).copied().unwrap_or(0));
        }
    }
}
