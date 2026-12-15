//! Phase 30: Untrusted Offline Polyhedral Time-Skewed GPU Stencil Tile Searcher.
//!
//! Architecture boundary (strictly syntax-blind on `.Wrela` source):
//! - Rust searches over 1D/2D/3D `(tileX, tileY, tileZ, K)` temporal-blocking shapes
//!   for stencils (`morton3d` / `neighbors(..., radius: r)`) under the portable
//!   W3C WebGPU `16,384`-byte (`16 KB`) `var<workgroup>` shared-memory limit.
//! - The searcher is completely untrusted: every candidate `PolyTileCert` MUST be
//!   verified in $O(1)$ by the Lean kernel (`wrela-oracle check-poly-tile`), which
//!   alone checks `checkPolyTileCert` and emits the certified pure-integer `AuditWGSL`
//!   double-buffered `var<workgroup>` shader (`emitPolyTiledWgsl`).

use std::path::Path;
use std::process::Command;

/// Portable W3C WebGPU `maxComputeWorkgroupStorageSize` ceiling (16 KiB).
pub const WEBGPU_MAX_WORKGROUP_SRAM_BYTES: u32 = 16_384;

/// Compact polyhedral time-skewed stencil tiling certificate matching
/// `WrelaSpec.PolyTileCert` in `spec/WrelaSpec/DeclPolyTile.lean`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolyTileCert {
    pub grid_x: u32,
    pub grid_y: u32,
    pub grid_z: u32,
    pub tile_x: u32,
    pub tile_y: u32,
    pub tile_z: u32,
    pub halo_radius: u32,
    pub temporal_depth: u32,
    pub declared_halo: u32,
    pub stencil_weight_center: i32,
    pub stencil_weight_nbr: i32,
    pub stencil_shift: u32,
    pub output_tile_stride_x: u32,
    pub output_tile_stride_y: u32,
    pub output_tile_stride_z: u32,
    pub num_storage_buffers: u32,
}

impl PolyTileCert {
    /// Exact padded axis extent (`1` for degenerate `grid == 1 && tile == 1`, else `tile + 2 * halo`).
    pub fn padded_axis(grid: u32, tile: u32, halo: u32) -> u32 {
        if grid == 1 && tile == 1 {
            1
        } else {
            tile.saturating_add(halo.saturating_mul(2))
        }
    }

    /// Exact double-buffered `var<workgroup>` SRAM byte footprint matching `polyTileSharedBytes`.
    pub fn shared_bytes(&self) -> u64 {
        let px = Self::padded_axis(self.grid_x, self.tile_x, self.declared_halo) as u64;
        let py = Self::padded_axis(self.grid_y, self.tile_y, self.declared_halo) as u64;
        let pz = Self::padded_axis(self.grid_z, self.tile_z, self.declared_halo) as u64;
        2u64.saturating_mul(px)
            .saturating_mul(py)
            .saturating_mul(pz)
            .saturating_mul(4)
    }

    /// Exact 3D workgroup grid `(ceil(gx/tx), ceil(gy/ty), ceil(gz/tz))` for true 3D GPU dispatch.
    pub fn workgroup_grid(&self) -> (u32, u32, u32) {
        (
            self.grid_x.div_ceil(self.tile_x.max(1)),
            self.grid_y.div_ceil(self.tile_y.max(1)),
            self.grid_z.div_ceil(self.tile_z.max(1)),
        )
    }

    /// Exact total 3D workgroup count `ceil(gx/tx) * ceil(gy/ty) * ceil(gz/tz)`.
    pub fn total_workgroups(&self) -> u64 {
        let (wx, wy, wz) = self.workgroup_grid();
        (wx as u64).saturating_mul(wy as u64).saturating_mul(wz as u64)
    }
}

/// Stencil problem geometry supplied to the untrusted polyhedral tile searcher.
#[derive(Debug, Clone)]
pub struct PolyTileSearchConfig {
    pub grid_x: u32,
    pub grid_y: u32,
    pub grid_z: u32,
    pub halo_radius: u32,
    pub min_temporal_depth: u32,
    pub max_temporal_depth: u32,
    pub max_sram_bytes: u32,
    pub stencil_weight_center: i32,
    pub stencil_weight_nbr: i32,
    pub stencil_shift: u32,
    pub num_storage_buffers: u32,
}

impl PolyTileSearchConfig {
    /// Canonical 64×64×64 (`262,144`-cell) 3D heat-flux/wave stencil (`r = 1`).
    pub fn standard_3d_64() -> Self {
        Self {
            grid_x: 64,
            grid_y: 64,
            grid_z: 64,
            halo_radius: 1,
            min_temporal_depth: 2,
            max_temporal_depth: 4,
            max_sram_bytes: WEBGPU_MAX_WORKGROUP_SRAM_BYTES,
            stencil_weight_center: 2,
            stencil_weight_nbr: 1,
            stencil_shift: 3,
            num_storage_buffers: 2,
        }
    }
}

/// Result of Lean `wrela-oracle check-poly-tile` certification.
#[derive(Debug, Clone)]
pub struct PolyTileOracleVerdict {
    pub accepted: bool,
    pub shared_bytes: u64,
    pub total_workgroups: u64,
    pub wgsl_source: Option<String>,
    pub raw_json: String,
}

/// Result of searching + Lean-certifying a polyhedral time-skewed stencil schedule.
#[derive(Debug, Clone)]
pub struct CertifiedPolyTilePlan {
    pub cert: PolyTileCert,
    pub shared_bytes: u64,
    pub total_workgroups: u64,
    pub candidates_evaluated: usize,
    pub estimated_vram_traffic_ratio: f64,
    pub wgsl_source: String,
}

/// Search candidates for one axis given grid extent.
fn axis_tile_candidates(grid: u32) -> Vec<u32> {
    if grid <= 1 {
        return vec![1];
    }
    let mut cands = Vec::new();
    for &t in &[1u32, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        if t <= grid {
            cands.push(t);
        }
    }
    if !cands.contains(&grid) && grid <= 1024 {
        cands.push(grid);
    }
    cands
}

/// Heuristic score for an untrusted polyhedral tile candidate:
/// rewards high temporal reuse (`K * useful_cells / padded_cells`), strong workgroup
/// occupancy (`64 <= tx*ty*tz <= 256`), and exact grid divisibility (zero wasted edge lanes).
fn score_candidate(cfg: &PolyTileSearchConfig, cert: &PolyTileCert) -> f64 {
    let px = PolyTileCert::padded_axis(cert.grid_x, cert.tile_x, cert.declared_halo) as f64;
    let py = PolyTileCert::padded_axis(cert.grid_y, cert.tile_y, cert.declared_halo) as f64;
    let pz = PolyTileCert::padded_axis(cert.grid_z, cert.tile_z, cert.declared_halo) as f64;
    let padded_vol = px * py * pz;
    let tile_vol = (cert.tile_x as f64) * (cert.tile_y as f64) * (cert.tile_z as f64);
    let k = cert.temporal_depth as f64;

    // Effective global memory reads+writes per cell-tick compared to untiled (2.0 / tick):
    // Tiled reads `padded_vol` once and writes `tile_vol` once across `K` ticks.
    let vram_saving = (2.0 * k * tile_vol) / (padded_vol + tile_vol);

    // Prefer tiles with >= 256 useful cells so every thread in @workgroup_size(256)
    // performs productive work and amortizes workgroupBarrier() overhead.
    let wg_threads = tile_vol;
    let occ_bonus = if (256.0..=1024.0).contains(&wg_threads) {
        1.25
    } else if (64.0..256.0).contains(&wg_threads) {
        1.0
    } else {
        0.5
    };
    let div_bonus = if cfg.grid_x % cert.tile_x == 0
        && cfg.grid_y % cert.tile_y == 0
        && cfg.grid_z % cert.tile_z == 0
    {
        1.15
    } else {
        0.9
    };

    vram_saving * occ_bonus * div_bonus
}

/// Untrusted offline polyhedral tile-shape & temporal-depth (`K`) search.
/// Returns the best `PolyTileCert` satisfying `shared_bytes <= cfg.max_sram_bytes`
/// plus the total number of candidates evaluated.
pub fn search_best_poly_tile_cert(
    cfg: &PolyTileSearchConfig,
) -> Result<(PolyTileCert, usize, f64), String> {
    if cfg.grid_x == 0 || cfg.grid_y == 0 || cfg.grid_z == 0 || cfg.halo_radius == 0 {
        return Err("grid dimensions and halo_radius must be > 0".to_string());
    }
    let min_k = cfg.min_temporal_depth.max(2);
    let max_k = cfg.max_temporal_depth.max(min_k);
    let sram_cap = cfg.max_sram_bytes.min(WEBGPU_MAX_WORKGROUP_SRAM_BYTES) as u64;

    let mut xs = axis_tile_candidates(cfg.grid_x);
    // A line with exactly one padded cell per lane avoids strip loops and
    // keeps each center value in a register across the temporal steps.
    if cfg.grid_y == 1 && cfg.grid_z == 1 && cfg.halo_radius == 1 {
        for k in min_k..=max_k.min(16) {
            let width = 256 - 2 * k;
            if width <= cfg.grid_x && !xs.contains(&width) {
                xs.push(width);
            }
        }
    }
    let ys = axis_tile_candidates(cfg.grid_y);
    let zs = axis_tile_candidates(cfg.grid_z);

    let mut evaluated = 0usize;
    let mut best: Option<(f64, f64, PolyTileCert)> = None;

    for k in min_k..=max_k {
        let halo = k.saturating_mul(cfg.halo_radius);
        for &tx in &xs {
            for &ty in &ys {
                for &tz in &zs {
                    let wg_vol = tx.saturating_mul(ty).saturating_mul(tz);
                    if wg_vol == 0 || wg_vol > 1024 {
                        continue;
                    }
                    evaluated += 1;
                    let cert = PolyTileCert {
                        grid_x: cfg.grid_x,
                        grid_y: cfg.grid_y,
                        grid_z: cfg.grid_z,
                        tile_x: tx,
                        tile_y: ty,
                        tile_z: tz,
                        halo_radius: cfg.halo_radius,
                        temporal_depth: k,
                        declared_halo: halo,
                        stencil_weight_center: cfg.stencil_weight_center,
                        stencil_weight_nbr: cfg.stencil_weight_nbr,
                        stencil_shift: cfg.stencil_shift,
                        output_tile_stride_x: tx,
                        output_tile_stride_y: ty,
                        output_tile_stride_z: tz,
                        num_storage_buffers: cfg.num_storage_buffers,
                    };
                    if cert.shared_bytes() > sram_cap {
                        continue;
                    }
                    let single_strip = cfg.grid_y == 1 && cfg.grid_z == 1 && cfg.halo_radius == 1
                        && k <= 16 && tx + 2 * halo == 256;
                    let sc = score_candidate(cfg, &cert) * if single_strip { 2.0 } else { 1.0 };
                    let px = PolyTileCert::padded_axis(cert.grid_x, cert.tile_x, cert.declared_halo) as f64;
                    let py = PolyTileCert::padded_axis(cert.grid_y, cert.tile_y, cert.declared_halo) as f64;
                    let pz = PolyTileCert::padded_axis(cert.grid_z, cert.tile_z, cert.declared_halo) as f64;
                    let tile_vol = (tx as f64) * (ty as f64) * (tz as f64);
                    let vram_ratio = (2.0 * (k as f64) * tile_vol) / (px * py * pz + tile_vol);
                    let replace = match &best {
                        None => true,
                        Some((best_sc, _, _)) => sc > *best_sc,
                    };
                    if replace {
                        best = Some((sc, vram_ratio, cert));
                    }
                }
            }
        }
    }

    match best {
        Some((_, ratio, cert)) => Ok((cert, evaluated, ratio)),
        None => Err(format!(
            "no PolyTileCert found for {}x{}x{} (r={}, K in {}..={}) within {} B SRAM",
            cfg.grid_x, cfg.grid_y, cfg.grid_z, cfg.halo_radius, min_k, max_k, sram_cap
        )),
    }
}

/// Submit a `PolyTileCert` (with optional `.Wrela 2.0` `--source` world) to the trusted
/// Lean kernel (`wrela-oracle check-poly-tile`).
pub fn verify_poly_tile_cert_with_source(
    oracle_bin: &Path,
    cert: &PolyTileCert,
    source_path: Option<&Path>,
    emit_wgsl: bool,
) -> Result<PolyTileOracleVerdict, String> {
    let wgsl_tmp = if emit_wgsl {
        let p = std::env::temp_dir().join(format!(
            "wrela_polytile_{}_{}x{}x{}_k{}.wgsl",
            std::process::id(),
            cert.tile_x,
            cert.tile_y,
            cert.tile_z,
            cert.temporal_depth
        ));
        let _ = std::fs::remove_file(&p);
        Some(p)
    } else {
        None
    };

    let mut cmd = Command::new(oracle_bin);
    cmd.arg("check-poly-tile")
        .arg("--gx")
        .arg(cert.grid_x.to_string())
        .arg("--gy")
        .arg(cert.grid_y.to_string())
        .arg("--gz")
        .arg(cert.grid_z.to_string())
        .arg("--tx")
        .arg(cert.tile_x.to_string())
        .arg("--ty")
        .arg(cert.tile_y.to_string())
        .arg("--tz")
        .arg(cert.tile_z.to_string())
        .arg("--r")
        .arg(cert.halo_radius.to_string())
        .arg("--k")
        .arg(cert.temporal_depth.to_string())
        .arg("--halo")
        .arg(cert.declared_halo.to_string())
        .arg("--sx")
        .arg(cert.output_tile_stride_x.to_string())
        .arg("--sy")
        .arg(cert.output_tile_stride_y.to_string())
        .arg("--sz")
        .arg(cert.output_tile_stride_z.to_string())
        .arg("--wc")
        .arg(cert.stencil_weight_center.to_string())
        .arg("--wn")
        .arg(cert.stencil_weight_nbr.to_string())
        .arg("--shift")
        .arg(cert.stencil_shift.to_string())
        .arg("--bufs")
        .arg(cert.num_storage_buffers.to_string());

    if let Some(sp) = source_path {
        cmd.arg("--source").arg(sp);
    }
    if let Some(ref p) = wgsl_tmp {
        cmd.arg("--wgsl-out").arg(p);
    }

    let out = cmd
        .output()
        .map_err(|e| format!("failed to spawn wrela-oracle check-poly-tile: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let v: serde_json::Value = serde_json::from_str(&stdout).map_err(|e| {
        format!(
            "invalid JSON from wrela-oracle check-poly-tile (status {:?}): {e}: {stdout}",
            out.status.code()
        )
    })?;
    let accepted = v["accepted"].as_bool().unwrap_or(false);
    let shared_bytes = v["sharedBytes"].as_u64().unwrap_or(0);
    let total_workgroups = v["totalWorkgroups"].as_u64().unwrap_or(0);

    let wgsl_source = if accepted {
        if let Some(ref p) = wgsl_tmp {
            let txt = std::fs::read_to_string(p)
                .map_err(|e| format!("failed to read Lean-emitted poly-tile WGSL: {e}"))?;
            let _ = std::fs::remove_file(p);
            Some(txt)
        } else {
            None
        }
    } else {
        if let Some(ref p) = wgsl_tmp {
            let _ = std::fs::remove_file(p);
        }
        None
    };

    Ok(PolyTileOracleVerdict {
        accepted,
        shared_bytes,
        total_workgroups,
        wgsl_source,
        raw_json: stdout,
    })
}

/// Submit a `PolyTileCert` to the trusted Lean kernel (`wrela-oracle check-poly-tile`).
/// When accepted and `emit_wgsl = true`, returns the Lean-emitted pure-integer `AuditWGSL` shader.
pub fn verify_poly_tile_cert(
    oracle_bin: &Path,
    cert: &PolyTileCert,
    emit_wgsl: bool,
) -> Result<PolyTileOracleVerdict, String> {
    verify_poly_tile_cert_with_source(oracle_bin, cert, None, emit_wgsl)
}

/// Full untrusted-search → Lean-certification pipeline for a polyhedral stencil schedule.
pub fn search_and_certify_poly_tile(
    oracle_bin: &Path,
    cfg: &PolyTileSearchConfig,
) -> Result<CertifiedPolyTilePlan, String> {
    let (cert, evaluated, ratio) = search_best_poly_tile_cert(cfg)?;
    let verdict = verify_poly_tile_cert(oracle_bin, &cert, true)?;
    if !verdict.accepted {
        return Err(format!(
            "Lean kernel rejected searched PolyTileCert: {}",
            verdict.raw_json
        ));
    }
    let wgsl_source = verdict
        .wgsl_source
        .ok_or_else(|| "Lean accepted PolyTileCert but did not emit WGSL".to_string())?;
    Ok(CertifiedPolyTilePlan {
        cert,
        shared_bytes: verdict.shared_bytes,
        total_workgroups: verdict.total_workgroups,
        candidates_evaluated: evaluated,
        estimated_vram_traffic_ratio: ratio,
        wgsl_source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn searches_valid_3d_64_tile_within_16kb_sram() {
        let cfg = PolyTileSearchConfig::standard_3d_64();
        let (cert, evaluated, ratio) = search_best_poly_tile_cert(&cfg).expect("3D 64^3 search");
        assert!(evaluated >= 10);
        assert!(cert.temporal_depth >= 2);
        assert!(cert.declared_halo >= cert.temporal_depth * cert.halo_radius);
        assert!(
            cert.shared_bytes() <= WEBGPU_MAX_WORKGROUP_SRAM_BYTES as u64,
            "shared_bytes={} exceeded 16KB",
            cert.shared_bytes()
        );
        assert!(ratio > 0.5);
    }

    #[test]
    fn searches_valid_1d_and_2d_tiles_within_16kb_sram() {
        let cfg_1d = PolyTileSearchConfig {
            grid_x: 1024,
            grid_y: 1,
            grid_z: 1,
            halo_radius: 1,
            min_temporal_depth: 2,
            max_temporal_depth: 4,
            max_sram_bytes: WEBGPU_MAX_WORKGROUP_SRAM_BYTES,
            stencil_weight_center: 2,
            stencil_weight_nbr: 1,
            stencil_shift: 3,
            num_storage_buffers: 2,
        };
        let (c1, _, _) = search_best_poly_tile_cert(&cfg_1d).expect("1D search");
        assert_eq!(c1.tile_y, 1);
        assert_eq!(c1.tile_z, 1);
        assert!(c1.shared_bytes() <= WEBGPU_MAX_WORKGROUP_SRAM_BYTES as u64);

        let cfg_2d = PolyTileSearchConfig {
            grid_x: 128,
            grid_y: 128,
            grid_z: 1,
            halo_radius: 1,
            min_temporal_depth: 2,
            max_temporal_depth: 4,
            max_sram_bytes: WEBGPU_MAX_WORKGROUP_SRAM_BYTES,
            stencil_weight_center: 2,
            stencil_weight_nbr: 1,
            stencil_shift: 3,
            num_storage_buffers: 2,
        };
        let (c2, _, _) = search_best_poly_tile_cert(&cfg_2d).expect("2D search");
        assert_eq!(c2.tile_z, 1);
        assert!(c2.shared_bytes() <= WEBGPU_MAX_WORKGROUP_SRAM_BYTES as u64);
    }
}
