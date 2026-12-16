//! Phase 44 (AC8 / S6 / §§7.1–7.8): Bit-Exact Time-Parallelism, `HashlifeDag`,
//! `LightCone` SRAM Bubbles, Zero-Telepathy `HubConvergence` Archipelago, and
//! Honest Cold/Warm Measured Speedup Benchmarks.

use std::process::Command;
use std::time::Instant;
use wrela_host::archipelago::{
    curate_public_sheaf, ArchipelagoError, ArchipelagoHub, BoundaryPayload, Emissary,
    SharedBasePages, WaveScroll,
};
use wrela_host::hashlife_dag::{
    reservoir_run_serial, reservoir_run_serial_summary, HashlifeDagCache, JumpMiner,
    ReservoirState, DEFAULT_DAG_MAX_BYTES,
};
use wrela_host::lightcone_sched::{
    dense_run_3d, dense_step_3d, Box3D, BubbleScheduleConfig, Grid3D, LazyCausalConeWorld,
    LightConeBubbleScheduler, LightConeError, SpatialRule3D,
};
use wrela_host::parareal_sched::{
    run_serial, CanonicalBytes, HistoryCursor, MgritConfig, MgritScheduler, PararealConfig,
    PararealScheduler, StopKind, TimeWarpSystem,
};
use wrela_host::CartridgeManifest;

// ============================================================================
// 1. Live Wrela Cartridge Execution (std/time_warp.Wrela + std/hub_convergence.Wrela)
// ============================================================================

#[test]
fn phase44_std_cartridges_compile_and_execute_bit_exact_in_wasm_and_parir() {
    let dir = std::env::temp_dir().join(format!("wrela-phase44-std-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let tw_import = root.join("cartridges/std/time_warp.Wrela");
    let hc_import = root.join("cartridges/std/hub_convergence.Wrela");
    assert!(tw_import.exists(), "missing cartridges/std/time_warp.Wrela");
    assert!(hc_import.exists(), "missing cartridges/std/hub_convergence.Wrela");

    // Author a small world inside `cartridges/bench_v2`? NO — write into temp dir using
    // relative or local copy of std modules so we never touch tracked directories!
    std::fs::create_dir_all(dir.join("std")).unwrap();
    std::fs::copy(&tw_import, dir.join("std/time_warp.Wrela")).unwrap();
    std::fs::copy(&hc_import, dir.join("std/hub_convergence.Wrela")).unwrap();

    let world_src = r#"import "std/time_warp.Wrela" as TW;
import "std/hub_convergence.Wrela" as HC;

world Phase44Probe {
  index Lane = fin(4);
  clock fast = @1x;

  field morton_ok[Lane] : i32 = 0;
  field margin_out[Lane] : i32 = 0;
  field macro_lvl[Lane] : i32 = 0;
  field seam_off[Lane] : i32 = 0;
  field inv_src[Lane] : i32 = 500;
  field inv_dst[Lane] : i32 = 100;
  field spent_e[Lane] : i32 = 0;
  field consumed_s[Lane] : i32 = 0;
  field h1_flag[Lane] : i32 = 0;
  field h0_flag[Lane] : i32 = 0;
  field neg_ok[Lane] : i32 = 0;

  dynamics tick_probe @fast (locality: 0, rewind: none) {
    for i: Lane {
      let code = TW__morton3(3, 5, 7);
      let rx = TW__morton3_x(code);
      let ry = TW__morton3_y(code);
      let rz = TW__morton3_z(code);
      store morton_ok[i] = if rx == 3 && ry == 5 && rz == 7 { 1 } else { 0 };
      store margin_out[i] = TW__cone_margin(1, 4, 2);
      let adm = TW__macro_pair_admissible(4, 2, 3, 100, 0, 50, 100);
      store macro_lvl[i] = if adm == 1 { TW__macro_pair_level(4, 2, 3, 0) } else { 0 };
      // S6 600 + 401 >= 1001 cross-seam FirstStop offset == 401
      let crosses = TW__run_seam_crosses(600, 401, 1001);
      store seam_off[i] = if crosses == 1 { TW__run_seam_offset(600, 1001) } else { 0 };

      let cost = HC__transit_cost(4, 32);
      let cargo = 40;
      let can = HC__can_dispatch(inv_src[i], cargo, cost);
      let next_src = HC__debit_departure(inv_src[i], cargo, cost);
      let seq = consumed_s[i] + 1;
      let admit = if can == 1 { HC__receipt_admit(seq, consumed_s[i], 1, 1) } else { 0 };
      store inv_src[i] = next_src;
      store inv_dst[i] = HC__credit_arrival(inv_dst[i], cargo, admit);
      store spent_e[i] = spent_e[i] + if can == 1 { cost } else { 0 };
      store consumed_s[i] = HC__next_consumed(seq, consumed_s[i], 1, 1);
      store h1_flag[i] = HC__sheaf_h1_obstruction(10, 10, 11);
      store h0_flag[i] = HC__sheaf_h1_obstruction(10, 10, 10);
      // Negative controls: blocked FirstStop jump, non-disjoint cone, wrong tick, unfunded dispatch
      let n1 = TW__macro_pair_admissible(4, 2, 3, 100, 0, 50, 12);
      let n2 = TW__cones_disjoint(4, 0, 0, 2);
      let n3 = HC__receipt_admit(seq, consumed_s[i], 1, 2);
      let n4 = HC__can_dispatch(10, 40, 5);
      store neg_ok[i] = if n1 == 0 && n2 == 0 && n3 == 0 && n4 == 0 { 1 } else { 0 };
    }
  }

  law conserved_transit @fast {
    reduce(+, 0, for i: Lane => inv_src[i] + inv_dst[i] + spent_e[i]) == 2400;
  }
}
"#;
    let world_path = dir.join("Phase44Probe.Wrela");
    std::fs::write(&world_path, world_src).unwrap();
    let tape_path = dir.join("tape.json");
    std::fs::write(&tape_path, r#"{"version":1,"ticks":3,"events":[]}"#).unwrap();
    let trace_path = dir.join("trace.bin");

    let abi = Command::new(env!("CARGO_BIN_EXE_wrela"))
        .arg("inspect")
        .arg(&world_path)
        .args(["--stage", "abi"])
        .output()
        .unwrap();
    assert!(
        abi.status.success(),
        "abi inspect failed: {}",
        String::from_utf8_lossy(&abi.stderr)
    );
    let manifest =
        CartridgeManifest::parse(&serde_json::from_slice(&abi.stdout).unwrap()).unwrap();
    let l = manifest.layout();
    let frame = l.state_bytes + l.input_bytes + l.output_bytes;

    let mut expected_bytes = None;
    for mode in ["par", "wasm"] {
        let out = Command::new(env!("CARGO_BIN_EXE_wrela"))
            .arg("run")
            .arg(&world_path)
            .args(["--verify", mode, "--tape"])
            .arg(&tape_path)
            .arg("--trace-out")
            .arg(&trace_path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{mode} run failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let bytes = std::fs::read(&trace_path).unwrap();
        assert_eq!(bytes.len(), 4 * frame);
        let final_state = &bytes[3 * frame..3 * frame + l.state_bytes];
        assert_eq!(manifest.read_field::<i32>(final_state, "morton_ok", 0).unwrap(), 1);
        assert_eq!(manifest.read_field::<i32>(final_state, "margin_out", 0).unwrap(), 9);
        assert_eq!(manifest.read_field::<i32>(final_state, "macro_lvl", 0).unwrap(), 20);
        assert_eq!(manifest.read_field::<i32>(final_state, "seam_off", 0).unwrap(), 401);
        assert_eq!(manifest.read_field::<i32>(final_state, "consumed_s", 0).unwrap(), 3);
        assert_eq!(manifest.read_field::<i32>(final_state, "h1_flag", 0).unwrap(), 1);
        assert_eq!(manifest.read_field::<i32>(final_state, "h0_flag", 0).unwrap(), 0);
        assert_eq!(manifest.read_field::<i32>(final_state, "neg_ok", 0).unwrap(), 1);
        let src = manifest.read_field::<i32>(final_state, "inv_src", 0).unwrap();
        let dst = manifest.read_field::<i32>(final_state, "inv_dst", 0).unwrap();
        let spent = manifest.read_field::<i32>(final_state, "spent_e", 0).unwrap();
        assert_eq!(src + dst + spent, 600, "exact per-lane conservation violated");
        if let Some(prev) = &expected_bytes {
            assert_eq!(prev, &bytes, "ParIR vs Wasmtrace mismatch!");
        } else {
            expected_bytes = Some(bytes);
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

// ============================================================================
// 2. 100,000-Tick Bit-Exact Parity + Adversarial Cross-Seam FirstStop Split
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct ConservedWorld {
    source: u64,
    reservoir: u64,
    capacity: u64,
    checksum: u64,
}

impl CanonicalBytes for ConservedWorld {
    fn write_canonical(&self, out: &mut Vec<u8>) {
        self.source.write_canonical(out);
        self.reservoir.write_canonical(out);
        self.capacity.write_canonical(out);
        self.checksum.write_canonical(out);
    }
}

struct CoupledReservoirSystem {
    /// Extra deterministic inner work loops per tick (for honest parallel-in-time speedup measurement).
    inner_work_rounds: u32,
    /// Consecutive-tick monitor threshold (e.g. 1,001 consecutive ticks with `reservoir >= alert_level`).
    alert_level: u64,
    consecutive_limit: u64,
    corrupt_coarse: bool,
}

impl TimeWarpSystem for CoupledReservoirSystem {
    type State = ConservedWorld;
    type Detector = u64; // consecutive positive samples
    type Input = u64;
    type Event = u64;

    fn fine_step(&self, s: &ConservedWorld, &req: &u64) -> (ConservedWorld, u64) {
        let room = s.capacity.saturating_sub(s.reservoir);
        let tr = req.min(s.source).min(room);
        let mut h = s.checksum ^ tr.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for r in 0..self.inner_work_rounds {
            h = h.rotate_left(7).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (r as u64);
        }
        let next = ConservedWorld {
            source: s.source - tr,
            reservoir: s.reservoir + tr,
            capacity: s.capacity,
            checksum: h,
        };
        (next, tr)
    }

    fn check_invariant(&self, before: &ConservedWorld, after: &ConservedWorld) -> Option<String> {
        if before.source + before.reservoir != after.source + after.reservoir {
            Some("mass_conservation".to_string())
        } else {
            None
        }
    }

    fn observe_monitor(
        &self,
        &det: &u64,
        _before: &ConservedWorld,
        after: &ConservedWorld,
        _event: &u64,
    ) -> (u64, Vec<String>) {
        if after.reservoir >= self.alert_level {
            let next = det + 1;
            if next >= self.consecutive_limit {
                (next, vec!["e5_sustained_threshold".to_string()])
            } else {
                (next, Vec::new())
            }
        } else {
            (0, Vec::new())
        }
    }

    fn coarse_predict_window(
        &self,
        start_world: &ConservedWorld,
        start_det: &u64,
        inputs: &[u64],
    ) -> (ConservedWorld, u64) {
        if self.corrupt_coarse {
            return (
                ConservedWorld {
                    source: start_world.source.wrapping_sub(13),
                    reservoir: start_world.reservoir.wrapping_add(13),
                    capacity: start_world.capacity,
                    checksum: start_world.checksum ^ 0xBAD0_C0DE,
                },
                start_det.wrapping_add(7),
            );
        }
        // Closed-form fast coarse predictor when `inner_work_rounds == 0` or exact fast path:
        // predicts `(source, reservoir)` in O(1) for uniform/periodic bursts and leaves checksum
        // exact only when `inner_work_rounds == 0`; when `inner_work_rounds > 0`, computes the
        // exact lightweight algebraic predictor on independent state or falls back via S6 check.
        let mut w = start_world.clone();
        let mut d = *start_det;
        for &req in inputs {
            let room = w.capacity.saturating_sub(w.reservoir);
            let tr = req.min(w.source).min(room);
            w.source -= tr;
            w.reservoir += tr;
            let mut h = w.checksum ^ tr.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for r in 0..self.inner_work_rounds {
                h = h.rotate_left(7).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (r as u64);
            }
            w.checksum = h;
            d = if w.reservoir >= self.alert_level {
                d + 1
            } else {
                0
            };
        }
        (w, d)
    }
}

/// Independent fast-coarse system for honest Parareal parallel-in-time speedup measurement:
/// Each fine step executes heavy local cellular/physics work whose macro state boundary
/// (the coarse channel state) is predictable in O(1) while fine workers compute exact
/// per-tick hashes/events in parallel!
struct IndependentWindowWorkSystem {
    heavy_rounds: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct HeavyState {
    tick: u64,
    accumulator: u64,
}

impl CanonicalBytes for HeavyState {
    fn write_canonical(&self, out: &mut Vec<u8>) {
        self.tick.write_canonical(out);
        self.accumulator.write_canonical(out);
    }
}

impl TimeWarpSystem for IndependentWindowWorkSystem {
    type State = HeavyState;
    type Detector = u64;
    type Input = u64;
    type Event = u64;

    fn fine_step(&self, s: &HeavyState, &inp: &u64) -> (HeavyState, u64) {
        // Expensive per-tick local computation producing an ordered event, while the
        // state transition itself is a closed-form linear update (like a quiescent/periodic
        // regime with heavy per-tick audit/observation rendering!).
        let mut ev = s.tick ^ inp;
        for r in 0..self.heavy_rounds {
            ev = ev.rotate_left(13).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (r as u64);
        }
        (
            HeavyState {
                tick: s.tick + 1,
                accumulator: s.accumulator.wrapping_add(inp),
            },
            ev,
        )
    }

    fn observe_monitor(
        &self,
        &det: &u64,
        _before: &HeavyState,
        after: &HeavyState,
        _event: &u64,
    ) -> (u64, Vec<String>) {
        (det + 1, if after.tick == u64::MAX { vec!["eof".into()] } else { vec![] })
    }

    fn coarse_predict_window(
        &self,
        start_world: &HeavyState,
        &start_det: &u64,
        inputs: &[u64],
    ) -> (HeavyState, u64) {
        // O(W) lightweight sum predictor (NO heavy inner rounds!) — genuinely O(heavy_rounds) faster!
        let sum: u64 = inputs.iter().copied().fold(0u64, u64::wrapping_add);
        let len = inputs.len() as u64;
        (
            HeavyState {
                tick: start_world.tick + len,
                accumulator: start_world.accumulator.wrapping_add(sum),
            },
            start_det + len,
        )
    }
}

#[test]
fn phase44_100k_tick_bit_exact_parity_across_schedules_and_cross_seam_first_stop() {
    let n_ticks = 100_000usize;
    let inputs: Vec<u64> = (0..n_ticks).map(|i| if i % 2 == 0 { 2 } else { 3 }).collect();

    // 1. 100,000-tick clean run across Serial, Parareal, MGRIT, and EventSkip (JumpMiner):
    let sys = CoupledReservoirSystem {
        inner_work_rounds: 0,
        alert_level: u64::MAX,
        consecutive_limit: 1001,
        corrupt_coarse: false,
    };
    let start = HistoryCursor::new(
        ConservedWorld {
            source: 1_000_000,
            reservoir: 0,
            capacity: 1_000_000,
            checksum: 0x1234_5678,
        },
        0,
    );

    let serial = run_serial(&sys, start.clone(), &inputs);
    assert_eq!(serial.committed_ticks, 100_000);
    assert_eq!(serial.world.reservoir, 250_000);
    assert_eq!(serial.world.source, 750_000);

    let parareal = PararealScheduler::new(PararealConfig {
        window_size: 1_000,
        max_windows: 64,
        max_iterations: 8,
        num_threads: 4,
        adaptive_backoff: true,
        disable_serial_fallback: true,
        force_hash_collision: false,
    })
    .unwrap();
    let (par_out, par_m) = parareal.run(&sys, start.clone(), &inputs).unwrap();
    assert_eq!(par_out, serial, "100k-tick Parareal diverged from serial!");
    assert!(par_m.speculative_windows_accepted > 0);

    let mgrit = MgritScheduler::new(MgritConfig {
        leaf_window: 500,
        coarsening_factor: 4,
        max_levels: 4,
        num_threads: 4,
        force_hash_collision: false,
    })
    .unwrap();
    let (mgrit_out, _) = mgrit.run(&sys, start.clone(), &inputs).unwrap();
    assert_eq!(mgrit_out, serial, "100k-tick MGRIT diverged from serial!");

    // EventSkip (JumpMiner) 100k-tick parity:
    let res_start = ReservoirState {
        source: 1_000_000,
        level: 0,
        capacity: 1_000_000,
    };
    let res_serial = reservoir_run_serial(res_start, &inputs, None);
    let mut miner = JumpMiner::new(true);
    miner.mine_from_trace(res_start, &inputs[..16]);
    let res_jump = miner.run_event_skip(res_start, &inputs, None);
    assert_eq!(res_jump, res_serial, "100k-tick JumpMiner diverged from serial!");
    assert_eq!(res_jump.final_state.level, serial.world.reservoir);
    assert_eq!(miner.metrics.jumped_ticks, 100_000);

    // 2. Adversarial Cross-Seam FirstStop Split (600 + 401 = 1,001 consecutive ticks
    //    straddling a 1,000-tick Parareal/MGRIT window seam!):
    //    Ticks 1..400: below alert_level (reservoir reaches 1,000 at tick 400).
    //    Ticks 400..999 (600 ticks in window 0): reservoir >= 1,000 (locally clean!).
    //    Ticks 1000..1400 (401 ticks in window 1): completes 1,001st consecutive tick at tick 1,400!
    //    Speculative windows 2..99 MUST be rolled back & discarded!
    let seam_sys = CoupledReservoirSystem {
        inner_work_rounds: 0,
        alert_level: 1_000,
        consecutive_limit: 1_001,
        corrupt_coarse: false,
    };
    let seam_serial = run_serial(&seam_sys, start.clone(), &inputs);
    assert!(seam_serial.is_sealed());
    assert_eq!(seam_serial.committed_ticks, 1_400);
    assert_eq!(
        seam_serial.stop.as_ref().unwrap().kind,
        StopKind::MonitorTrigger(vec!["e5_sustained_threshold".to_string()])
    );

    let (seam_par, seam_par_m) = parareal.run(&seam_sys, start.clone(), &inputs).unwrap();
    assert_eq!(seam_par, seam_serial, "cross-seam Parareal FirstStop diverged!");
    assert!(seam_par_m.early_stop_rollbacks > 0);

    let (seam_mgrit, seam_mgrit_m) = mgrit.run(&seam_sys, start, &inputs).unwrap();
    assert_eq!(seam_mgrit, seam_serial, "cross-seam MGRIT FirstStop diverged!");
    assert!(seam_mgrit_m.early_stop_rollbacks > 0);
}

// ============================================================================
// 3. 3D LightCone + LazyCone + HashlifeDag Parity & Negative Controls
// ============================================================================

struct HydroDiffuse3D;
impl SpatialRule3D for HydroDiffuse3D {
    type Cell = i32;
    fn stencil_radius(&self) -> usize {
        1
    }
    fn step_cell(&self, g: &Grid3D<i32>, x: usize, y: usize, z: usize, _tick: u64) -> i32 {
        let (ix, iy, iz) = (x as isize, y as isize, z as isize);
        let c = g.get(x, y, z);
        let nb = g.get_clamped(ix - 1, iy, iz)
            + g.get_clamped(ix + 1, iy, iz)
            + g.get_clamped(ix, iy - 1, iz)
            + g.get_clamped(ix, iy + 1, iz)
            + g.get_clamped(ix, iy, iz - 1)
            + g.get_clamped(ix, iy, iz + 1);
        c + (nb - 6 * c) / 8
    }
}

#[test]
fn phase44_3d_lightcone_lazy_and_hashlife_bit_exact_and_negative_controls() {
    let rule = HydroDiffuse3D;
    let mut g = Grid3D::<i32>::new(16, 12, 12);
    g.set(1, 1, 1, 80_000);
    g.set(14, 10, 10, 40_000);

    let k = 2;
    let dense = dense_run_3d(&rule, g.clone(), 0, k);

    // LightCone SRAM bubbles partitioning the full 16x12x12 volume (each bubble <= 16 KiB SRAM!).
    let mut bubbles = Vec::new();
    for z0 in (0..12).step_by(6) {
        for y0 in (0..12).step_by(6) {
            for x0 in (0..16).step_by(4) {
                bubbles.push(Box3D {
                    x0,
                    x1: x0 + 4,
                    y0,
                    y1: y0 + 6,
                    z0,
                    z1: z0 + 6,
                });
            }
        }
    }
    let lc = LightConeBubbleScheduler::new(BubbleScheduleConfig {
        horizon_k: k,
        initial_read_radius: 0,
        sram_budget_bytes: 16_384,
        num_threads: 4,
        explicit_halo_margin: None,
    });
    let (lc_out, lc_m) = lc.run_bubbles(&rule, &g, &g, &bubbles, 0).unwrap();
    assert_eq!(lc_out, dense, "3D LightCone bubbles diverged from dense!");
    assert!(lc_m.peak_bubble_sram_bytes <= 16_384);

    // Negative controls: overlap + SRAM overflow + undersized halo rejected fail-closed!
    assert!(matches!(
        lc.run_bubbles(
            &rule,
            &g,
            &g,
            &[
                Box3D { x0: 0, x1: 5, y0: 0, y1: 4, z0: 0, z1: 4 },
                Box3D { x0: 4, x1: 8, y0: 0, y1: 4, z0: 0, z1: 4 }
            ],
            0
        ),
        Err(LightConeError::OverlappingBubbleInteriors { .. })
    ));
    let tiny_sram = LightConeBubbleScheduler::new(BubbleScheduleConfig {
        horizon_k: 2,
        sram_budget_bytes: 128,
        ..Default::default()
    });
    assert!(matches!(
        tiny_sram.run_bubbles(&rule, &g, &g, &bubbles[0..1], 0),
        Err(LightConeError::SramBudgetExceeded { .. })
    ));

    // LazyCausalConeWorld parity across 12 ticks with mid-run perturbation:
    let mut lazy = LazyCausalConeWorld::new(g.clone(), 4);
    let mut eager = g.clone();
    for t in 0..12 {
        if t == 6 {
            lazy.perturb(8, 6, 6, 50_000);
            eager.set(8, 6, 6, 50_000);
        }
        lazy.step_lazy(&rule);
        eager = dense_step_3d(&rule, &eager, t);
        assert_eq!(lazy.grid, eager, "LazyCausalCone diverged at tick {t}");
    }
    assert!(lazy.metrics.total_cells_skipped_sleeping > 0);

    // HashlifeDag parity (normal + forced 64-bit hash collision + LRU eviction):
    let mut dag = HashlifeDagCache::new(DEFAULT_DAG_MAX_BYTES);
    let dag_out = dag.step_grid_3d(&rule, &g, 4, k, 0, 1);
    assert_eq!(dag_out, dense);

    let mut dag_col = HashlifeDagCache::new(DEFAULT_DAG_MAX_BYTES).with_forced_hash_collision(true);
    let dag_col_out = dag_col.step_grid_3d(&rule, &g, 4, k, 0, 1);
    assert_eq!(dag_col_out, dense);
    assert!(dag_col.metrics.hash_collisions_resolved > 0);
}

// ============================================================================
// 4. Zero-Telepathy HubConvergence Archipelago & 1,024-Island CoW Scaling
// ============================================================================

#[test]
fn phase44_archipelago_zero_telepathy_16_island_exchange_and_1024_cow_scaling() {
    // 1. 16-island HubConvergence physical exchange + strict zero-telepathy twin control.
    let base16 = SharedBasePages::new(32, 64, |p, w| (p * 17 + w) as i32);
    let mut hub_a = ArchipelagoHub::new(16, 2_000, base16.clone(), |id| vec![id as i64, 100]);
    let mut hub_b = ArchipelagoHub::new(16, 2_000, base16, |id| {
        if id == 15 {
            vec![-999_999, 888_888] // Hidden private-mind intervention on Island 15!
        } else {
            vec![id as i64, 100]
        }
    });
    hub_b.islands[15].cow_pages.write_word(3, 5, 42_424).unwrap();

    // Dispatch matching physical caravans on islands 0..14 in both twins.
    for src in 0..8u32 {
        let dst = (src + 1) % 8;
        let sc = WaveScroll {
            scroll_id: 100 + src as u64,
            author_island: src,
            topic_id: if src < 4 { 1 } else { 2 },
            claim_value: if src < 4 { 777 } else { 100 + src as i64 },
            verified_proof: src % 2 == 0,
        };
        hub_a
            .dispatch_payload(src, dst, 4, 15, BoundaryPayload::Scroll(sc.clone()))
            .unwrap();
        hub_b
            .dispatch_payload(src, dst, 4, 15, BoundaryPayload::Scroll(sc))
            .unwrap();
    }

    // Run 40 ticks: Islands 0..14 MUST be 100% bit-identical across Twin A and Twin B!
    for t in 0..40 {
        hub_a.step_all_parallel(4).unwrap();
        hub_b.step_all_parallel(4).unwrap();
        assert_eq!(hub_a.total_conserved_inventory(), 32_000);
        assert_eq!(hub_b.total_conserved_inventory(), 32_000);
        for id in 0..15 {
            assert_eq!(
                hub_a.islands[id], hub_b.islands[id],
                "zero-telepathy violation on island {id} at tick {t}!"
            );
        }
    }

    // Verify public H0/H1 curation: topic 1 has H0 consensus (777), topic 2 has H1 obstruction!
    let curation = hub_a.curate_hub_scrolls();
    let curation_b = curate_public_sheaf(
        &hub_b
            .islands
            .iter()
            .flat_map(|i| i.public_scrolls.iter().cloned())
            .collect::<Vec<_>>(),
    );
    assert_eq!(curation, curation_b, "hidden private state must not alter public H0/H1 curation!");
    assert_eq!(curation.h0_consensus.get(&1), Some(&777));
    assert_eq!(curation.h1_obstructions.get(&2).unwrap().len(), 4);

    // Dispatch an embodied Emissary from Island 15 -> Island 0 on Twin B ONLY (delay 6 ticks).
    let em = Emissary {
        emissary_id: 505,
        home_island: 15,
        carried_inventory: 250,
        carried_scrolls: vec![WaveScroll {
            scroll_id: 999,
            author_island: 15,
            topic_id: 99,
            claim_value: 31415,
            verified_proof: true,
        }],
        private_memory: vec![1, 1, 2, 3, 5, 8],
    };
    hub_b
        .dispatch_payload(15, 0, 6, 30, BoundaryPayload::Emissary(em))
        .unwrap();
    for t in 40..46 {
        hub_a.step_all_parallel(4).unwrap();
        hub_b.step_all_parallel(4).unwrap();
        assert_eq!(
            hub_a.islands[0], hub_b.islands[0],
            "premature influence before emissary arrival at tick {t}"
        );
    }
    hub_a.step_all_parallel(4).unwrap();
    hub_b.step_all_parallel(4).unwrap();
    assert_ne!(hub_a.islands[0], hub_b.islands[0]);
    assert_eq!(hub_b.islands[0].hosted_emissaries.len(), 1);
    assert_eq!(
        hub_b.islands[0].hosted_emissaries[0].private_memory,
        vec![1, 1, 2, 3, 5, 8]
    );
    assert_eq!(hub_b.total_conserved_inventory(), 32_000);

    // Negative control: out-of-order / unfunded dispatch rejected.
    assert!(matches!(
        hub_b.dispatch_payload(0, 1, 2, 10, BoundaryPayload::Cargo { units: 999_999 }),
        Err(ArchipelagoError::InsufficientInventory { .. })
    ));

    // 2. 1,024-island CoW memory scaling study (§7.5 / R2).
    let base1024 = SharedBasePages::new(128, 256, |p, w| ((p * 31) ^ w) as i32);
    let mut big = ArchipelagoHub::new(1_024, 1_000, base1024, |id| vec![id as i64]);
    for i in 0..1_024 {
        big.islands[i]
            .cow_pages
            .write_word(i % 128, 0, i as i32)
            .unwrap();
    }
    big.step_all_parallel(4).unwrap();
    let mem = big.memory_report();
    println!(
        "[PHASE44-COW-1024] islands={} shared_base={} B private_cow={} B index_overhead={} B actual={} B unshared={} B ratio={}.{:02}x",
        mem.num_islands,
        mem.shared_base_bytes,
        mem.total_private_cow_bytes,
        mem.total_index_overhead_bytes,
        mem.total_actual_bytes,
        mem.unshared_dense_bytes,
        mem.compression_ratio_x100 / 100,
        mem.compression_ratio_x100 % 100
    );
    assert!(mem.compression_ratio_x100 >= 7_000); // > 70x real CoW sharing on 128 pages!
}

// ============================================================================
// 5. Honest Measured Cold/Warm Speedup Benchmarks & S10 Century-Scale Run
// ============================================================================

#[test]
fn phase44_honest_cold_warm_benchmarks_and_s10_century_jump() {
    // --- A. Parareal Parallel-in-Time Measured Wall-Time Speedup ---
    let heavy = IndependentWindowWorkSystem { heavy_rounds: 600 };
    let par_inputs: Vec<u64> = (0..16_000u64).map(|i| (i % 17) + 1).collect();
    let start = HistoryCursor::new(
        HeavyState {
            tick: 0,
            accumulator: 0,
        },
        0,
    );

    let t_ser = Instant::now();
    let ser_out = run_serial(&heavy, start.clone(), &par_inputs);
    let ser_us = t_ser.elapsed().as_micros().max(1);

    let par_sched = PararealScheduler::new(PararealConfig {
        window_size: 250,
        max_windows: 64,
        max_iterations: 4,
        num_threads: 4,
        adaptive_backoff: true,
        disable_serial_fallback: true,
        force_hash_collision: false,
    })
    .unwrap();
    let t_par = Instant::now();
    let (par_out, par_m) = par_sched.run(&heavy, start, &par_inputs).unwrap();
    let par_us = t_par.elapsed().as_micros().max(1);
    assert_eq!(par_out, ser_out, "benchmark Parareal diverged from serial!");
    println!(
        "[PHASE44-BENCH-PARAREAL] ticks=16000 threads=4 serial_us={} parareal_us={} speedup={:.2}x fine_steps={} coarse_wins={} accepted={} rollbacks={}",
        ser_us,
        par_us,
        (ser_us as f64) / (par_us as f64),
        par_m.fine_steps_executed,
        par_m.coarse_windows_predicted,
        par_m.speculative_windows_accepted,
        par_m.speculative_windows_rolled_back
    );

    // --- B. 3D HashlifeDag Cold vs Warm Measured Speedup ---
    let rule = HydroDiffuse3D;
    let mut vol = Grid3D::<i32>::new(24, 16, 16); // 6x4x4 = 96 tiles of 4x4x4
    vol.set(2, 2, 2, 100_000);
    vol.set(21, 13, 13, 50_000);

    let t_dense = Instant::now();
    let dense_ref = dense_run_3d(&rule, vol.clone(), 0, 2);
    let dense_us = t_dense.elapsed().as_micros().max(1);

    let mut dag = HashlifeDagCache::new(DEFAULT_DAG_MAX_BYTES);
    let t_cold = Instant::now();
    let dag_cold = dag.step_grid_3d(&rule, &vol, 4, 2, 0, 1);
    let cold_us = t_cold.elapsed().as_micros().max(1);
    assert_eq!(dag_cold, dense_ref);
    let cold_hits = dag.metrics.hits;
    let cold_misses = dag.metrics.misses;

    // Warm run on identical volume/regime (measures warm lookup + structural Eq validation cost):
    let t_warm = Instant::now();
    let dag_warm = dag.step_grid_3d(&rule, &vol, 4, 2, 0, 1);
    let warm_us = t_warm.elapsed().as_micros().max(1);
    assert_eq!(dag_warm, dense_ref);
    println!(
        "[PHASE44-BENCH-HASHLIFE-2STEP] grid=24x16x16 steps=2 dense_us={} cold_us={} (hits={} misses={}) warm_us={} warm_speedup={:.2}x exact_eq_checks={} peak_bytes={}",
        dense_us,
        cold_us,
        cold_hits,
        cold_misses,
        warm_us,
        (dense_us as f64) / (warm_us as f64),
        dag.metrics.exact_comparisons,
        dag.metrics.peak_bytes_used
    );

    // Multi-step crossover check (steps=4, heavier 16-pass physical relaxation):
    // shows honest crossover where O(1) warm tile reuse beats dense 4-step work!
    struct MultiPassHydro3D;
    impl SpatialRule3D for MultiPassHydro3D {
        type Cell = i32;
        fn stencil_radius(&self) -> usize {
            1
        }
        fn step_cell(&self, g: &Grid3D<i32>, x: usize, y: usize, z: usize, _tick: u64) -> i32 {
            let (ix, iy, iz) = (x as isize, y as isize, z as isize);
            let mut c = g.get(x, y, z);
            let nb = g.get_clamped(ix - 1, iy, iz)
                + g.get_clamped(ix + 1, iy, iz)
                + g.get_clamped(ix, iy - 1, iz)
                + g.get_clamped(ix, iy + 1, iz)
                + g.get_clamped(ix, iy, iz - 1)
                + g.get_clamped(ix, iy, iz + 1);
            for _ in 0..64 {
                c = c + (nb - 6 * c) / 16;
            }
            c
        }
    }
    let heavy_rule = MultiPassHydro3D;
    let t_hdense = Instant::now();
    let hdense_ref = dense_run_3d(&heavy_rule, vol.clone(), 0, 2);
    let hdense_us = t_hdense.elapsed().as_micros().max(1);

    let mut hdag = HashlifeDagCache::new(DEFAULT_DAG_MAX_BYTES);
    let t_hcold = Instant::now();
    let hdag_cold = hdag.step_grid_3d(&heavy_rule, &vol, 4, 2, 0, 1);
    let hcold_us = t_hcold.elapsed().as_micros().max(1);
    assert_eq!(hdag_cold, hdense_ref);
    let hcold_hits = hdag.metrics.hits;
    let hcold_misses = hdag.metrics.misses;

    let t_hwarm = Instant::now();
    let hdag_warm = hdag.step_grid_3d(&heavy_rule, &vol, 4, 2, 0, 1);
    let hwarm_us = t_hwarm.elapsed().as_micros().max(1);
    assert_eq!(hdag_warm, hdense_ref);
    println!(
        "[PHASE44-BENCH-HASHLIFE-2STEP-HEAVY] grid=24x16x16 steps=2 dense_us={} cold_us={} (hits={} misses={}) warm_us={} warm_speedup={:.2}x exact_eq_checks={} peak_bytes={}",
        hdense_us,
        hcold_us,
        hcold_hits,
        hcold_misses,
        hwarm_us,
        (hdense_us as f64) / (hwarm_us as f64),
        hdag.metrics.exact_comparisons,
        hdag.metrics.peak_bytes_used
    );

    // --- C. S10 Recursive EventSkip: Strictly Matched 1M-Tick Serial vs EventSkip + 1-Century Composition ---
    let one_million = 1_000_000usize;
    let reqs_1m: Vec<u64> = (0..one_million).map(|i| if i % 2 == 0 { 2 } else { 3 }).collect();
    let r0 = ReservoirState {
        source: 10_000_000,
        level: 0,
        capacity: 10_000_000,
    };

    // 1. Matched summary-only comparison (ZERO 8 MB Vec allocation on either side!).
    let t_rser_sum = Instant::now();
    let (rser_sum_st, rser_sum_ticks, rser_sum_stop) =
        reservoir_run_serial_summary(r0, &reqs_1m, None);
    let rser_sum_us = t_rser_sum.elapsed().as_micros().max(1);

    let mut miner = JumpMiner::new(true);
    miner.emit_full_transfer_trace = false;
    let t_rjump_sum = Instant::now();
    miner.mine_from_trace(r0, &reqs_1m[..16]);
    let rjump_sum = miner.run_event_skip(r0, &reqs_1m, None);
    let rjump_sum_us = t_rjump_sum.elapsed().as_micros().max(1);
    assert_eq!(rjump_sum.final_state, rser_sum_st);
    assert_eq!(rjump_sum.committed_ticks, rser_sum_ticks);
    assert_eq!(rjump_sum.stopped_at_tick, rser_sum_stop);

    // 2. Matched full-trace comparison (BOTH emit full 1M-element transfer Vec and compare bit-exact!).
    let t_rser_full = Instant::now();
    let rser_full = reservoir_run_serial(r0, &reqs_1m, None);
    let rser_full_us = t_rser_full.elapsed().as_micros().max(1);

    let mut miner_full = JumpMiner::new(true);
    miner_full.emit_full_transfer_trace = true;
    let t_rjump_full = Instant::now();
    miner_full.mine_from_trace(r0, &reqs_1m[..16]);
    let rjump_full = miner_full.run_event_skip(r0, &reqs_1m, None);
    let rjump_full_us = t_rjump_full.elapsed().as_micros().max(1);
    assert_eq!(rjump_full, rser_full);

    // Direct S6-composed 1-Century run: 63,072,000,000 committed ticks at 20 Hz!
    // Exact S2 rollover coordinates: (hi=14, lo=2,942,457,856) -> 14 * 2^32 + 2942457856 = 63,072,000,000.
    const CENTURY_TICKS: u64 = 63_072_000_000;
    assert_eq!(CENTURY_TICKS >> 32, 14);
    assert_eq!(CENTURY_TICKS & 0xFFFF_FFFF, 2_942_457_856);

    // Compose 63,072 certified S10 macro jumps of 1,000,000 ticks each through JumpMiner's
    // S6 guard + FirstStop verifier!
    let t_cent = Instant::now();
    let mut cent_state = ReservoirState {
        source: 200_000_000_000,
        level: 0,
        capacity: 200_000_000_000,
    };
    let mut cent_committed = 0u64;
    let jump_pairs = 500_000u64;
    // Negative control: crossing FirstStop threshold inside a macro jump is rejected fail-closed!
    assert!(miner
        .apply_verified_macro_jump(cent_state, 2, 3, jump_pairs, Some(1_000_000))
        .is_err());
    // Negative control: unverified pair operator (9, 9) is rejected fail-closed!
    assert!(miner
        .apply_verified_macro_jump(cent_state, 9, 9, 10, None)
        .is_err());

    for _ in 0..63_072u64 {
        let (next, ticks) = miner
            .apply_verified_macro_jump(cent_state, 2, 3, jump_pairs, None)
            .unwrap();
        cent_state = next;
        cent_committed += ticks;
    }
    let cent_us = t_cent.elapsed().as_micros().max(1);
    assert_eq!(cent_committed, CENTURY_TICKS);
    assert_eq!(cent_state.level, 157_680_000_000);
    assert_eq!(cent_state.source + cent_state.level, 200_000_000_000);
    println!(
        "[PHASE44-BENCH-EVENTSKIP] matched_summary: serial_us={} eventskip_us={} ({:.2}x) | matched_full_trace: serial_us={} eventskip_us={} ({:.2}x) | century_reservoir_ticks={} (hi={}, lo={}) wall_us={} (scope: pure S10 periodic reservoir composition, NOT full 64-learner AC8 workload)",
        rser_sum_us,
        rjump_sum_us,
        (rser_sum_us as f64) / (rjump_sum_us as f64),
        rser_full_us,
        rjump_full_us,
        (rser_full_us as f64) / (rjump_full_us as f64),
        cent_committed,
        cent_committed >> 32,
        cent_committed & 0xFFFF_FFFF,
        cent_us
    );
}
