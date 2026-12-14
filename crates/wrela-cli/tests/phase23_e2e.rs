//! Phase 23 End-to-End Verification Suite (`.Wrela 2.0` Static Checker):
//! Verifies `wrela-oracle check-decl --source F` enforces every Phase 23 static
//! safety invariant before lowering:
//! 1. Positive acceptance of verbatim §2.1 `SimWorld` extracted from
//!    `docs/WRELA_DECLARATIVE_DSL_PLAN.md` (`inferredLocality == 1`).
//! 2. Positive acceptance of multi-rate `hold`-lifted `dynamics` + `shear` +
//!    `prev`-guarded `flux` + AC `reduce(+)` + `cortex` plasticity.
//! 3. Strict rejection (`exit != 0`, `"ok":false`, exact `"firstFailure"`) of:
//!    - `"env"` (duplicate / zero-capacity index or undeclared domain),
//!    - `"index-bounds"` (out-of-set Dex index `heat[a]` where `a : Agent` vs `Cell`),
//!    - `"step-purity"` (impure `step` reading global `field`/`entity`/`sliceAll` in `shear`/`flux`/cross-clock call),
//!    - `"clocks"` (unlifted cross-clock read in `dynamics`, clocked `law`, unclocked mixed `law`, undeclared `when`, and conflicting write clocks),
//!    - `"shear-bijective"` (direct `shear heat[c] += heat[c]` AND transitive `let`-aliased shear),
//!    - `"flux-conserving"` (live non-`prev` read, transitive `let`-aliased live read, AND overflowing literal),
//!    - `"soac-deterministic"` (non-associative `reduce(-)`, `scan(-)`, `scatter(-)`),
//!    - `"pool-channel-bounds"` (`repeat(max: 0)` and `repeat(max: 70000)`),
//!    - `"plasticity-bounds"` (`homeostasis(target_bps: 20000)`, `hebbian(rate: 0)`, and unresolved `bundle_hv(nonexistent_section)`),
//!    - `"locality-radius"` (under-declared radius, nested `forEdge` loop composition, and sequential 2-pass `forEdge`).
//!
//! Rust remains 100% syntax-blind and semantics-blind on `.Wrela` source.

use std::path::PathBuf;
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn oracle_bin() -> PathBuf {
    repo_root().join("spec/.lake/build/bin/wrela-oracle")
}

fn run_check_decl(name: &str, src: &str) -> (bool, serde_json::Value) {
    let dir = std::env::temp_dir().join(format!("wrela_phase23_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.Wrela"));
    std::fs::write(&path, src).unwrap();
    let out = Command::new(oracle_bin())
        .args(["check-decl", "--source", path.to_str().unwrap()])
        .output()
        .expect("run wrela-oracle check-decl");
    let _ = std::fs::remove_file(&path);
    let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");
    let val: serde_json::Value = serde_json::from_str(stdout.trim())
        .unwrap_or_else(|e| panic!("invalid JSON for {name}: {e}; raw={stdout}"));
    (out.status.success(), val)
}

#[test]
fn phase23_verbatim_section_2_1_simworld_passes_all_static_checks() {
    let plan_path = repo_root().join("docs/WRELA_DECLARATIVE_DSL_PLAN.md");
    let doc = std::fs::read_to_string(&plan_path).expect("read plan doc");
    let start_marker = "```wrela\nworld SimWorld {";
    let start = doc
        .find(start_marker)
        .expect("SimWorld code fence in §2.1")
        + "```wrela\n".len();
    let rest = &doc[start..];
    let end = rest.find("\n```").expect("closing code fence for SimWorld");
    let simworld_src = &rest[..end];

    let (ok, v) = run_check_decl("verbatim_simworld", simworld_src);
    assert!(ok, "verbatim §2.1 SimWorld must pass check-decl: {v}");
    assert_eq!(v["ok"], true);
    assert_eq!(v["world"], "SimWorld");
    assert_eq!(v["envOk"], true);
    assert_eq!(v["indexBoundsOk"], true);
    assert_eq!(v["stepPurityOk"], true);
    assert_eq!(v["clocksOk"], true);
    assert_eq!(v["shearOk"], true);
    assert_eq!(v["fluxOk"], true);
    assert_eq!(v["soacOk"], true);
    assert_eq!(v["poolChannelOk"], true);
    assert_eq!(v["plasticityOk"], true);
    assert_eq!(v["localityOk"], true);
    assert_eq!(v["inferredLocality"], 1);
    assert_eq!(v["firstFailure"], "");
}

#[test]
fn phase23_multirate_hold_shear_flux_soac_positive_passes() {
    let src = r#"
world GoodMultiRate {
  index Cell = morton3d(8);
  index Edge = neighbors(Cell, radius: 1);
  pool Agent = active(max: 64);
  clock fast = @1x;
  clock med = @4x;
  clock slow = @16x;
  clock deep = @64x;
  field heat[Cell] : i32 = 100;
  field trace[Cell] : i32 = 0;
  entity body[Agent] { pos: i32; vel: i32; belief: i32; }
  cortex mind[active: 64 .. 1024] {
    hot_state : 64B;
    weights : block_sparse_e8(375) @med;
    dendrites : ternary_and_popcnt @fast;
    transform : fastfood_wht8;
    memory : wide_hv(4096) @slow;
    cold_bank : flash_slab(64KB, lru: 8MB, delay: 16) @deep;
    plasticity {
      hebbian(rate: 2) @fast;
      homeostasis(target_bps: 300) @med;
      neurogenesis(on: surprise > 128) @slow;
      bundle_hv(memory) @slow;
      consolidate(cold_bank) @deep;
    }
  }
  dynamics physics @fast (locality: 1, rewind: landauer) {
    for a: Agent {
      shear body[a].pos += body[a].vel;
    }
    for (u, v): Edge {
      let q = (prev heat[u] - prev heat[v]) >> 4;
      flux heat[u -> v] = q;
    }
  }
  dynamics observer @slow (locality: 0, rewind: landauer) {
    for c: Cell {
      shear trace[c] ^= hold(heat[c]);
    }
    for a: Agent {
      shear body[a].belief ^= hold(body[a].pos);
    }
  }
  law heat_sum {
    reduce(+, 0, for c: Cell => heat[c]) == 51200;
  }
    law trace_check @slow {
      reduce(^, 0, for c: Cell => trace[c]) >= 0;
    }
    law match_arm_shadow_safe {
      reduce(+, 0, for c: Cell => match (1) { Some(heat) => heat + trace[c]; _ => 0; }) >= 0;
    }
  }
"#;
    let (ok, v) = run_check_decl("good_multirate", src);
    assert!(ok, "valid multi-rate world must pass: {v}");
    assert_eq!(v["ok"], true);
    assert_eq!(v["inferredLocality"], 1);
}

#[test]
fn phase23_rejects_all_10_static_failure_classes_with_exact_stage() {
    let cases: &[(&str, &str, &str)] = &[
        (
            "bad_env_zero_fin",
            r#"world E { index Cell = fin(0); }"#,
            "env",
        ),
        (
            "bad_index_cross_domain",
            r#"world I {
              index Cell = fin(8);
              pool Agent = active(max: 16);
              clock fast = @1x;
              field heat[Cell] : i32 = 0;
              dynamics d @fast (locality: 0, rewind: landauer) {
                for a: Agent { let x = heat[a]; }
              }
            }"#,
            "index-bounds",
        ),
        (
            "bad_step_impure_shear_call",
            r#"world ShearCall {
              index Cell = fin(8);
              pool Agent = active(max: 16);
              clock fast = @1x;
              entity body[Agent] { pos: i32; vel: i32; }
              step peek() -> i32 { body[*].pos }
              dynamics d @fast (locality: 0, rewind: landauer) {
                for a: Agent { shear body[a].pos += peek(); }
              }
            }"#,
            "step-purity",
        ),
        (
            "bad_step_impure_flux_call",
            r#"world FluxCall {
              index Cell = morton3d(4);
              index Edge = neighbors(Cell, radius: 1);
              clock fast = @1x;
              field heat[Cell] : i32 = 10;
              step live_heat() -> i32 { reduce(+, 0, for c: Cell => heat[c]) }
              dynamics d @fast (locality: 1, rewind: landauer) {
                for (u, v): Edge { flux heat[u -> v] = live_heat() >> 4; }
              }
            }"#,
            "step-purity",
        ),
        (
            "bad_step_impure_clock_call",
            r#"world ClockCall {
              pool Agent = active(max: 16);
              clock fast = @1x;
              clock slow = @16x;
              entity body[Agent] { pos: i32; vel: i32; }
              step peek() -> i32 { body[*].pos }
              dynamics df @fast (locality: 0, rewind: landauer) {
                for a: Agent { shear body[a].pos += 1; }
              }
              dynamics ds @slow (locality: 0, rewind: landauer) {
                for a: Agent { shear body[a].vel += peek(); }
              }
            }"#,
            "step-purity",
        ),
        (
            "bad_clock_unlifted_dynamics",
            r#"world C1 {
              index Cell = fin(8);
              clock fast = @1x;
              clock slow = @16x;
              field heat[Cell] : i32 = 0;
              field trace[Cell] : i32 = 0;
              dynamics df @fast (locality: 0, rewind: landauer) {
                for c: Cell { shear heat[c] += 1; }
              }
              dynamics ds @slow (locality: 0, rewind: landauer) {
                for c: Cell { shear trace[c] += heat[c]; }
              }
            }"#,
            "clocks",
        ),
        (
            "bad_clock_unlifted_law",
            r#"world C2 {
              index Cell = fin(8);
              clock fast = @1x;
              clock slow = @16x;
              field heat[Cell] : i32 = 0;
              dynamics df @fast (locality: 0, rewind: landauer) {
                for c: Cell { shear heat[c] += 1; }
              }
              law bad @slow {
                reduce(+, 0, for c: Cell => heat[c]) >= 0;
              }
            }"#,
            "clocks",
        ),
        (
            "bad_clock_conflicting_writes",
            r#"world C3 {
              index Cell = fin(8);
              clock fast = @1x;
              clock slow = @16x;
              field heat[Cell] : i32 = 0;
              dynamics df @fast (locality: 0, rewind: landauer) {
                for c: Cell { shear heat[c] += 1; }
              }
              dynamics ds @slow (locality: 0, rewind: landauer) {
                for c: Cell { shear heat[c] += 2; }
              }
            }"#,
            "clocks",
        ),
        (
            "bad_clock_unclocked_mixed_law",
            r#"world C4 {
              index Cell = fin(8);
              clock fast = @1x;
              clock slow = @16x;
              field heat[Cell] : i32 = 0;
              field trace[Cell] : i32 = 0;
              dynamics df @fast (locality: 0, rewind: landauer) {
                for c: Cell { shear heat[c] += 1; }
              }
              dynamics ds @slow (locality: 0, rewind: landauer) {
                for c: Cell { shear trace[c] += 1; }
              }
              law mixed {
                reduce(+, 0, for c: Cell => heat[c] + trace[c]) >= 0;
              }
            }"#,
            "clocks",
        ),
        (
            "bad_clock_undeclared_when",
            r#"world C5 {
              clock gated = when undeclared;
            }"#,
            "clocks",
        ),
        (
            "bad_clock_let_shadow_field_in_dynamics",
            r#"world C6 {
              index Cell = fin(8);
              clock fast = @1x;
              clock slow = @16x;
              field heat[Cell] : i32 = 0;
              field trace[Cell] : i32 = 0;
              dynamics ds @slow (locality: 0, rewind: landauer) {
                for c: Cell { shear heat[c] += 1; }
              }
              dynamics df @fast (locality: 0, rewind: landauer) {
                let heat = 1;
                for c: Cell { shear trace[c] += heat[c]; }
              }
            }"#,
            "clocks",
        ),
        (
            "bad_clock_loop_binder_shadow_field",
            r#"world C7 {
              index Cell = fin(8);
              clock fast = @1x;
              clock slow = @16x;
              field heat[Cell] : i32 = 0;
              field trace[Cell] : i32 = 0;
              dynamics ds @slow (locality: 0, rewind: landauer) {
                for c: Cell { shear heat[c] += 1; }
              }
              dynamics df @fast (locality: 0, rewind: landauer) {
                for heat: Cell { shear trace[heat] += heat[heat]; }
              }
            }"#,
            "clocks",
        ),
        (
            "bad_clock_unclocked_law_let_shadow",
            r#"world C8 {
              index Cell = fin(8);
              clock fast = @1x;
              clock slow = @16x;
              field heat[Cell] : i32 = 0;
              field trace[Cell] : i32 = 0;
              dynamics ds @slow (locality: 0, rewind: landauer) {
                for c: Cell { shear heat[c] += 1; }
              }
              dynamics df @fast (locality: 0, rewind: landauer) {
                for c: Cell { shear trace[c] += 1; }
              }
              law mixed {
                let heat = 0;
                reduce(+, 0, for c: Cell => heat[c] + trace[c]) >= 0;
              }
            }"#,
            "clocks",
        ),
        (
            "bad_clock_test_assertion_mix",
            r#"world C9 {
              index Cell = fin(8);
              clock fast = @1x;
              clock slow = @16x;
              field heat[Cell] : i32 = 0;
              field trace[Cell] : i32 = 0;
              dynamics ds @slow (locality: 0, rewind: landauer) {
                for c: Cell { shear heat[c] += 1; }
              }
              dynamics df @fast (locality: 0, rewind: landauer) {
                for c: Cell { shear trace[c] += 1; }
              }
              test mixed_test (seeds: 10, ticks: 10) {
                assert reduce(+, 0, for c: Cell => heat[c] + trace[c]) >= 0;
              }
            }"#,
            "clocks",
        ),
        (
            "bad_shear_direct_self",
            r#"world S1 {
              index Cell = fin(8);
              clock fast = @1x;
              field heat[Cell] : i32 = 1;
              dynamics d @fast (locality: 0, rewind: landauer) {
                for c: Cell { shear heat[c] += heat[c]; }
              }
            }"#,
            "shear-bijective",
        ),
        (
            "bad_shear_let_alias",
            r#"world S2 {
              index Cell = fin(8);
              clock fast = @1x;
              field heat[Cell] : i32 = 1;
              dynamics d @fast (locality: 0, rewind: landauer) {
                for c: Cell {
                  let a = heat[c];
                  let b = a + 1;
                  shear heat[c] ^= b;
                }
              }
            }"#,
            "shear-bijective",
        ),
        (
            "bad_flux_live_read",
            r#"world F1 {
              index Cell = morton3d(4);
              index Edge = neighbors(Cell, radius: 1);
              clock fast = @1x;
              field heat[Cell] : i32 = 10;
              dynamics d @fast (locality: 1, rewind: landauer) {
                for (u, v): Edge {
                  flux heat[u -> v] = heat[u] >> 4;
                }
              }
            }"#,
            "flux-conserving",
        ),
        (
            "bad_flux_let_alias_live_read",
            r#"world F2 {
              index Cell = morton3d(4);
              index Edge = neighbors(Cell, radius: 1);
              clock fast = @1x;
              field heat[Cell] : i32 = 10;
              dynamics d @fast (locality: 1, rewind: landauer) {
                for (u, v): Edge {
                  let live = heat[u];
                  let q = live >> 4;
                  flux heat[u -> v] = q;
                }
              }
            }"#,
            "flux-conserving",
        ),
        (
            "bad_flux_prev_wrapped_live_alias_shr",
            r#"world F2b {
              index Cell = morton3d(4);
              index Edge = neighbors(Cell, radius: 1);
              clock fast = @1x;
              field heat[Cell] : i32 = 10;
              dynamics d @fast (locality: 1, rewind: landauer) {
                for (u, v): Edge {
                  let live = heat[u];
                  let q = live >> 4;
                  flux heat[u -> v] = prev q >> 4;
                }
              }
            }"#,
            "flux-conserving",
        ),
        (
            "bad_flux_prev_wrapped_live_alias_mask",
            r#"world F2c {
              index Cell = morton3d(4);
              index Edge = neighbors(Cell, radius: 1);
              clock fast = @1x;
              field heat[Cell] : i32 = 10;
              dynamics d @fast (locality: 1, rewind: landauer) {
                for (u, v): Edge {
                  let live = heat[u];
                  flux heat[u -> v] = prev live & 0xFFFF;
                }
              }
            }"#,
            "flux-conserving",
        ),
        (
            "bad_flux_overflow",
            r#"world F3 {
              index Cell = morton3d(4);
              index Edge = neighbors(Cell, radius: 1);
              clock fast = @1x;
              field heat[Cell] : i32 = 10;
              dynamics d @fast (locality: 1, rewind: landauer) {
                for (u, v): Edge {
                  flux heat[u -> v] = 999999;
                }
              }
            }"#,
            "flux-conserving",
        ),
        (
            "bad_soac_reduce_sub",
            r#"world O1 {
              index Cell = fin(8);
              field heat[Cell] : i32 = 1;
              law bad {
                reduce(-, 0, for c: Cell => heat[c]) == 0;
              }
            }"#,
            "soac-deterministic",
        ),
        (
            "bad_soac_scan_sub",
            r#"world O2 {
              index Cell = fin(8);
              field heat[Cell] : i32 = 1;
              law bad {
                scan(-, 0, for c: Cell => heat[c]) == 0;
              }
            }"#,
            "soac-deterministic",
        ),
        (
            "bad_soac_scatter_sub",
            r#"world O3 {
              index Cell = fin(8);
              field heat[Cell] : i32 = 1;
              law bad {
                scatter(-, heat, 0, 1) == 0;
              }
            }"#,
            "soac-deterministic",
        ),
        (
            "bad_repeat_zero_bound",
            r#"world R1 {
              step bad(x: i32) -> i32 {
                repeat(max: 0, acc = x) { acc + 1 }
              }
            }"#,
            "pool-channel-bounds",
        ),
        (
            "bad_repeat_oversized_bound",
            r#"world R2 {
              step bad(x: i32) -> i32 {
                repeat(max: 70000, acc = x) { acc + 1 }
              }
            }"#,
            "pool-channel-bounds",
        ),
        (
            "bad_plasticity_homeostasis_bps",
            r#"world P1 {
              clock med = @4x;
              cortex mind[active: 64 .. 256] {
                plasticity {
                  homeostasis(target_bps: 20000) @med;
                }
              }
            }"#,
            "plasticity-bounds",
        ),
        (
            "bad_plasticity_hebbian_zero",
            r#"world P2 {
              clock fast = @1x;
              cortex mind[active: 64 .. 256] {
                plasticity {
                  hebbian(rate: 0) @fast;
                }
              }
            }"#,
            "plasticity-bounds",
        ),
        (
            "bad_plasticity_unresolved_target",
            r#"world P3 {
              clock slow = @16x;
              cortex mind[active: 64 .. 256] {
                plasticity {
                  bundle_hv(nonexistent_section) @slow;
                }
              }
            }"#,
            "plasticity-bounds",
        ),
        (
            "bad_plasticity_oversized_memory_and_hot_state",
            r#"world P4 {
              clock deep = @64x;
              cortex mind[active: 64 .. 256] {
                hot_state : 1000000000B;
                memory : wide_hv(1000000000) @deep;
              }
            }"#,
            "plasticity-bounds",
        ),
        (
            "bad_locality_under_declared",
            r#"world L1 {
              index Cell = morton3d(4);
              index Edge2 = neighbors(Cell, radius: 2);
              clock fast = @1x;
              field heat[Cell] : i32 = 1;
              dynamics d @fast (locality: 1, rewind: landauer) {
                for (u, v): Edge2 {
                  flux heat[u -> v] = 1;
                }
              }
            }"#,
            "locality-radius",
        ),
        (
            "bad_locality_nested_edge_loops",
            r#"world L2 {
              index Cell = morton3d(4);
              index Edge = neighbors(Cell, radius: 1);
              clock fast = @1x;
              field heat[Cell] : i32 = 1;
              field trace[Cell] : i32 = 0;
              dynamics d @fast (locality: 1, rewind: landauer) {
                for (u, v): Edge {
                  for (u2, v2): Edge {
                    shear trace[u2] += prev heat[u];
                  }
                }
              }
            }"#,
            "locality-radius",
        ),
        (
            "bad_locality_sequential_two_pass",
            r#"world L3 {
              index Cell = morton3d(4);
              index Edge = neighbors(Cell, radius: 1);
              clock fast = @1x;
              field heat[Cell] : i32 = 1;
              dynamics d @fast (locality: 1, rewind: landauer) {
                for (u, v): Edge { flux heat[u -> v] = 1; }
                for (u, v): Edge { flux heat[u -> v] = 1; }
              }
            }"#,
            "locality-radius",
        ),
    ];

    for (name, src, expected_stage) in cases {
        let (ok, v) = run_check_decl(name, src);
        assert!(
            !ok && v["ok"] == false,
            "negative case {name} must fail check-decl, got ok={ok} json={v}"
        );
        assert_eq!(
            v["firstFailure"], *expected_stage,
            "negative case {name} expected firstFailure={expected_stage}, got json={v}"
        );
    }
}
